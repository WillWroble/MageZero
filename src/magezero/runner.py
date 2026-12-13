"""
runner.py — the end-to-end RL loop (`mz train`).

Model g is trained after generation g's games. For each generation g:
  1. Matchups: every deck in run.yml's `decks` takes player A once against each kind of opponent in `opponents`,
     each with its own deck drawn independently from the same pool:
       offline   the offline search, in mirrors
       fixed     model `fixed_model` (or the model directory it names, from gen 1), in mirrors (the offline search
                 until it exists)
       previous  model g-2 (the offline search until it exists)
       current   model g-1 (the offline search at gen 0)
     Player A is model g-1 (the offline search at gen 0).
  2. Games: the matchups run on `jvms` JVMs at once, each in its own XMage copy with `threads` game threads, against
     the model servers (model g-1 on 50052, model g-2 on 50053, the fixed model on 50054). A matchup's shards move to data/gen<g>/ when its
     JVM finishes. metrics.log gets evaluations/s, games and each server's batching every minute.
  3. Training: model g from random init (g = 0) or warm-started from model g-1, on every generation's games (the
     oldest dropped while the buffer exceeds buffer_max_gb), every `holdout`-th game held out. models/gen<g>/
     model.pt.gz is its epoch with the lowest held-out value.
Progress is kept in run.json; a run restarted on the same root resumes where it stopped.
"""
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from queue import Queue
from typing import Optional

import yaml

from magezero.util.config import CurriculumConfig, GenSettings, RunConfig, load_all, resolve_gen


# constants

PRIMARY_PORT = 50052
OPPONENT_PORT = 50053
FIXED_PORT = 50054
MIRRORED = {"offline", "fixed"}  # the yardsticks: the same matchups every gen
SRC = Path(__file__).resolve().parent
PYTHON = sys.executable
DECKS_DIR = Path("xmage/decks")


# version helpers (per-deck models, for mz play)

def latest_version(deck: str) -> Optional[int]:
    d = Path("models") / deck
    if not d.exists():
        return None
    versions = []
    for sub in d.iterdir():
        if sub.is_dir() and sub.name.startswith("ver"):
            try:
                v = int(sub.name[3:])
                if (sub / "model.pt.gz").exists():
                    versions.append(v)
            except ValueError:
                pass
    return max(versions) if versions else None


def has_checkpoint(deck: str, version: int) -> bool:
    return (Path("models") / deck / f"ver{version}" / "model.pt.gz").exists()


# run state

def load_state(root: Path, run: RunConfig) -> dict:
    path = root / "run.json"
    if path.exists():
        print(f"Resuming {path}")
        return json.loads(path.read_text())
    return {"started_at": datetime.now().isoformat(), "config": asdict(run), "gens": {}}


def save_state(root: Path, state: dict) -> None:
    tmp = root / "run.json.tmp"
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(root / "run.json")


# matchups

def sample_matchups(run: RunConfig, gen: int) -> list[dict]:
    """Each deck against each kind of opponent, with an independently drawn deck; the yardsticks (MIRRORED) play
    mirrors. Ordered in rounds that each hold every deck once and mix the kinds, so the JVMs
    running at once share the servers evenly."""
    rng = random.Random(f"{run.seed}-{gen}")
    mirrored = MIRRORED if run.mirrored is None else set(run.mirrored)
    draws = {(deck, kind): deck if kind in mirrored else rng.choice(run.decks)
             for deck in run.decks for kind in run.opponents}
    kinds = run.opponents
    order = [(deck, kinds[(i + r) % len(kinds)]) for r in range(len(kinds)) for i, deck in enumerate(run.decks)]
    return [{"name": f"{a}_vs_{draws[a, kind]}_{kind}", "a": a, "b": draws[a, kind], "kind": kind}
            for a, kind in order]


def ports(gen: int, kind: str, fixed_model: Optional[int | str] = None) -> tuple[Optional[int], Optional[int]]:
    """Player A's and player B's model server, None for the offline search."""
    current = PRIMARY_PORT if gen >= 1 else None
    previous = OPPONENT_PORT if gen >= 2 else None
    # another run's model plays from gen 1; this run's model N once it exists
    fixed_from = 1 if isinstance(fixed_model, str) else (fixed_model + 1 if fixed_model is not None else None)
    fixed = FIXED_PORT if fixed_from is not None and gen >= fixed_from else None
    return current, {"offline": None, "previous": previous, "current": current, "fixed": fixed}[kind]


def deck_path(xmage: Path, deck: str) -> str:
    """The deck's file, relative to the XMage directory (each JVM runs in its own copy)."""
    for ext in (".dck", ".txt"):
        if (xmage / "decks" / f"{deck}{ext}").exists():
            return f"decks/{deck}{ext}"
    sys.exit(f"deck not found: {xmage / 'decks' / deck}.dck or .txt")


# game.yml mutation

def build_game_yml(base_path: str, settings: GenSettings, run: RunConfig, xmage: Path, matchup: dict,
                   gen: int, out_a: Path, out_b: Path, path: Path) -> Path:
    with open(base_path) as f:
        cfg = yaml.safe_load(f)

    port_a, port_b = ports(gen, matchup["kind"], run.fixed_model)
    for key, deck, port, out in (("player_a", matchup["a"], port_a, out_a), ("player_b", matchup["b"], port_b, out_b)):
        p = cfg[key]
        p["deckPath"] = deck_path(xmage, deck)
        p["output_file"] = str(out.resolve())
        p["mcts"]["offline_mode"] = port is None
        p["mcts"]["td_discount"] = settings.td_discount
        p["priors"].update(asdict(settings.priors) if port else dict.fromkeys(asdict(settings.priors), False))
        p["priors"]["prior_temperature"] = settings.prior_temperature
        p["noise"]["dirichlet_noise"] = settings.dirichlet_eps if port else 0.0
        p["noise"]["sample"] = settings.sample
        p["noise"]["selection_temperature"] = (settings.sample_temperature_network if port
                                               else settings.sample_temperature_offline)

    cfg["training"]["games"] = run.games_per_matchup
    cfg["training"]["threads"] = settings.threads
    cfg["server"]["port"] = port_a or PRIMARY_PORT
    cfg["server"]["opponent_port"] = port_b or PRIMARY_PORT

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


# subprocess wrappers

def start_server(model_dir: Path, port: int, log_path: Path) -> subprocess.Popen:
    """The inference server for model_dir/model.pt.gz, its output (less the per-request lines) in log_path."""
    print(f"[server] start {model_dir} on :{port}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([PYTHON, "-u", str(SRC / "server.py"), "--model", str(model_dir), "--port", str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def copy():
        with open(log_path, "a") as log:
            for line in proc.stdout:
                if not line.startswith("[REQ"):
                    log.write(line)
    threading.Thread(target=copy, daemon=True).start()

    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server on :{port} exited before becoming ready (see {log_path})")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1)
            print(f"[server] ready on :{port}")
            return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise TimeoutError(f"server on :{port} did not come up within 600s")


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def make_lanes(xmage: Path, work: Path, n: int) -> Queue:
    """n XMage copies, one per concurrent JVM: XMage builds its card database in its working directory, and a
    database shared by two JVMs breaks. The jars are linked, the decks and config copied."""
    lanes = Queue()
    for k in range(n):
        lane = work / "xmage" / str(k)
        if not lane.exists():
            lane.mkdir(parents=True)
            (lane / "lib").symlink_to((xmage / "lib").resolve())
            for d in ("decks", "config"):
                shutil.copytree(xmage / d, lane / d)
        lanes.put(lane)
    return lanes


def launch_jvm(game_yml: Path, xmage: Path, log_path: Optional[Path] = None, heap_gb: int = 8) -> None:
    print(f"[jvm] launching with {game_yml}")
    jar = next((xmage / "lib").glob("mage-magezero-*.jar")).relative_to(xmage)
    tmp = xmage / "tmp"  # JHDF5 unpacks its native library there: JVMs starting together in one tmpdir collide
    tmp.mkdir(exist_ok=True)
    cmd = ["java", "-Xms2g", f"-Xmx{heap_gb}g", f"-Djava.io.tmpdir={tmp.resolve()}", "-XX:+UseParallelGC",
           "--add-opens=java.base/java.lang=ALL-UNNAMED",
           "-Dlog4j.configuration=file:config/log4j.properties", "-jar", str(jar), str(Path(game_yml).resolve())]
    if log_path is None:
        subprocess.run(cmd, cwd=xmage, check=True)
        return
    with open(log_path, "a") as f:
        subprocess.run(cmd, cwd=xmage, check=True, stdout=f, stderr=subprocess.STDOUT)


def run_tracking_memory(cmd: list, **kwargs) -> float:
    """Runs cmd to completion; returns its peak resident memory in GB."""
    proc, peak = subprocess.Popen(cmd, **kwargs), 0
    while proc.poll() is None:
        try:
            peak = int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{proc.pid}/status").read_text())[1])
        except (OSError, TypeError):
            pass
        time.sleep(5)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return peak / 2**20


# live metrics

class Monitor(threading.Thread):
    """Every `every` seconds, a line in metrics.log: search evaluations per second and games finished over the
    interval, from the JVM logs in `logs` (offline and network searches alike), the batches of each server, GPU use
    and the load average."""
    SIMS = re.compile(rb"Player: \S+ simulated (\d+) evaluations")
    GAME = re.compile(rb"Game #\d+ completed")
    BATCH = re.compile(rb"\[BATCH\] size=(\d+), total_states=(\d+), queued=([\d.]+)ms")

    def __init__(self, metrics: Path, gen: int, logs: Path, servers: dict, every: int = 60):
        super().__init__(daemon=True)
        self.metrics, self.gen, self.logs, self.servers, self.every = metrics, gen, logs, servers, every
        self.offsets, self.stopped = {}, threading.Event()
        self.start_time, self.evals, self.games = time.time(), 0, 0

    def read(self, path: Path) -> bytes:
        """The whole lines added to path since the last read."""
        try:
            with open(path, "rb") as f:
                f.seek(self.offsets.get(path, 0))
                data = f.read()
        except OSError:
            return b""
        data = data[:data.rfind(b"\n") + 1]
        self.offsets[path] = self.offsets.get(path, 0) + len(data)
        return data

    def sample(self, seconds: float) -> str:
        evals = games = jvms = 0
        for path in self.logs.glob("*.log"):
            data = self.read(path)
            jvms += bool(data)
            evals += sum(int(n) for n in self.SIMS.findall(data))
            games += len(self.GAME.findall(data))
        self.evals, self.games = self.evals + evals, self.games + games
        line = (f"{datetime.now():%H:%M:%S} gen {self.gen}  evals/s {evals / seconds:.0f}  games {games} "
                f"(gen total {self.games})  active jvms {jvms}")
        for port, log in self.servers.items():
            batches = self.BATCH.findall(self.read(log))
            if batches:
                states = sum(int(b[1]) for b in batches)
                line += (f"  :{port} {len(batches) / seconds:.0f} batches/s, {states / len(batches):.1f} states, "
                         f"{sum(int(b[0]) for b in batches) / len(batches):.1f} requests, "
                         f"queued {sum(float(b[2]) for b in batches) / len(batches):.1f} ms")
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            line += f"  gpu {gpu}%"
        except (OSError, subprocess.TimeoutExpired):
            pass
        return line + f"  load {Path('/proc/loadavg').read_text().split()[0] if Path('/proc/loadavg').exists() else '?'}"

    def write(self) -> None:
        now = time.time()
        line = self.sample(max(now - self.last, 1e-3))
        self.last = now
        print(line, flush=True)
        with open(self.metrics, "a") as f:
            f.write(line + "\n")

    def run(self):
        self.last = time.time()
        while not self.stopped.wait(self.every):
            self.write()

    def stop(self) -> dict:
        """Takes a last sample (the rest of the logs) and returns the whole period's totals."""
        self.stopped.set()
        self.join()
        self.write()
        seconds = time.time() - self.start_time
        return {"seconds": round(seconds), "evals_per_s": round(self.evals / seconds),
                "games_per_h": round(self.games / seconds * 3600, 1)}


# generation

def tail(log: Path, dst: Path, lines: int = 2000) -> str:
    """Copies the last lines of log to dst and returns them."""
    with open(log, "rb") as f:
        f.seek(max(0, f.seek(0, 2) - 400 * lines))
        text = "".join(f.read().decode(errors="replace").splitlines(keepends=True)[-lines:])
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    return text


def play(matchup: dict, gen: int, settings: GenSettings, run: RunConfig, root: Path, work: Path,
         base_game_yml: str, xmage: Path, lanes: Queue) -> dict:
    """One matchup on a free XMage copy. Returns player A's wins and games."""
    shards = work / "shards"
    a, b, kind = matchup["a"], matchup["b"], matchup["kind"]
    out_a = shards / f"gen{gen}" / "PlayerA" / f"{a}_vs_{b}_{kind}.hdf5"
    out_b = shards / f"gen{gen}" / "PlayerB" / f"{b}_vs_{a}_{kind}.hdf5"
    for out in (out_a, out_b):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.unlink(missing_ok=True)
    log = work / "logs" / f"gen{gen}" / f"{matchup['name']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    lane = lanes.get()
    try:
        game_yml = build_game_yml(base_game_yml, settings, run, xmage, matchup, gen, out_a, out_b,
                                  work / "configs" / f"gen{gen}" / f"{matchup['name']}.yml")
        launch_jvm(game_yml, lane, log, run.heap_gb)
    finally:
        # the game log is large: it stays on the container disk, its tail goes to the run
        log_tail = tail(log, root / "logs" / f"gen{gen}" / log.name)
        lanes.put(lane)

    result = re.findall(r"Player A win rate: [\d.]+% \((\d+)/(\d+)\)", log_tail)
    for out in (out_a, out_b):
        dst = root / "data" / out.relative_to(shards)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(out, dst)
    wins, games = map(int, result[-1]) if result else (0, 0)
    return {"wins": wins, "games": games}


def generate(gen: int, record: dict, settings: GenSettings, run: RunConfig, root: Path, work: Path,
             base_game_yml: str, xmage: Path, state: dict) -> None:
    todo = [m for m in record["matchups"] if m["name"] not in record["results"]]
    print(f"[gen {gen}] {len(todo)} matchups, {settings.jvms} JVMs x {settings.threads} threads")
    servers, logs, failed = {}, {}, []
    monitor = None
    try:
        for port, model in ((PRIMARY_PORT, gen - 1), (OPPONENT_PORT, gen - 2), (FIXED_PORT, run.fixed_model)):
            if any(port in ports(gen, m["kind"], run.fixed_model) for m in todo):
                logs[port] = work / "logs" / f"server_{port}_gen{gen}.log"
                model_dir = Path(model) if isinstance(model, str) else root / "models" / f"gen{model}"
                servers[port] = start_server(model_dir, port, logs[port])
        lanes = make_lanes(xmage, work, settings.jvms)
        monitor = Monitor(root / "metrics.log", gen, work / "logs" / f"gen{gen}", logs)
        monitor.start()
        with ThreadPoolExecutor(max_workers=settings.jvms) as pool:
            futures = {pool.submit(play, m, gen, settings, run, root, work, base_game_yml, xmage, lanes): m
                       for m in todo}
            for future in as_completed(futures):
                m = futures[future]
                if future.exception() is None:
                    record["results"][m["name"]] = future.result()
                    save_state(root, state)
                    print(f"[gen {gen}] {m['name']} done: {future.result()}")
                else:
                    print(f"[gen {gen}] {m['name']} FAILED: {future.exception()}")
                    failed.append(m["name"])
        dead = [port for port, s in servers.items() if s.poll() is not None]
        if dead:  # its games may have run on without the network
            raise RuntimeError(f"gen {gen}: the server on {dead} died during the games (see logs/gen{gen})")
    finally:
        if monitor is not None:
            record.setdefault("throughput", []).append(monitor.stop())
            save_state(root, state)
        for s in servers.values():
            stop_server(s)
        for port, log in logs.items():  # tails to the run, as the JVMs' (whose logs are counted by now)
            tail(log, root / "logs" / f"gen{gen}" / f"server_{port}.log")
            log.unlink()
        shutil.rmtree(work / "logs" / f"gen{gen}", ignore_errors=True)
    if failed:
        raise RuntimeError(f"{len(failed)} matchups failed in gen {gen}: {failed}")


def win_rates(record: dict) -> dict:
    """Player A's win rate against each kind of opponent."""
    totals = {}
    for m in record["matchups"]:
        r = record["results"][m["name"]]
        wins, games = totals.get(m["kind"], (0, 0))
        totals[m["kind"]] = (wins + r["wins"], games + r["games"])
    return {kind: {"wins": w, "games": g, "win_rate": round(w / g, 3) if g else None} for kind, (w, g) in totals.items()}


# training

def shards_gb(root: Path, gens: list[int]) -> float:
    return sum(f.stat().st_size for g in gens for f in (root / "data" / f"gen{g}").rglob("*.hdf5")) / 2**30


def buffer(run: RunConfig, root: Path, gen: int) -> list[int]:
    """The generations trained on: all of them, the oldest dropped while their shards exceed buffer_max_gb."""
    gens = list(range(gen + 1))
    while run.buffer_max_gb and len(gens) > 1 and shards_gb(root, gens) > run.buffer_max_gb:
        gens.pop(0)
    return gens


def train(gen: int, record: dict, run: RunConfig, root: Path) -> None:
    model = root / "models" / f"gen{gen}"
    model.mkdir(parents=True, exist_ok=True)
    gens = buffer(run, root, gen)
    t = run.training
    (model / "split.txt").write_text(f"train buffer holdout {t.holdout}:\n" + "".join(f"data/gen{g}/.*\n" for g in gens))
    recipe = t.warm if gen else t.scratch
    cmd = [PYTHON, str(SRC / "train.py"), "--model", f"models/gen{gen}", "--epochs", str(recipe.epochs),
           "--steps", str(10**9), "--lr", str(recipe.lr), "--min-lr", str(recipe.min_lr), "--arch", json.dumps(t.arch),
           "--p-heuristic", str(t.p_heuristic), "--hide-opponent-hand"]
    if t.seed is not None:
        cmd += ["--seed", str(t.seed)]
    if gen:
        shutil.copy(root / "models" / f"gen{gen - 1}" / "model.pt.gz", model / "model.pt.gz")
        cmd.append("--checkpoint")
    print(f"[gen {gen}] training on gens {gens[0]}-{gens[-1]} ({model / 'train.log'})")
    start = time.time()
    peak = run_tracking_memory(cmd, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    shutil.copy(model / "best.pt.gz", model / "model.pt.gz")
    record["training"] = {"gens": gens, "buffer_gb": round(shards_gb(root, gens), 2),
                          "peak_rss_gb": round(peak, 1), "seconds": round(time.time() - start)}


# main pipeline

def run_pipeline(run: RunConfig, curriculum: CurriculumConfig, base_game_yml: str = "configs/game.yml",
                 root: Optional[Path] = None, xmage: Path = Path("xmage"), work: Optional[Path] = None) -> None:
    root = Path(root or Path("runs") / run.name)
    work = Path(work or Path(tempfile.gettempdir()) / "mz" / run.name)
    root.mkdir(parents=True, exist_ok=True)
    state = load_state(root, run)
    save_state(root, state)

    for gen in range(run.generations):
        record = state["gens"].setdefault(str(gen), {})
        if record.get("trained"):
            continue
        print(f"\n========== GEN {gen} ==========")
        settings = resolve_gen(curriculum, gen)
        if "matchups" not in record:
            record.update(settings=asdict(settings), matchups=sample_matchups(run, gen), results={})
            save_state(root, state)
        generate(gen, record, settings, run, root, work, base_game_yml, xmage, state)
        record["win_rates"] = win_rates(record)
        print(f"[gen {gen}] player A win rates: {record['win_rates']}")
        save_state(root, state)

        train(gen, record, run, root)
        record["trained"] = True
        save_state(root, state)

    state["completed_at"] = datetime.now().isoformat()
    save_state(root, state)
    print(f"\n✓ Run complete: {root}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="configs/run.yml")
    parser.add_argument("--game", default="configs/game.yml")
    parser.add_argument("--root", help="the run's directory (default runs/<name>)")
    parser.add_argument("--xmage", default="xmage", help="the XMage distribution (lib, decks, config)")
    parser.add_argument("--work", help="local scratch: XMage copies, game logs, shards being written")
    parser.add_argument("--curriculum", help="use this curriculum instead of the run's")
    args = parser.parse_args()
    run_cfg, cur_cfg = load_all(args.run, args.curriculum)
    run_pipeline(run_cfg, cur_cfg, args.game, args.root, Path(args.xmage), args.work)
