"""
Config loading, validation, and per-generation curriculum resolution.
"""
from dataclasses import dataclass, fields
from typing import Optional
import yaml


OPPONENTS = {"offline", "fixed", "previous", "current"}


# ── dataclasses ──────────────────────────────────────────────

@dataclass
class Recipe:
    epochs: int
    lr: float
    min_lr: float


@dataclass
class Training:
    arch: dict
    scratch: Recipe          # the first model, from random init
    warm: Recipe             # every later model, warm-started from the one before
    holdout: int = 5
    p_heuristic: float = 0.0
    seed: Optional[int] = None


@dataclass
class RunConfig:
    name: str
    decks: list[str]
    opponents: list[str]
    generations: int
    games_per_matchup: int
    training: Training
    curriculum_path: str
    buffer_max_gb: Optional[float] = None
    fixed_model: Optional[int | str] = None  # the `fixed` opponent: this run's model N, or another model's directory
    heap_gb: int = 8
    seed: int = 0
    mirrored: Optional[list[str]] = None  # the opponent kinds that play mirrors (None: runner.MIRRORED)


@dataclass
class Priors:
    binary: bool = False
    priority: bool = False
    target: bool = False
    opponent: bool = False


@dataclass
class PriorSchedule:
    binary: Optional[int] = None
    priority: Optional[int] = 1
    target: Optional[int] = None
    opponent: Optional[int] = None


@dataclass
class GenSettings:
    """Fully resolved settings for a single generation."""
    gen: int
    priors: Priors
    td_discount: float = 0.92
    prior_temperature: float = 1.5
    dirichlet_eps: float = 0.0
    sample: bool = True                # move choice: sampled ∝ visits^(1/T), or the most-visited move
    sample_temperature_offline: float = 1.0
    sample_temperature_network: float = 0.5
    jvms: int = 8
    threads: int = 4


SCHEDULED = {f.name for f in fields(GenSettings)} - {"gen", "priors"}


@dataclass
class CurriculumConfig:
    defaults: dict  # GenSettings' scheduled fields
    defaults_priors: Priors
    prior_schedule: PriorSchedule
    schedule: list[dict]  # raw sparse override entries


# ── loading ──────────────────────────────────────────────────

def _load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _check_keys(where: str, keys) -> None:
    unknown = set(keys) - SCHEDULED
    if unknown:
        raise ValueError(f"{where}: unknown settings {sorted(unknown)}, expected some of {sorted(SCHEDULED)}")


def load_run(path: str = "configs/run.yml") -> RunConfig:
    raw = _load_yaml(path)

    unknown = set(raw["opponents"]) - OPPONENTS
    if unknown:
        raise ValueError(f"Invalid opponents {sorted(unknown)}, must be some of {sorted(OPPONENTS)}")
    if "fixed" in raw["opponents"] and raw.get("fixed_model") is None:
        raise ValueError("the fixed opponent needs fixed_model")

    t = raw["training"]
    training = Training(arch=t["arch"], scratch=Recipe(**t["scratch"]), warm=Recipe(**t["warm"]),
                        holdout=t.get("holdout", 5), p_heuristic=t.get("p_heuristic", 0.0), seed=t.get("seed"))

    return RunConfig(
        name=raw["name"],
        decks=raw["decks"],
        opponents=raw["opponents"],
        generations=raw["generations"],
        games_per_matchup=raw["games_per_matchup"],
        training=training,
        curriculum_path=raw.get("curriculum", "configs/curriculum.yml"),
        buffer_max_gb=raw.get("buffer_max_gb"),
        fixed_model=raw.get("fixed_model"),
        heap_gb=raw.get("heap_gb", 8),
        seed=raw.get("seed", 0),
        mirrored=raw.get("mirrored"),
    )


def load_curriculum(path: str = "configs/curriculum.yml") -> CurriculumConfig:
    raw = _load_yaml(path)
    defaults = dict(raw.get("defaults", {}))
    priors_raw = defaults.pop("priors", {})
    _check_keys(f"{path} defaults", defaults)
    schedule = raw.get("schedule", [])
    for entry in schedule:
        _check_keys(f"{path} schedule gen {entry['gen']}", set(entry) - {"gen"})

    return CurriculumConfig(
        defaults=defaults,
        defaults_priors=Priors(**priors_raw),
        prior_schedule=PriorSchedule(**raw.get("prior_schedule", {})),
        schedule=sorted(schedule, key=lambda e: e["gen"]),
    )


# ── resolution ───────────────────────────────────────────────

def resolve_gen(curriculum: CurriculumConfig, gen: int) -> GenSettings:
    """
    Walk the sparse schedule up to `gen`, inheriting forward.
    Then apply prior_schedule thresholds.
    """
    settings = dict(curriculum.defaults)
    for entry in curriculum.schedule:
        if entry["gen"] > gen:
            break
        settings.update({k: v for k, v in entry.items() if k != "gen"})

    # resolve priors: start from defaults, then flip on by schedule
    priors = Priors(**vars(curriculum.defaults_priors))
    for name, start in vars(curriculum.prior_schedule).items():
        if start is not None and gen >= start:
            setattr(priors, name, True)

    return GenSettings(gen=gen, priors=priors, **settings)


# ── convenience ──────────────────────────────────────────────

def load_all(run_path: str = "configs/run.yml", curriculum_path: str = None) -> tuple[RunConfig, CurriculumConfig]:
    run = load_run(run_path)
    run.curriculum_path = curriculum_path or run.curriculum_path
    curriculum = load_curriculum(run.curriculum_path)
    return run, curriculum
