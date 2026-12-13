import sys
from collections import Counter
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import H5Graphs, collate_batch, read_split, parse_td
from model import (Graphs, Targets, ActionType, NodeType, load_checkpoint, load_model, losses, accumulate, averages,
                   decision_states, POLICY_HEADS, graph_index, is_action, segment_logsumexp, PRIORITY_ACTIONS, PRIORITY_TYPES,
                   TARGET_TYPES, AMP, DEVICE)
from vocab import feature_id

VAL_BATCH_SIZE = 512  # evaluation only: the metrics are sums over states, so batching doesn't change them
KINDS = ("stack", "attack", "block")  # H5Graphs.decision_kinds, each reported on its own

SHOW_CONFUSION_MATRIX = True

PASS_ID = feature_id("PassAbility")
NAME_LABEL = feature_id("name")   # edge label from a typed node to its name leaf


class Tee:
    """A stream that writes to several streams."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for stream in self.streams:
            stream.write(s)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def log_to(path: str) -> None:
    """Copies everything printed from here on (stdout and stderr) to the end of `path`, after a header line."""
    f = open(path, "a", buffering=1)
    f.write(f"\n=== {datetime.now().isoformat(timespec='seconds')}  {' '.join(sys.argv)} ===\n")
    sys.stdout, sys.stderr = Tee(sys.stdout, f), Tee(sys.stderr, f)


def priority_pairs(priority, g: Graphs, t: Targets, name_label: int):
    """(MCTS's action, network's action, network's legal action) for each priority state with visits, all keyed by
    ability name so identical abilities count as one action (like the flat encoder's slots). MCTS's action is
    the name whose candidates got the most visits; the network's is the name of its top-scored ABILITY
    node, legal or not; its legal action the name of its top-scored candidate. Names are leaf vocab rows, -1 when a node has no name edge or its name is
    outside the vocab. All inputs are numpy (CPU) arrays."""
    named = g.edge_label == name_label
    name = np.full(len(g.node_type), -1, dtype=np.int64)
    name[g.edge_parent[named]] = g.node_row[g.edge_child[named]]

    pairs = []
    for b in range(len(g.node_offsets) - 1):
        if t.action_type[b] != ActionType.PRIORITY.value:
            continue
        visits_by_name = {}
        cands = t.cand_node[t.cand_graph == b]
        for node, visits in zip(cands, t.cand_visits[t.cand_graph == b]):
            visits_by_name[int(name[node])] = visits_by_name.get(int(name[node]), 0) + visits
        if sum(visits_by_name.values()) == 0:
            continue
        nodes = np.arange(g.node_offsets[b], g.node_offsets[b + 1])
        abilities = nodes[g.node_type[nodes] == NodeType.ABILITY]
        predicted = int(name[abilities[np.argmax(priority[abilities])]])
        pairs.append((max(visits_by_name, key=visits_by_name.get), predicted, int(name[cands[np.argmax(priority[cands])]])))
    return pairs


def legal_stats(scores, g: Graphs, t: Targets, actions, types) -> torch.Tensor:
    """[states, legal hits, legal mass, legal KL] for one policy head over the states of its decision types that
    have visits. Legal hit: the top-scored candidate (MCTS's root children, i.e. the legal actions) is one
    of the most visited. Legal mass: the probability a softmax over every node of the head's types would put on
    the candidates. Legal KL: from the normalized visits to the softmax over the candidates (the training loss)."""
    B = t.value.shape[0]
    node_graph = graph_index(g.node_offsets)
    visits = torch.zeros(B, device=scores.device).index_add(0, t.cand_graph, t.cand_visits)
    states = is_action(t, actions) & (visits > 0)
    domain = torch.isin(g.node_type, torch.tensor(types, device=scores.device))
    domain[t.cand_node] = True
    idx = (domain & states[node_graph]).nonzero().squeeze(1)
    lse = segment_logsumexp(scores[idx].float(), node_graph[idx], B)
    keep = states[t.cand_graph]
    s, v, b = scores[t.cand_node[keep]].float(), t.cand_visits[keep], t.cand_graph[keep]
    best_s = torch.full((B,), float("-inf"), device=s.device).scatter_reduce(0, b, s, "amax")
    best_v = torch.zeros(B, device=s.device).scatter_reduce(0, b, v, "amax")
    hit = torch.zeros(B, device=s.device).index_add(0, b, ((s == best_s[b]) & (v == best_v[b])).float()) > 0
    mass = torch.zeros(B, device=s.device).index_add(0, b, (s - lse[b]).exp())
    p = v / torch.zeros(B, device=s.device).index_add(0, b, v)[b]
    kl = (torch.xlogy(p, p) - p * (s - segment_logsumexp(s, b, B)[b])).sum()
    return torch.stack([states.sum(), hit[states].sum(), mass[states].sum(), kl]).float().cpu()


def print_matrix(pairs, vocab):
    """Priority confusion matrix (True \\ Predicted) over ability names, most frequent true action
    first, with a legend from row index to the name's feature id (look it up in FeatureTable.txt)."""
    true_counts = Counter(true for true, _ in pairs)
    names = sorted(true_counts, key=true_counts.get, reverse=True)
    for _, predicted in pairs:
        if predicted not in names:
            names.append(predicted)
    index = {n: i for i, n in enumerate(names)}
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    for true, predicted in pairs:
        matrix[index[true], index[predicted]] += 1

    print("--- Priority Confusion Matrix (True \\ Predicted) ---")
    header = "True |" + "".join(f"{j: >5}" for j in range(len(names)))
    print(header)
    print("-" * len(header))
    for r in range(len(names)):
        print(f"{r: >4} |" + "".join(f"{matrix[r, c]: >5}" for c in range(len(names))))
    print("-" * len(header))
    for i, n in enumerate(names):
        fid = int(vocab.ids[n]) if n >= 0 else None
        label = "Pass" if fid == PASS_ID else (f"idx={fid}" if fid is not None else "no name edge / name outside vocab")
        print(f"{i: >4} = {label}")
    print("-" * 60)


def evaluate(model, dl, edge_vocab) -> dict:
    """Summed per-head losses (stats), legal_stats per policy head, and priority_pairs over a data loader."""
    row = int(edge_vocab.lookup([NAME_LABEL])[0])
    name_label = row + 1 if row >= 0 else -1   # edge rows are vocab row + 1
    result = {"stats": {}, "pairs": [], "legal": {name: torch.zeros(4) for name in ("priority", "choose_target")},
              "kinds": {kind: {} for kind in KINDS}}
    model.eval()
    start = 0  # the loader is unshuffled: its batches are consecutive states
    with torch.no_grad():
        for graphs, targets in dl:
            g, t = graphs.to(DEVICE), targets.to(DEVICE)
            B = len(targets.value)
            with torch.amp.autocast(DEVICE.type, enabled=AMP):
                out = model(g)
                accumulate(result["stats"], losses(out, g, t))
                for kind in KINDS:
                    states = torch.from_numpy(dl.dataset.kinds[kind][start:start + B]).to(DEVICE)
                    accumulate(result["kinds"][kind], losses(out, g, t, states))
            start += B
            result["legal"]["priority"] += legal_stats(out[0], g, t, PRIORITY_ACTIONS, PRIORITY_TYPES)
            result["legal"]["choose_target"] += legal_stats(out[1], g, t, (ActionType.CHOOSE_TARGET,), TARGET_TYPES)
            result["pairs"] += priority_pairs(out[0].float().cpu().numpy(), Graphs(*(np.asarray(x) for x in graphs)),
                                              Targets(*(np.asarray(x) for x in targets)), name_label)
    return result


def merge(results) -> dict:
    """evaluate's results of several data sets as one."""
    merged = {"stats": {}, "pairs": [], "legal": {name: torch.zeros(4) for name in ("priority", "choose_target")},
              "kinds": {kind: {} for kind in KINDS}}
    for r in results:
        for into, stats in [(merged["stats"], r["stats"])] + [(merged["kinds"][k], r["kinds"][k]) for k in KINDS]:
            for name, (total, n, correct) in stats.items():
                s = into.setdefault(name, [0.0, 0, 0])
                s[0] += total; s[1] += n; s[2] += correct
        merged["pairs"] += r["pairs"]
        for name in merged["legal"]:
            merged["legal"][name] += r["legal"][name]
    return merged


def report(result, vocab) -> dict:
    """Prints per-head validation loss and accuracy, and the priority confusion matrix. Accuracy:
    the network's top-scored node among all nodes of the head's types (no legality mask) is one of
    MCTS's most visited; for priority, compared by ability name. Legal accuracy and mass: see
    legal_stats. Returns the per-head losses."""
    stats, pairs, legal = result["stats"], result["pairs"], result["legal"]
    avg = averages(stats)
    avg_combined_loss = sum(avg.values())
    print(f"Validation loss:  priority_loss={avg['priority']:.3f}  choose_target_loss={avg['choose_target']:.3f}  "
          f"choose_use_loss={avg['choose_use']:.3f}  value_loss={avg['value']:.3f}  "
          f"avg_total_loss={avg_combined_loss:.3f}  decision_states={decision_states(stats)}")
    for kind in KINDS:  # value over the kind's states; each policy head over the kind's states it covers
        s = result["kinds"][kind]
        print(f"  {kind:6} decisions: states={s.get('value', (0, 0, 0))[1]}  value_loss={averages(s)['value']:.4f}  "
              + "  ".join(f"{name}_loss={averages(s)[name]:.4f} ({s[name][1]})" for name in POLICY_HEADS if s.get(name, (0, 0))[1]))

    pass_row = int(vocab.lookup([PASS_ID])[0])
    non_pass = [pair for pair in pairs if pair[0] != pass_row]
    if pairs:
        def accuracy(group, k):
            return sum(pair[0] == pair[k] for pair in group) / max(len(group), 1)
        passes = [pair for pair in pairs if pair[0] == pass_row]
        print(f"Test priority_accuracy={accuracy(pairs, 1):.3f}  non-pass={accuracy(non_pass, 1):.3f} "
              f"({len(non_pass)} of {len(pairs)} states)")
        print(f"Test priority legal: accuracy={accuracy(pairs, 2):.3f}  non-pass={accuracy(non_pass, 2):.3f}  "
              f"pass={accuracy(passes, 2):.3f}")
        if SHOW_CONFUSION_MATRIX:
            print_matrix([pair[:2] for pair in pairs], vocab)
    else:
        print("No priority samples in test set to calculate accuracy.")
    for name in ("choose_target", "choose_use"):
        _, n, correct = stats.get(name, (0.0, 0, 0))
        if n > 0:
            print(f"Test {name}_accuracy={correct / n:.3f}")
        else:
            print(f"No {name} samples in test set to calculate accuracy.")
    for name, (n, hits, mass, kl) in legal.items():
        if n > 0:
            print(f"Test {name}_legal_accuracy={hits / n:.3f}  {name}_legal_mass={mass / n:.3f}  "
                  f"{name}_legal_kl={kl / n:.3f}")

    return avg


def shard_line(shard, result) -> str:
    """One shard's held-out metrics: states, value loss, priority legal KL and top-1, target legal top-1."""
    (n, hits, _, kl), (tn, thits, _, _) = result["legal"]["priority"], result["legal"]["choose_target"]
    value, states = averages(result["stats"])["value"], result["stats"].get("value", (0, 0, 0))[1]
    return (f"  {'/'.join(shard.split('/')[-2:])}: states={states}  value={value:.3f}  prio_kl={kl / max(n, 1):.3f}  "
            f"prio_top1={hits / max(n, 1):.3f}  tgt_top1={thits / max(tn, 1):.3f}")


def val_loaders(val_shards, vocab, edge_vocab, hide_opponent_hand=False, td=None) -> dict:
    """val set name -> [(shard path, DataLoader)], from read_split's vals; shards without states left out."""
    loaders = {}
    for name, shards in val_shards.items():
        for path, games in shards:
            ds = H5Graphs([(path, games)], vocab, edge_vocab, hide_opponent_hand, td, kinds=True)
            if len(ds) > 0:
                loaders.setdefault(name, []).append((path, DataLoader(
                    ds, batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_batch,
                    pin_memory=AMP, persistent_workers=False)))
    return loaders


def validate_sets(model, loaders, vocab, edge_vocab, suffix="") -> dict:
    """For each val set: one line per shard, then its full report. Returns val set name -> per-head losses."""
    losses_by_set = {}
    for name, shard_loaders in loaders.items():
        print(f"Testing on {name}{suffix}")
        results = []
        for path, dl in shard_loaders:
            results.append(evaluate(model, dl, edge_vocab))
            print(shard_line(path, results[-1]))
        losses_by_set[name] = report(merge(results), vocab)
    return losses_by_set


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="model directory (model.pt.gz): tests on each val set of its split.txt; the log goes to its test.log")
    parser.add_argument("--td", type=parse_td, help="test against value labels rebuilt with this TD discount "
                                                 "(dataset.td_labels; 1 = the game result) instead of the stored ones")
    args = parser.parse_args()
    log_to(f"{args.model}/test.log")

    checkpoint_path = f"{args.model}/model.pt.gz"
    model, vocab, edge_vocab = load_checkpoint(checkpoint_path)
    hide_opponent_hand = load_model(checkpoint_path).get("hide_opponent_hand", False)
    print(f"Loaded checkpoint from {checkpoint_path}: {len(vocab)} leaf rows, {len(edge_vocab)} edge label rows, "
          f"hide_opponent_hand={hide_opponent_hand}")

    loaders = val_loaders(read_split(f"{args.model}/split.txt")[1], vocab, edge_vocab, hide_opponent_hand, args.td)
    validate_sets(model.to(DEVICE), loaders, vocab, edge_vocab, "" if args.td is None else f" (TD {args.td})")
