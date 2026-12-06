import json
import os
import time
import gzip
import shutil

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

import test
from model import (build_model, NodeType, load_checkpoint, load_model, losses, accumulate, averages, decision_states, to_ce_value, POLICY_HEADS,
                   AMP, DEVICE, GLOBAL_MAX)
from dataset import H5Graphs, collate_batch, read_split, parse_td, BATCH_SIZE
from vocab import FeatureVocab, feature_id, initial_rows, kept_feature_ids

# seat names: Faeries is always PlayerA in the data, so they identify the deck (a shortcut for the value head)
PLAYER_NAMES = [feature_id("PlayerA"), feature_id("PlayerB")]




def train(
        out: str,
        epochs: int,
        steps: int = 15000,
        use_checkpoint: bool = False,
        arch: dict = None,
        hide_opponent_hand: bool = False,
        lr: float = 1e-4,
        drop_player_names: bool = False,
        td: float = None,
        val_every: int = None,
        only: str = None,
        resume: str = None,
        min_lr: float = None,
        p_heuristic: float = 0.0,
):
    train_shards, val_shards = read_split(f"{out}/split.txt")
    ds = H5Graphs(train_shards, hide_opponent_hand=hide_opponent_hand, td=td, flat_zones=(arch or {}).get("flat_zones"))
    if len(ds) == 0:
        found = (f"{len(ds.files)} .hdf5/.h5 files, none with readable states (see warnings above)" if ds.files
                 else "no .hdf5/.h5 files")
        raise SystemExit(f"no training data in {out}/split.txt: {found}")
    vocab, edge_vocab, model = prepare_vocab(out, use_checkpoint or bool(resume), ds, arch or {}, drop_player_names, resume)
    start_epoch, opt_state = 0, None
    if resume:  # continue that run: its epoch count and optimizer state (the vocab must not have grown)
        checkpoint = load_model(resume)
        if len(vocab) != len(FeatureVocab.from_state_dict(checkpoint["feature_vocab"])):
            raise SystemExit(f"--resume: this data adds leaf ids to {resume}'s vocab; warm start with --checkpoint instead")
        start_epoch, opt_state = checkpoint["epoch"], checkpoint["optimizer_dense_state_dict"]
    if p_heuristic:  # before apply_vocab, which drops the raw ids
        ds.heuristic, ds.p_heuristic = ds.heuristic_values(), p_heuristic
        print(f"p_heuristic {p_heuristic}: heuristic value mean {ds.heuristic.mean():+.3f}, sd {ds.heuristic.std():.3f}; "
              f"corr with the labels {np.corrcoef(ds.heuristic, ds.row[:, 0])[0, 1]:+.3f}")
    ds.apply_vocab(vocab, edge_vocab)
    ds.entity_dropout = model.arch.get("entity_dropout", 0.0)
    val_sets = test.val_loaders(val_shards, vocab, edge_vocab, hide_opponent_hand, td, model.arch.get("flat_zones"))

    train_loop(out, epochs, steps, model, ds, val_sets, vocab, edge_vocab, hide_opponent_hand, lr, val_every, only,
               start_epoch, opt_state, min_lr)


def prepare_vocab(out: str, use_checkpoint: bool, ds: H5Graphs, arch: dict, drop_player_names: bool = False,
                  checkpoint_path: str = None):
    """Leaf and edge label vocabs = the previous checkpoint's (rows unchanged) + ids newly kept in
    this dataset, appended. Each embedding table has one row per vocab entry."""
    print("Building vocabs from dataset (ids seen in more than 10 states)")
    leaf = ds.node_type == NodeType.LEAF
    kept_leaves = kept_feature_ids(ds.ids, ds.offsets, leaf)
    if drop_player_names:  # leaves outside the vocab are dropped with their edges, here and wherever the checkpoint runs
        kept_leaves = kept_leaves[~np.isin(kept_leaves, PLAYER_NAMES)]
    kept_labels = kept_feature_ids(ds.edge_label, ds.edge_offsets)

    model = build_model(**arch)
    vocab, edge_vocab = FeatureVocab(feature_hash_bins=GLOBAL_MAX), FeatureVocab(feature_hash_bins=GLOBAL_MAX)
    if use_checkpoint:
        checkpoint_path = checkpoint_path or f"{out}/model.pt.gz"
        try:
            model, vocab, edge_vocab = load_checkpoint(checkpoint_path)
            # a resumed model keeps the checkpoint's architecture; only the loss's policy domain, leaf dropout and an
            # MSE value head's switch to CE can change
            model.arch.update({k: arch[k] for k in ("policy_domain", "leaf_dropout") if k in arch})
            if arch.get("value_loss") == "ce":
                to_ce_value(model)
            print(f"Successfully loaded checkpoint from {checkpoint_path}")
        except FileNotFoundError:
            print(f"INFO: Checkpoint file not found at {checkpoint_path}. Starting from scratch.")

    prev_rows, prev_labels = len(vocab), len(edge_vocab)
    vocab.extend(kept_leaves)
    edge_vocab.extend(kept_labels)
    # rows the appended ids would have started from in any run
    d_model = model.arch["d_model"]
    std, seed = model.arch.get("embed_std", 1.0), model.arch.get("embed_seed", 0)
    model.resize_embedding(len(vocab), std * initial_rows(vocab.ids[prev_rows:], d_model, seed))
    model.resize_embedding(len(edge_vocab) + 1, std * initial_rows(edge_vocab.ids[prev_labels:], d_model, seed),
                           "edge_embedding")
    if model.arch.get("value_token") == "players" or model.arch.get("hide_decider") or model.arch.get("leaf_dropout"):
        model.arch["decision_row"] = int(vocab.lookup([feature_id("IsDecisionPlayer")])[0])
    if model.arch.get("pointers", "down") != "down":
        model.arch["containment_row"] = int(edge_vocab.lookup([feature_id("NONE")])[0]) + 1  # edge rows are shifted by 1
    print(f"leaf vocab: {len(kept_leaves)} kept ids in this dataset, {prev_rows} rows from checkpoint -> {len(vocab)} rows")
    print(f"edge vocab: {len(kept_labels)} kept labels in this dataset, {prev_labels} rows from checkpoint -> {len(edge_vocab)} rows")
    return vocab, edge_vocab, model.to(DEVICE)


def save_checkpoint(path, epoch, model, opt, vocab, edge_vocab, avg, hide_opponent_hand):
    temp_path = path.replace('.gz', '.tmp')

    # Save uncompressed
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_dense_state_dict': opt.state_dict(),
        'avg_p_loss': avg["priority"],
        'avg_v_loss': avg["value"],
        'feature_vocab': vocab.state_dict(),
        'edge_vocab': edge_vocab.state_dict(),
        'arch': model.arch,
        'hide_opponent_hand': hide_opponent_hand,  # trained on states without it; test.py tests the same way
    }, temp_path)

    # Stream-compress in chunks (constant memory)
    with open(temp_path, 'rb') as f_in:
        with gzip.open(path, 'wb', compresslevel=1) as f_out:
            shutil.copyfileobj(f_in, f_out, length=16 * 1024 * 1024)  # 16MB chunks

    os.remove(temp_path)


def train_loop(out, epochs, steps, model, ds, val_sets, vocab, edge_vocab, hide_opponent_hand, lr=1e-4,
               val_every=None, only=None, start_epoch=0, opt_state=None, min_lr=None):
    """val_sets: test.val_loaders's name -> [(shard, DataLoader)], each validated after every epoch (per shard and as
    a whole); the first's held-out value picks best.pt.gz. With val_every, they're also validated every val_every steps, each time
    saving model-e<epoch>-s<step>.pt.gz. only: "value" or "policy" trains only those losses (the others are still reported).
    start_epoch, opt_state: a resumed run's epochs so far (numbering continues after them) and optimizer state.
    min_lr: decay the learning rate from lr to min_lr over the run's steps, a resumed run's earlier epochs included (cosine)."""

    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_batch,
                    pin_memory=AMP, persistent_workers=False)

    #test.SHOW_CONFUSION_MATRIX = False

    opt = optim.Adam(model.parameters(), lr=lr)
    if opt_state:
        opt.load_state_dict(opt_state)
    decay = None
    if min_lr is not None:  # a resumed run's schedule starts again from the base lr and steps through its epochs so far
        for group in opt.param_groups:
            group["lr"] = group.get("initial_lr", group["lr"])
        per_epoch = min(len(dl), steps)
        decay = optim.lr_scheduler.CosineAnnealingLR(opt, (start_epoch + epochs) * per_epoch, min_lr)
        for _ in range(start_epoch * per_epoch):
            decay.step()
    legal_only = model.arch.get("policy_domain") == "legal"
    legality_weight = model.arch.get("legality_weight", 0.0)
    value_loss = model.arch.get("value_loss", "mse")
    scaler = torch.amp.GradScaler(enabled=AMP)

    best_val_loss = float('inf')
    print(f"arch: {model.arch}  parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        stats = {}
        model.train()
        step = 0
        start = time.perf_counter()

        for graphs, targets in dl:
            graphs, targets = graphs.to(DEVICE), targets.to(DEVICE)

            with torch.amp.autocast(DEVICE.type, enabled=AMP):
                heads = losses(model(graphs), graphs, targets, legal_only, legality_weight, value_loss)
                loss = sum(head[0] for name, head in heads.items() if only is None or (name in POLICY_HEADS) == (only == "policy"))

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if decay:
                decay.step()

            accumulate(stats, heads)
            step += 1
            if step == 500:  # pods' hosts differ several-fold in speed: catch a slow one early
                print(f"speed: {step / (time.perf_counter() - start):.1f} steps/s", flush=True)
            if step >= steps:
                break
            if val_every and step % val_every == 0:
                test.validate_sets(model, val_sets, vocab, edge_vocab, f" (epoch {epoch}, step {step})")
                save_checkpoint(f"{out}/model-e{epoch}-s{step}.pt.gz", epoch, model, opt, vocab, edge_vocab,
                                averages(stats), hide_opponent_hand)
                model.train()

        avg = averages(stats)
        print(f"Epoch {epoch}  priority_loss={avg['priority']:.3f}  choose_target_loss={avg['choose_target']:.3f}  "
              f"choose_use_loss={avg['choose_use']:.3f}  value_loss={avg['value']:.3f}  "
              + (f"legality_loss={stats['legality'][0] / max(stats['legality'][1], 1):.3f}  " if "legality" in stats else "")
              + (f"value_ce_loss={stats['value_ce'][0] / max(stats['value_ce'][1], 1):.4f}  " if "value_ce" in stats else "")
              + f"decision_states={decision_states(stats)}  steps={step}  lr={opt.param_groups[0]['lr']:.1e}  time={time.perf_counter() - start:.0f}s")

        val_losses = [v["value"] for v in test.validate_sets(model, val_sets, vocab, edge_vocab).values()]
        if val_losses and val_losses[0] < best_val_loss:
            best_val_loss = val_losses[0]
            save_checkpoint(f"{out}/best.pt.gz", epoch, model, opt, vocab, edge_vocab, avg, hide_opponent_hand)

        #TODO: make validation based checkpoint schedule
        save_checkpoint(f"{out}/model.pt.gz", epoch, model, opt, vocab, edge_vocab, avg, hide_opponent_hand)
        shutil.copyfile(f"{out}/model.pt.gz", f"{out}/model-e{epoch}.pt.gz")  # every epoch's model, to pick from later

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="model directory: its split.txt (dataset.read_split) names the data; checkpoints and train.log go there")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--checkpoint", action="store_true", help="resume from <model>/model.pt.gz")
    parser.add_argument("--arch", type=json.loads, default={}, help='model options as JSON, e.g. \'{"n_passes": 1}\' (NetGraph) or \'{"net": "mlp"}\' (NetMLP)')
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, help="decay the learning rate from --lr to this over the run (cosine)")
    parser.add_argument("--p-heuristic", type=float, default=0.0,
                        help="replace a training state's value label with XMage's offline heuristic "
                             "(H5Graphs.heuristic_values) with this probability, drawn per sample")
    parser.add_argument("--hide-opponent-hand", action="store_true",
                        help="train and test on states without the non-deciding player's hand (H5Graphs.hide_opponent_hand)")
    parser.add_argument("--drop-player-names", action="store_true",
                        help="leave the PlayerA/PlayerB name leaves out of the vocab, so the model never sees them")
    parser.add_argument("--td", type=parse_td, help="train and validate on value labels rebuilt with this TD discount "
                                                 "(dataset.td_labels) instead of the stored ones; first:W = a per-game discount giving the result "
                                                 "weight W at the first state; mix:A = A * result + (1 - A) * root value, no TD; abs = |stored label|")
    parser.add_argument("--only", choices=("value", "policy"), help="train only the value or only the policy losses (all still reported)")
    parser.add_argument("--resume", help="continue the run that saved this checkpoint (weights, optimizer state, epoch "
                                         "count) for --epochs more epochs, saving into --model")
    parser.add_argument("--val-every", type=int, help="also validate every N steps and save model-e<epoch>-s<step>.pt.gz")

    args = parser.parse_args()
    test.log_to(f"{args.model}/train.log")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    train(args.model, args.epochs, args.steps, args.checkpoint, args.arch, args.hide_opponent_hand, args.lr,
          args.drop_player_names, args.td, args.val_every, args.only, args.resume, args.min_lr, args.p_heuristic)
