# MageZero: notes for Claude

MageZero trains AlphaZero-style agents for Magic: The Gathering, with XMage as the game engine. This repo is where its
architecture is analysed and tested: the Python side (dataset, model, training, inference server), the experiments,
and their write-ups in `results/`. The Java side (state encoding, MCTS, data generation) is `WillWroble/mage`.

## How to work
- Several sessions, on different hardware, work in this repo at once. Develop on `graph-encoder-test`; pull before
  you push; never rewrite its history.
- Write clean, minimal code. Reuse what exists, follow the repo's conventions, and ask Will when a design decision is unclear.
- Record every experiment in `results/`: config, where it ran, metrics, cost, and a one-line conclusion.
- Never change XMage without telling Will first, and never point a run at an XMage commit he hasn't seen.
- Before launching a run, diff its generated config against the baseline it will be compared with (build, priors on
  both seats, `max_pending`, noise, games). Each confound found later has cost a rerun.
- Name data by who played it: "P2-2 vs P2-1", "P2-3 vs offline", "ver15 vs ver15". Don't use shorthand in write-ups.
- Launching or killing paid runs needs Will's go-ahead. State the expected cost before, the actual cost after.

## Pinned XMage
`WillWroble/mage` branch `policy-choice-fix` at **`14f52e96`**: `graph-encoder` `b6ca7b35` plus a Dirichlet-noise fix
(noise mixed into the root's priors once per search; argmax move choice; alpha 0.3; eps = config `noise.dirichlet_noise`).
With noise off it plays like `b6ca7b35`. Runs from Nov 27-30 used `3b270a33` (policy-only fixes, since reverted); the
P2-2 batch of Nov 28-29 is the main one (`results/gen5-data.md`).

## Models
- **ver15**: `gen4-F2-gnn/F` (end of epoch 3), Faeries only.
- **P2-1**: `v4-dd-players-legal-noname-h5-d128-sv20-es002-ld02-cos-s1/gnn` `model-e10`.
- **P2-2**: `pauper-P2-2v2-gnn/P2-2` `model-e6-s60000`.
- **P2-3**: `pauper-P2-3c-gnn/P2-3` `model-e5-s80000`.

Paths are under `/workspace/runs` on the RunPod volume. Splits are in `runpod/splits/`.

## Recipes
- **Architecture** (the P2 line, `NetGraph`, 2.46M parameters):
  - widths: `d_model` 128, 4 heads, FF 256, dropout 0;
  - two sequential **top-down** local passes (`directions: [down, down]`, ROOT -> ... -> ABILITY): each node attends
    over its leaves and its parents, so it learns its zone and owner. Other internal edges (targets, blockers,
    attachments) are reversed too (`pointers: down`). Not cacheable by subtree;
  - then 2 global layers over [CLS, internal nodes];
  - policy over legal actions only (`policy_domain: legal`);
  - value read from the player tokens (`value_token: players`), scaled value encoding, MSE loss;
  - `embed_std` 0.02;
  - leaf dropout 0.05 (P2-1 had 0.2).

  A warm start keeps the checkpoint's architecture; only leaf dropout and the policy domain can change.
  The full arch dict is the `arch:` line at the top of each `train.log`.
- **Data generation** (`runpod/generate.sh`, configs in `runpod/configs/`): 300 sims, priority priors on both seats
  at temperature 1.5 (`PRIORS=true`; `OPP_PRIORS` follows it), target priors off, opponent's hand visible, 16 game threads,
  `max_pending` 8 (4 in the head-to-head baselines), 200 games per matchup.
  Noise: `NOISE` / `NOISE_B` per seat; never on the offline search.
- **Training** (`train.py`): warm start from the previous model, lr 3e-5 cosine to 1e-5, 6 epochs, leaf dropout 0.05,
  `--drop-player-names`, `--val-every 20000`, train blocks with `holdout 5`. Pick the checkpoint with the lowest held-out
  value, never the last one blind. Set `OMP_NUM_THREADS` from the pod's CPU quota, not `nproc`. Give about 8M states a 250 GB host.
- **Evaluation**: head-to-head on the 8 mirrors, 200 games each, XMage `b6ca7b35`, `max_pending` 4
  (CawGates and Wildfire in 100-game halves, Elves in 50-game quarters).

## Lessons so far
How the P2 architecture was chosen, all in `results/value-perspective.md`:
- **Top-down local passes:** two of them (down, down) give the best land judgement, and the only one that holds in lost
  games. One top-down pass falls between; bottom-up is worst. "Both" directions is clearly worse: +.005 value and
  a larger train / held-out gap.
- **Player names:** a legal-only policy loss with player names memorises value by seat (held-out value .073).
  Dropping the names fixes it (.035) and gives the best policy.
- **Width:** d128 matches or beats d256 on held-out value, and its seeds agree in play (74-76.5%; d256 spreads 64-80%).
- **Regularisation:** leaf dropout makes seeds agree, `embed_std` 0.02 gives the best held-out value (the embedding
  tables barely trained at std 1), and the LR decays on a cosine schedule.
- **Alternative encoder:** Dama's entity encoder is slightly worse on value.

From the P-line runs:
- Held-out value gains are only a weak guide to play. P2-3: about 3% lower held-out value than P2-3b, but +3.8 points in play
  over P2-2 (53.8% over 8 mirrors). P2-2 over P2-1 was +13.6. (`results/gen5-data.md`)
- New data helps most on its own matchups and on unseen ones (ver15's games). The offline-vs-offline Faeries sets don't move.
- Land skips creep up by generation: P2-1 ≈5%, P2-2 ≈9%, P2-3 ≈13% (Burn mirror). Keep priors on to hold them in check.
- Generation throughput on an RTX 4090 with a Ryzen 7950X: 16 threads is best, `max_pending` 8 is about 30% faster than 4,
  and client batching settings change nothing. Community-cloud pods (Xeon 8352V hosts) cost about 1.6× more per game.
  (`results/gen5-data.md`, `results/runpod-pods.md`)
- Noise at eps 0.15 left the root visit spread unchanged in a first check: visits are already spread wide by prior
  temperature 1.5. A same-model comparison is in progress.

## Compute
- **RunPod**:
  - Volume `magezero-data` (`0ksqf5sep2`, EU-RO-1) is mounted at `/workspace` on secure pods.
  - The files pod (`mz-files`) serves `/workspace/runs` on port 8000 and takes uploads from pods without the volume
    (`runpod/files_server.py`, `runpod/upload.py`).
  - Use secure RTX 4090 pods, preferring the Ryzen 7950X hosts. EPYC 7352 hosts are about half as fast.
  - Pods end themselves after writing DONE.
  - `runpod/launch.py` uses the REST API; where that's blocked, the GraphQL API does the same.
- **Kaggle** (`KAGGLE_API_KEY`): T4/P100 runs, 12 h cap, about 30 GPU-h a week. Compare timings only on the same GPU type.

## Code map
- `src/magezero/model.py`: `NetGraph`, a graph network over the XMage state: local passes per node type (each pass
  up, down or both, by `directions`), then a global transformer over the internal nodes. Heads: priority and target
  per node, choose_use on CLS, value on CLS or the player tokens (`value_token`).
- `src/magezero/dataset.py`: `H5Graphs`, `collate_graphs`, `read_split` (the `train [name] [holdout K]:` / val-section
  format of `split.txt`). `train.py` / `test.py` log to `train.log` / `test.log` in the model directory.
- `src/magezero/server.py`: the inference server (batched, msgpack); `cache.py` is its subtree cache.
- `src/magezero/util/`: data probes such as `land_pass.py`.
- Data: `experiment_data/{deck}/ver{N}/{training,testing}` (Git LFS); the versions are described in `magezero-faeries-findings.md`.

## Write-ups
- `results/gen5-data.md`: the Pauper P-line (P1 → P2-3): data, training, play, throughput.
- `results/onpolicy.md`: policy-only and low-budget play.
- `results/experiments.md`: architecture sweeps and inference speed (Kaggle).
- `results/gen3-training.md`, `results/value-perspective.md`, `magezero-faeries-findings.md`: earlier Faeries work.
