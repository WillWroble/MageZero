# MageZero: notes for Claude

MageZero trains AlphaZero-style agents for Magic: The Gathering, with XMage as the game engine. This repo is where its
architecture is analysed and tested: the Python side (dataset, model, training, inference server), the experiments,
and their write-ups in `results/`. The Java side (state encoding, MCTS, data generation) is `WillWroble/mage`.

## How to work
- Several sessions, on different hardware, work in this repo at once. `graph-encoder-flat` is the Python side of
  XMage's entity-graph encoder (`WillWroble/mage` branch `graph-encoder-flat`); the old tree encoder and its options
  (top-down passes, `flat_zones`, NetMLP, ...) stay on `graph-encoder-test`. Pull before you push; never rewrite history.
- Write clean, minimal code. Reuse what exists, follow the repo's conventions, and ask Will when a design decision is unclear.
- Record every experiment in `results/`: config, where it ran, metrics, cost, and a one-line conclusion.
- Never change XMage without telling Will first, and never point a run at an XMage commit he hasn't seen.
- Before launching a run, diff its generated config against the baseline it will be compared with (build, priors on
  both seats, `max_pending`, noise, games). Each confound found later has cost a rerun.
- Name data by who played it: "P2-2 vs P2-1", "P2-3 vs offline", "ver15 vs ver15". Don't use shorthand in write-ups.
- Launching or killing paid runs needs Will's go-ahead. State the expected cost before, the actual cost after.

## Pinned XMage
`WillWroble/mage` branch `policy-choice-fix` at **`8557c141`** (code identical to `60e338ae`): `graph-encoder` `b6ca7b35`
plus Dirichlet noise mixed into the root's priors once per search (config `noise.dirichlet_eps`, `noise.dirichlet_alpha`;
eps 0 = none) and an independent move-choice lever (`selection.sample`, `selection.temperature`; off = most-visited
move). With both off it plays like `b6ca7b35`. Older configs (`noise.enabled` / `dirichlet_noise`) are rejected.
Earlier runs: `14f52e96` (Nov 30-Dec 1) and `3b270a33` (Nov 27-30, incl. the P2-2 batch; policy-only fixes, since reverted).

## Models
- **ver15**: `gen4-F2-gnn/F` (end of epoch 3), Faeries only.
- **P2-1**: `v4-dd-players-legal-noname-h5-d128-sv20-es002-ld02-cos-s1/gnn` `model-e10`.
- **P2-2**: `pauper-P2-2v2-gnn/P2-2` `model-e6-s60000`.
- **P2-3**: `pauper-P2-3c-gnn/P2-3` `model-e5-s80000`.

These are run directories; splits are in `runpod/splits/`.

## Recipes
- **Encoder** (XMage `graph-encoder-flat`): a bag of entities. ROOT, PLAYER, CARD, PERMANENT, STACK_OBJECT and
  ABILITY nodes plus shared LEAF features; no zones (a card's zone is a leaf) and no player names. Each edge runs from
  an entity to what it refers to: ability -> source, card -> owner, permanent -> controller, stack object -> targets
  and source card, attacker -> defender and its declared blockers, ROOT -> the decision's option piles, the
  decision source -> ROOT, StopChoosing -> the deciding player (`owner`). Pass has no edges, and candidates have no
  edge to the decision source (XMage `bd920eb4`).
- **Architecture** (`NetGraph`, the only options are widths, depths and leaf dropout):
  - widths: `d_model` 128, 4 heads, FF 256, dropout 0;
  - two **up** local passes: each node attends over its leaves and the entities it refers to, one layer per type in
    STAGES order (PLAYER, PERMANENT, CARD, STACK_OBJECT, ABILITY, ROOT); cacheable by XMage's subtree hash;
  - then 2 global layers over [CLS, internal nodes];
  - policy over legal actions only: the priority head (ABILITY nodes) for PRIORITY, CHOOSE_NUM and MAKE_CHOICE, the
    target head (any entity, trigger ordering's ABILITY nodes included) for CHOOSE_TARGET, choose_use on CLS;
  - value from the player tokens: tanh(own score - opponent's); scaled value encoding, MSE loss;
  - embedding init std 0.02; leaf dropout 0.05.

  A warm start keeps the checkpoint's architecture; only leaf dropout can change.
  The full arch dict is the `arch:` line at the top of each `train.log`.
- **Data generation** (`runpod/generate.sh`, configs in `runpod/configs/`): 300 sims, priority priors on both seats
  at temperature 1.5 (`PRIORS=true`; `OPP_PRIORS` follows it), target priors off, opponent's hand visible,
  `max_pending` 8 (4 in the head-to-head baselines), 200 games per matchup, `prior_bonus: 0.0` (set in every config).
  `generate.sh` overrides: `NOISE` / `NOISE_B` (each seat's eps; never on the offline search), `PIMC` and `SEE_HAND`
  (network seats only, so the offline search keeps perfect information; `OFFLINE_PIMC=true` applies them to it too), `SAMPLE` / `TEMP` (both seats).
- **Training** (`train.py`): warm start from the previous model, lr 3e-5 cosine to 1e-5, 6 epochs, leaf dropout 0.05,
  `--val-every 20000`, train blocks with `holdout 5`. Pick the checkpoint with the lowest held-out
  value, never the last one blind.
- **Evaluation**: head-to-head on the 8 mirrors, 200 games each, XMage `b6ca7b35`, `max_pending` 4.
- **Validation by decision kind** (Will, Dec 13): every val set also reports stack decisions (any decision while a stack
  object has a `TARGET@i` edge), attack decisions (CHOOSE_TARGET in DECLARE_ATTACKERS) and block decisions
  (CHOOSE_TARGET in DECLARE_BLOCKERS, every candidate an attacker or StopChoosing): `H5Graphs.decision_kinds`, the
  `stack/attack/block decisions:` lines of `test.py`. Compare runs on these as well as on the totals.

## Lessons so far
How the P2 architecture was chosen, all in `results/value-perspective.md`:
- **Top-down local passes:** two of them (down, down) give the best land judgement, and the only one that holds in lost
  games. One top-down pass falls between; bottom-up is worst. "Both" directions run sequentially is level with
  down-down and adds nothing; run in parallel it is clearly worse (+.005 value, larger train / held-out gap).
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
- Dirichlet noise at eps 0.15 is applied but barely moves the stored targets (≈1 point of priority top-1): the
  300-visit budget counts the visits a reused root brings along, and the search was already flat. (`results/gen5-data.md`)

## Code map
- `src/magezero/model.py`: `NetGraph`, a graph network over the XMage entity graph: up local passes per node type,
  then a global transformer over the internal nodes. Heads: priority and target per node, choose_use on CLS, value on
  the player tokens.
- `src/magezero/dataset.py`: `H5Graphs`, `collate_graphs`, `read_split` (the `train [name] [holdout K]:` / val-section
  format of `split.txt`). `train.py` / `test.py` log to `train.log` / `test.log` in the model directory.
- `src/magezero/server.py`: the inference server (batched, msgpack); `cache.py` is its subtree cache.
- `src/magezero/util/`: data probes such as `land_pass.py`.
- Data: `experiment_data/{deck}/ver{N}/{training,testing}` (Git LFS); the versions are described in `magezero-faeries-findings.md`.

## Write-ups
- `results/gen5-data.md`: the Pauper P-line (P1 → P2-3): data, training, play, throughput.
- `results/onpolicy.md`: policy-only and low-budget play.
- `results/experiments.md`: architecture sweeps and inference speed.
- `results/gen3-training.md`, `results/value-perspective.md`, `magezero-faeries-findings.md`: earlier Faeries work.
