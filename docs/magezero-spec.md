# MageZero: architecture and encoder specification

A graph-transformer policy/value network for Magic: The Gathering, over an entity-graph encoding of the game state.
This document specifies the design, the exact recipe, and the experiments behind each design decision, so that it can
be re-implemented in another engine or trained with another RL algorithm.

**Canonical implementation**

| part | where |
|---|---|
| State encoder (Java) | `WillWroble/mage` branch `graph-encoder-flat`, `Mage.Server.Plugins/Mage.Player.AI/src/main/java/mage/player/ai/encoder/StateEncoder.java` (`FeatureGraph.java`, `LabeledState.java`), commit `9a2bcee5` |
| Search integration | same branch: `MCTSPlayer.java`, `MCTSNode.java` (AIMCTS), `ComputerPlayerMCTS2.java`, `MCTSNode2.java`, `RemoteModelEvaluator.java` (AI.RL) |
| Network, data, training, serving (Python) | `WillWroble/MageZero` branch `graph-encoder-flat`: `src/magezero/model.py`, `dataset.py`, `train.py`, `test.py`, `server.py`, `cache.py` |
| End-to-end RL loop | `WillWroble/MageZero` branch `graph-encoder-flat-e2e`: `src/magezero/runner.py`, `configs/run-entity.yml`, `configs/curriculum.yml`, `configs/game.yml` |

The design was trained and evaluated both on MCTS-search targets (AlphaZero-style visit distributions, MageZero) and
on-policy (PPO, in the `mtg-kernel` Rust engine); the network is agnostic to the RL algorithm.

---

## 1. High-level design

**State = a bag of entities.** Every game object the decider can reason about is a typed node: the two players, every
card (hand, graveyard, exile, stack source), every permanent, every stack object, and every ability. There are no zone
nodes and no hierarchy: a card's zone is one of its features. Entities carry their properties as **leaves** (hashed
feature ids with an integer value: card types, colours, P/T, counters, life, mana pool, ...). Entities are linked by
**labelled edges that run from an entity to what it refers to**: an ability to its source, a card to its owner, a
permanent to its controller, a stack object to its targets, a blocker to the attacker it blocks. A ROOT node holds the
global features (step, turn, decision type and text) and points at the current decision's source.

**Actions are nodes.** A decision's legal options are existing nodes of the graph (an ability to activate, a target,
an option card, a choice or amount node), so the policy scores nodes; there is no fixed action space. A yes/no decision
is read from a global token.

**Network = typed local message passing, then global attention.**
1. Embed each node: a typed node by its type, a leaf by its feature id plus its numeric value.
2. Two **local passes**: each internal node attends over its own leaves and the entities it refers to (its out-edges),
   with one transformer layer per node type, the types in a fixed order so that referenced entities are usually
   updated first within a pass.
3. Two **global** transformer layers over [CLS, every internal node].
4. Heads: a priority head and a target head scoring nodes, a binary head on CLS, and a value read from the two player
   tokens as tanh(own score - opponent's score).

**Why this shape.** Local passes give each entity a context-rich embedding of itself and what it points to; the
global layers relate everything to everything. Because a node's local output depends only on the subgraph it points to,
local outputs can be cached across search states by subtree hash. The bag-of-entities layout (no zones, no containment
tree, ROOT out of the local loop) keeps each entity's dependency set small, so the cache hits often.

---

## 2. Encoder specification

### 2.1 Graph format

One graph per decision state, emitted by `StateEncoder.processState(game, decisionPlayer, decisionType, decisionText,
options, decisionSource, triggeredAbilities, choice, range)`.

- **Nodes.** Each node has an `id` (int) and a `value` (int).
  - *Typed nodes*: `id = indexFor(hash64(typeName))` with type one of `PLAYER, STACK_OBJECT, PERMANENT, CARD, ABILITY`;
    ROOT has `id = 0`. Every typed node gets a **name leaf** (edge label `name`).
  - *Leaves*: `id = indexFor(hash64(featureName))`. Non-numeric leaves have value 0; numeric leaves (`addNumericLeaf`)
    carry the integer (life, power, mana value, counters, sizes...). Leaves are **shared**: one node per
    (name, value) per state, with an edge from every entity that has it.
  - `hash64` is a seeded 64-bit string hash; `indexFor` maps it to [0, 2^31 - 1). Feature ids are therefore stable
    across games and versions, and unseen features need no table update in the encoder.
- **Edges.** `parent.children[child] = label`, serialised as (child, parent, label-hash). One edge per (parent, child)
  pair (a later label overwrites an earlier one). The model reads **parent <- child**: a node attends over its children.
- **Serialisation** (`FeatureGraph.getGraphArrays`): nodes in sorted-UUID order (deterministic), arrays `ids, values,
  edgeChild, edgeParent, edgeLabel`, all local to the state.

### 2.2 Entities and their features

| node | features (leaves) | out-edges (what it reads) |
|---|---|---|
| ROOT | step (`PRECOMBAT_MAIN`, ...), `TurnNumber`, decision type, decision text, `StackSize`, `DayTime`/`NightTime` | `DecisionSource` -> the decision's source card/permanent; the option piles: `ChoicePile`/`KeyChoicePile`, `AmountPile`, `TriggerOrderOptionPile` -> option nodes |
| PLAYER | `LifeTotal`, `HandSize`, `LibrarySize`, `BattlefieldSize`, `GraveyardSize`, mana pool (`<Colour>Mana`, conditional mana), counters, `IsActivePlayer`, `IsDecisionPlayer`, `CanPlayLand` (active player only), `InPayManaMode`, `Activating`, watchers (`SpellsCastThisTurn`, `LifeGainedThisTurn`, `LifeLostThisTurn`, `TokensCreatedThisTurn`), the in-progress decision history (choices/uses/amounts as numeric leaves) | `TARGET@k` -> targets picked so far in a multi-target decision; `attachment` -> auras on the player |
| CARD (hand, graveyard, exile, stack source, option) | name, card types (`static`), subtypes, colours, `PermanentType`, mana cost symbols, `ManaValue`, counters, zone leaf (`HAND`/`GRAVEYARD`/`EXILED`/`STACK`/`COMMAND`, label `zone`), exile-pile name (`ExileZone`) | `owner` -> player; `CandidateChoice` -> the decision source when it is an option (-> ROOT if the decision has no source card) |
| PERMANENT | all CARD features for the battlefield, current types/subtypes (dynamic), `Tapped`, `SummoningSick`, `CanAttack`, `CanBlock`, `Attacking`, `PassedInCombat`, `Damage`, `Power`, `Toughness`, status flags (`flipped`, `Monstrous`, `RingBearer`, ...) | `controller` -> player (owner when the same player); `blocked` -> the attacker it blocks; `defender` -> the player/planeswalker it attacks; `attachment`, `imprinted`, `paired`, `ExileSource` -> linked objects; `CandidateChoice` -> decision source when it is an option |
| STACK_OBJECT | rule text, `Depth`, `Kicks`, `XValue`, cost tags, selected modes' effect text | `controller` -> player; `CardSource` -> source card/permanent; `TARGET@i` -> its targets |
| ABILITY | name, cost symbols and costs, effect texts of its available modes, `ManaAbility`, `CanActivate`, trigger event, `ReachedTriggerLimit`, `UsedAlready`, satisfied watcher keys | `source` -> the card/permanent/player it belongs to |

Special nodes: `PassAbility` (ABILITY) and `StopChoosing` (CARD) are option nodes with only a name leaf. Choice and
amount options are ABILITY nodes (`<option>Name` + `Choice`/`KeyChoice` leaf; `Amount@i` + `AmountChoice` leaf, i
the offset from the minimum). Pending triggers to order are ABILITY nodes with their trigger features and a `source`
edge.

**Hidden information.** With `perfectInfo` off, the opponent's hand cards are not encoded (their count is still
`HandSize`); a hand card referenced by something else appears as a name-only stub. MageZero's training loader can
emulate this on perfect-information data (`H5Graphs.hide_opponent_hand`).

### 2.3 Decisions and candidates

| decision (`ActionType`) | candidates | head |
|---|---|---|
| PRIORITY (0) | ABILITY nodes: playable abilities, `PassAbility` | priority |
| CHOOSE_NUM (1) | `Amount@i` ABILITY nodes | priority |
| MAKE_CHOICE (4) | choice / key-choice ABILITY nodes | priority |
| CHOOSE_TARGET (3) | target nodes (CARD, PERMANENT, STACK_OBJECT, PLAYER), `StopChoosing`; also pending triggers (ABILITY) when ordering triggers | target |
| CHOOSE_USE (5) | yes / no (not nodes) | binary (CLS) |

Multi-part decisions are made one pick at a time (targets, trigger ordering, attack and block assignment), each pick
recorded as a `TARGET@k` edge from the decider for the next pick. **Combat** is a sequence of target decisions: for
each attacker, "which defender does it attack"; for each potential blocker, "which attacker does it block" (candidates
are the attacking creatures plus `StopChoosing`). In every target decision with a source, each candidate points at the
source (`CandidateChoice`), so each candidate is read in the context of the object choosing it, and ROOT reads the
source (`DecisionSource`).

### 2.4 Training-data format (HDF5, `LabeledStateWriter`)

Per state: the graph arrays (concatenated, with offsets), the candidates' node indices and MCTS visit counts,
and a row `[resultLabel, stateScore, isPlayer, actionType, useFalseVisits, useTrueVisits]`; `/game_offsets` marks
games. Value labels are the game result propagated back with TD discount 0.92 blended with the heuristic state score
(`label_i = 0.92 * label_{i+1} + 0.08 * stateScore_i`).

---

## 3. Network specification (`model.py`, `NetGraph`)

| | value |
|---|---|
| width `d_model` | 128 |
| heads | 4 (head dim 32) |
| FFN width | 256, GELU |
| dropout | 0 |
| local passes | 2 (separate weights per pass) |
| global layers | 2 (`nn.TransformerEncoder`, pre-norm, final LayerNorm) |
| head MLPs | d -> 256 -> out, ReLU |
| parameters | ≈ 2.1-2.2M (≈ 1.1-1.5K leaf rows) |

**Embeddings.** Typed node: `type_embedding[type]`. Leaf: `embedding[vocab_row(id)] + (value / 20) * value_vector`
(one learned vector scaled by the value; non-numeric leaves add 0). Edge label: `edge_embedding[row]` added to the
child token it labels. All tables and `value_vector` start at N(0, 0.02²). The leaf vocabulary keeps ids seen in more
than 10 training states and is append-only across generations; each new row is drawn from a per-id deterministic
stream, so an id starts from the same row in every run. Leaves outside the vocabulary are dropped with their edges.

**Local layer** (`LocalLayer`). A pre-norm transformer layer computed only for the node's own query: the node attends
over [itself, each child + its edge-label embedding] (multi-head attention with a per-node softmax over a variable
number of tokens), then the FFN on the node. One layer per node type per pass. Within a pass the types run in the order
**PLAYER, PERMANENT, CARD, STACK_OBJECT, ABILITY, ROOT**; nodes of a type earlier in the order arrive already updated
in the same pass, the rest with their previous-pass value. Nodes of the same type are updated simultaneously, so an
edge pair in both directions between two same-type nodes acts as one step of mutual attention.

**Global layers.** Self-attention over [CLS, all internal nodes] per state (padded per batch).

**Heads.**
- priority: MLP on each node's global token -> score; softmax over the state's candidates.
- target: separate MLP, same form.
- binary: MLP on CLS -> 2 logits (no / yes).
- value: MLP on each PLAYER token -> score s; value = tanh(s_own - s_opponent), the own player being the one with the
  `IsDecisionPlayer` leaf. The two perspectives are exact negatives by construction.

**Losses.** Policy heads: KL from the normalised MCTS visits to a softmax over the **legal candidates only**, over the
states of the head's decision types that have visits. Binary: KL to the normalised yes/no visits. Value: MSE to the
label. Total = sum.

**Leaf dropout.** In training, each leaf token is dropped (with its edges) with probability p (0.05 in the current
recipe; 0.2 in P2-1), except `IsDecisionPlayer`.

**Inference cache** (`cache.py`, `server.py`). A node's local-pass outputs depend only on what it points to
(recursively); XMage sends each node's 16-round subtree hash (`FeatureGraph.getStateHash`), and the server reads cached
local outputs for nodes it has seen, computing only new ones. Measured on CPU (8 games, test model): 3.60 vs 6.19 ms
of forward time per state (1.72x) and +23% search simulations per second with the cache.

---

## 4. Training recipe

**From random init** (the P2 / P2-1 recipe; data ≈ 1.2M states):
Adam, batch 64, lr 1e-4 cosine to 1e-5 over 12 epochs, leaf dropout 0.2, best checkpoint by held-out value
(validate every 10K steps and per epoch; holdout = every 5th game of each shard).

**End-to-end RL loop** (`runner.py`, `configs/run-entity.yml`; per generation g):
- Games: 8 Pauper decks; each deck plays as player A against three opponents with independently drawn decks: the
  offline heuristic MCTS, model g-2 and model g-1; 32 games per matchup (768 per generation); seed 0 for the draws.
- Search: 300 simulations, PIMC with the opponent's hand hidden on every seat, priority priors at temperature 1.5 on
  network seats from gen 1 (target priors off), `prior_bonus` 0, no Dirichlet noise, `max_pending` 8; moves sampled
  from visits^(1/T), T = 0.5 on network seats and 1.0 on offline seats.
- Model 0: 6 epochs, lr 1e-4 -> 1e-5 cosine. Model g >= 1: warm start from g-1, 3 epochs, lr 3e-5 -> 1e-5, on all
  generations so far (oldest dropped past 45 GB of shards). 20% of value labels replaced by the heuristic score
  (`--p-heuristic 0.2`). Every 5th game held out; the epoch with the lowest held-out value is served.
- Hardware: one RTX PRO 6000 pod; 4 JVMs x 8 game threads.

**On-policy (PPO, mtg-kernel).** The same network trained with clipped PPO; see section 5.3.

**Validation reporting.** Every val set reports totals and three decision kinds on their own: stack (any decision while
a stack object has a target), attack assignment (CHOOSE_TARGET in DECLARE_ATTACKERS), block assignment (CHOOSE_TARGET
in DECLARE_BLOCKERS with only attackers or StopChoosing as candidates).

---

## 5. Primary results

All held-out numbers are MSE (value) or KL to the MCTS visits (policy) on games held out of training, unless stated.
"Old" = the P2 architecture on XMage's earlier tree encoder; "new" = this specification. Sources are MageZero
`results/` (`value-perspective.md`, `gen3-training.md`, `gen5-data.md`, `mlp-vs-gnn.md`, `gnn-vs-mlp-summary.md`,
`experiments.md`, `e2e.md`, branch `graph-encoder-test` / `end2end`), mtg-kernel `docs/entities-findings.md` /
`entities-comparison-review.md`, and the Dec 13 experiments on `graph-encoder-flat`.

### 5.1 Direction of local message passing: read your context (down-down) vs your contents (up-up)

In the earlier tree encoder (ROOT -> PLAYER -> ZONE -> CARD/PERMANENT -> ABILITY containment), "down" passes made each
node attend over its leaves and its parents (its zone, owner, and anything pointing at it); "up" passes over its
children. The entity encoder flips the edges so that an entity points at its context (card -> owner, ability ->
source), so the current **up** passes implement what down-down did: **each entity reads the entities that give it
context.**

| comparison (gen0 Faeries, d256 unless noted) | result |
|---|---|
| held-out value, gen0-test A/B: up-up (v4) / one up + one down / down-down / down-down + player value | .037/.033, .034/.032, .034/.033, **.032/.031** |
| land judgement (value up after playing a land, P1 Burn mirror) | one run each: down-down 86%, up-down 62%; over 40 models and checkpoints: down-down mean 59%, up-up 43%, both spanning ≈15-90% (two trainings of one config can differ by ≈70 points) |
| "both" directions in one pass (d128, 2 seeds) | parallel: +.005 value and a larger train/held-out gap; sequential: level with down-down |
| pointer edges (targets, blockers) reversed vs kept, pick recipe, 2 seeds | no difference (.0322/.0318 both; target top-1 .835 vs .836) |
| 4 passes (up, up, down, down) | .0344/.0345 vs .0322/.0318; overfits |
| context-only up-up on the entity layout | best .0357 at epoch 3, then overfits; ≈.003 worse than entities |
| 1 vs 2 passes (d256) | total val loss 1.006 vs 0.905 |

Conclusion: two context-reading passes. Directions run sequentially, never in parallel.

### 5.2 Entity bag: cutting containment, keeping the edges that matter

P2-1 recipe (d128, 12 epochs, gen0 held-out), one seed each:

| layout | best held-out value | priority KL | priority top-1 | target top-1 | s/epoch (4090) |
|---|---|---|---|---|---|
| full tree (P2-1 pick) | .0322 | .0552 | .826 | .831 | ≈630 |
| zones flattened, players cut from objects | .0327 | .0560 | .823 | .831 | ≈630 |
| **entities**: only object -> own ability and pointer edges kept | .0329 | .0564 | .823 | .833 | **464** |
| leaves only (no internal edges) | .0335 | .0575 | .820 | **.802** | 690 |

Cutting the containment tree costs ≈.0007 value and ≈.001 priority KL (the global layers recover the rest; for
reference, ≈.004 of held-out value moved win rate ≈6 points) and trains 26% faster. Cutting pointer edges too costs 3
points of target accuracy: **targets, blockers, attachments and sources are the edges that matter.** The current
encoder is this entity layout emitted natively by XMage, with owner/controller as edges and the context direction of 5.1.

**Matched comparisons, current encoder vs P2 tree** (Dec 13; old shards converted to the entity graph with
`util/convert_tree.py`, faithfulness checked against XMage-emitted states; same splits, recipes, seeds and GPU types):

| run | held-out value, new vs old | policy | epoch time |
|---|---|---|---|
| P2-1 split, seed 0, epoch 12 | gen0 .033 vs .032; gen0-test .030 vs .030 | priority level/better, target ≈.001 worse | 480-497 s vs 610 s |
| P2-1 split, seed 1 (to epoch 5) | level or better (.035 vs .036) | level | slow host |
| PIMC-sampling split (online games), epoch 5-11 | level on the trained arm (.047-.048); .001-.004 worse on other sources | priority level/better | 429-457 s vs 487 s |

By decision kind (P2-1 seed 0, epoch 12): attack assignment and other target decisions level; stack decisions priority
better (−.0125 on gen0-test), target mixed; **block assignment worse** (value +.006, 15%). The native encoder's combat
edges fix this (5.5).

### 5.3 On-policy: the entity net vs mtg-kernel's net-8 (PPO)

mtg-kernel (Rust engine) trained MageZero's NetGraph on its own port of the XMage encoder (P2-1 settings, entity
layout, leaf dropout 0.1, down-down) against `kernel-policy-value-net-8` (64-wide MLP over the FlatV4 observation's 13
tensors, 1.23M parameters). Each arm self-play trains against 30% self, 50% previous net, 20% a fixed opponent; panels
of 1,944 games (≈±2.2 points).

- **PPO** for the entity net: one update per 1,620-game block, Adam lr 1e-4, minibatch 64 decisions, clip 0.2, GAE
  γ = 1, λ = 0.9, value coefficient 0.5, entropy 0 (2 passes from block 200: within noise of 1).
- **Entity net (PPO) vs net-8 (A2C, its native trainer)**: vs A48, 73.8% vs 59.8% at matched training games (~120K);
  vs g115, 65.0% (mean, blocks 150-245) vs 47.6%; vs Basilisk 1, 57.7% (block 135). Elo estimates ≈1,473-1,498 vs
  ≈1,349-1,358.
- **Entity net vs net-8, both PPO** (final runs `compare-ent-fix` / `compare-n8ppo-fix`, Dec 6-7):

  | opponent | entity net | net-8 (PPO) |
  |---|---|---|
  | g115 | 65.4% (block 100), 67.3% (150), ≈67% (180) | 55.4% (100), 57.6% (150), 60.1% (250) |
  | Basilisk 1 | 57.7% (100), 60.8% (175) | 45.7% (100), 53.0% (275) |
  | Basilisk 2 | 28.0% (25), 40.1% (100), 43.2% (175) | 33.2% (275) |

  The entity net leads by ≈10-13 points at matched blocks against every opponent.
- A2C with the entity net was unstable (shared 160-game updates, lr 4e-4: collapse to 22.8%); a logit cap
  (10·tanh(x/10)) flattened the policy and was removed. **Use PPO-style clipped updates on large blocks, no logit cap.**
- A first port that built the graph from net-8's own tensor (one head) lost to net-8 (34.6%): the encoder matters as
  much as the network.

### 5.4 Graph network vs MLP and vs attention without message passing

| model | params | notes |
|---|---|---|
| NetGraph d256 (GNN) | 9.1M | |
| NetGraph d128 | 2.46M | the P2 / current width |
| NetMLP d64 (reconstruction of Dama's MLPNet: per-object MLP over its leaves + ancestor sum, per-type pools) | 172K | no attention, no message passing |
| NetMLP d256, 2 blocks | 2.26M | |
| entity attention (Dama's entity encoder: 15 attention layers over [CLS, entity tokens], no local passes) | 9.04M | |

Held-out (legal-only policy loss for all):

| data | GNN | MLP d64 | MLP d256 |
|---|---|---|---|
| gen0 -> gen0 mirror (value / prio KL / target acc) | .039 / .052 / .794 | .038 / .053 / .763 | .039 / .054 / .757 |
| gen0 -> unseen gen1 (value) | .077 | .101-.105 | .096 |
| gen1, 3 seeds (value / KL / target) | .063-.074 / .075 / .758-.768 | .078-.083 / .080 / .733-.744 | .086 |
| F2 (4.37M states), best checkpoints (value / prio / target) | .0384 / .0528 / .0420 | .0436 | .0426 / .0580 / .0494 |
| **parameter-matched**: GNN d128 2.46M vs MLP d256 2.26M | **.0392 / .0556 / .0438** | | .0426 / .0580 / .0494 |
| PIMC (hidden-hand) states, value | .055-.065 | .118-.122 | |

The GNN's lead grows with data and survives parameter matching (80% of the full-size gap); widening the MLP closes a
third of it. In play (value-only search vs the offline search, 200 games per deck): GNN ahead by +6.6 (gen1, 11 of 13
decks), +8.1, +11.4 and +7.6 points across generations (one near-tie traced to a data-order artifact).

**Attention over entity tokens without local passes** (same size, 9.04M): level on gen0 (value .038/.037 vs
.037/.033; priority KL .050) but .002-.006 worse on value and policy almost everywhere under the warm-start recipe on
gen0-gen3 (e.g. gen3 self-play .046/.061 vs .040/.055; PIMC .065/.098 vs .060/.085). Local typed passes over the
encoder's edges beat letting attention discover the structure.

Inference: the MLP is ≈3x cheaper per state uncached (0.5 vs 1.5 ms), but with the subtree cache the GNN forward is
≈3 ms vs the MLP's 7 ms served.

### 5.5 The current encoder in the end-to-end loop

End-to-end run on XMage `graph-encoder-flat` (`9a2bcee5`) vs run 1 (old tree encoder, P2 net), identical settings,
decks, matchup seed and games per matchup; each model held out on its own run's games.

Model 0 (gen 0: 768 offline-search games; new: 120.5K training decision states, old: 113.1K, as the new encoder
also records choices, amounts and trigger orderings):

| held-out | new | old (run 1) |
|---|---|---|
| value (epoch 6) | **.051** | .057 (best .055) |
| priority | **.074** | .078 |
| target | **.093** | .107 |
| choose_use | **.113** | .125 |
| block assignment: value / target | **.0640 / .1418** | .0754 / .1553 |
| attack assignment: value / target | **.0563 / .0521** | .0614 / .0640 |
| stack decisions: value / target | **.0712 / .1214** | .0769 / .1351 |
| train-held-out gap, value / target | .015 / −.001 | .018 / .009 |

The native combat encoding (`CandidateChoice` from each candidate to the deciding object, `DecisionSource` on ROOT,
`blocked` from blocker to attacker) reverses the block-assignment deficit of 5.2. An ablation on converted data that
added the candidate edges but dropped `DecisionSource` improved block value but worsened block targeting (+.008-.010,
monotonically through 12 epochs, not overfitting), suggesting the ROOT source edge matters.

---

## 6. Supplementary findings

Each from MageZero's d128/d256 gen0 Faeries experiments unless noted (`value-perspective.md`, `gen5-data.md`,
`gen3-training.md`, `experiments.md`).

- **Small embedding init (std 0.02).** Best held-out value .0340-.0343 vs .0351-.0353 (all-node) and .0341 vs
  .0357-.0370 (legal-only) at std 1; at std 1 the tables barely train (median row change 6% vs 150%).
- **Cosine LR, 1e-4 -> 1e-5.** Best and last checkpoints agree within .0001 (constant LR: up to .0017 apart);
  .0325/.0326 (all-node) at 8 epochs.
- **Leaf dropout.** Removes seed-specific single-feature reliance (≤ +.005 per removed leaf vs +.09-.11 for
  `IsActivePlayer` without it) and makes seeds agree; slows fitting slightly at equal epochs. 0.05 beat 0.2 at all 21
  matched points on 1.2M+ states (−.0009 to −.0017); 0.2 used on the smaller P2-1 data.
- **No player names.** With seat names (PlayerA/B) a legal-only model memorises value by seat (held-out .073, train
  .032); without them .035, and the best policy. The encoder now names every player "player".
- **Legal-only policy loss.** Softmax over the legal candidates rather than every node of the head's type: non-pass
  top-1 .452 -> .864; in play 76.5% vs 71.2% against the offline search and 54-46 head-to-head (d256), level at d128,
  despite all-node's slightly lower held-out value.
- **Value from the player tokens** (tanh(own − opponent)): .032/.031 vs .037/.033 from CLS (d256, with down-down);
  reading ROOT changes nothing. Exact antisymmetry between perspectives by construction.
- **Scaled numeric values** (v/20 times one vector) vs value buckets: level to slightly better held-out (.0320-.0322
  with the full recipe), ordered by construction (bucket rows had no order: adjacent cosine .04-.08).
- **MSE vs cross-entropy value loss:** no gain from CE (.0388 vs .0384).
- **d128 vs d256:** d128 matches d256 on held-out value (.0357-.0370 vs .0373-.0381) and its seeds agree in play
  (74-76.5% vs 64-80%); ≈1.7x the throughput (6.8K vs 3.9K states/s).
- **Flattening zones / entity dropout:** flattening alone is level (.0323-.0333); dropping whole cards/permanents
  (p 0.05) is .001-.0015 worse and worse in play (Burn 52% vs 58%).
- **Registers** (4 extra global tokens): best gen0-test value of one seed (.031/.029), within noise.
- **Checkpoint averaging** (last 4): −.0008 to −.0018 held-out value; doesn't remove seed dependence.
- **TD discount 0.92** for value labels: 0.95 and 0.98 are worse held-out (.039, .087-.099) and in play (Burn 45.5%
  vs 58.0%).
- **Warm start** each generation from the previous model at lr 3e-5 (cosine to 1e-5), 3-6 epochs: better than lr 1e-4
  (which forgets earlier data) or training from scratch; pick the checkpoint by held-out value.
- **Heuristic value labels (p 0.2):** +.002-.004 on network games, −.006 on offline-search games; level in play.
- **Hidden information.** Train and serve with the opponent's hand hidden for PIMC search; the GNN's value on hidden-hand
  states is about half the MLP's error.
- **Most-visited vs sampled moves in self-play data:** a model trained on most-visited-move games beat one trained on
  sampled-move games (63.5% vs 51.3% against P2-1).
- **Held-out value is a weak proxy for play:** P2-3 was 3% better on held-out value than P2-3b but +3.8 points in play
  over P2-2; a data-order change of ≈.004 value moved win rate 6 points.
- **Inference cache.** Reuses ≈95% of internal nodes across search states; 2.1x at 512 states per batch on GPU; 1.72x
  per state on CPU in the full pipeline with the current encoder. Only possible when a node's local output depends on
  the subgraph it points to, and the graph reaches the network as XMage sent it (no post-processing in Python).

---

## 7. Notes for re-implementation

- Anything with a game state of typed objects and references can use this: map objects to typed nodes, properties to
  shared leaves (hashed names + integer values), and references to labelled edges from the referrer to the referent.
  Put each decision's options on existing nodes, point every option at the object making the choice, and keep that
  object on ROOT.
- Batching: the reference uses 64 states per training step and 128-state inference batches; PPO used 64-decision
  minibatches on 1,620-game blocks.
- Hash leaves by name so new cards and features need no table change in the encoder; grow the embedding table
  append-only, with deterministic per-id initial rows.
- Keep the value antisymmetric (player tokens) and the policy legal-only.
