# MageZero GNN: architecture and encoder spec

**Abstract.** The game state is encoded as a bag of entities (players, cards, permanents, stack objects, abilities)
with hashed feature leaves and a few edges, each running from an entity to what it refers to. The network runs two
local attention passes along those edges ("down-down": every entity reads its context), then two global attention
layers over all entities. Legal actions are nodes; the policy is a softmax over them; value is tanh(own player token
− opponent's). 2.1M parameters at d128. Trained on MCTS search targets in XMage and, unchanged, with PPO in
mtg-kernel, where it beat that engine's own network by 9-13 points under the same recipe.

| | canonical implementation |
|---|---|
| Encoder | `WillWroble/mage`, branch `graph-encoder-flat`, `9a2bcee5`: `Mage.Server.Plugins/Mage.Player.AI/src/main/java/mage/player/ai/encoder/StateEncoder.java`, `FeatureGraph.java` |
| Network, training, loop | `WillWroble/MageZero`, branch `graph-encoder-flat-e2e`, `9a3065f`: `src/magezero/model.py`, `dataset.py`, `train.py`, `cache.py`, `runner.py`, `configs/run-entity.yml` |

---

## 1. Design

```
state + decision ──encoder──> entity graph
   typed nodes   ROOT, PLAYER, CARD, PERMANENT, STACK_OBJECT, ABILITY
   leaves        one per feature (hashed name, integer value), shared between entities
   edges         entity -> what it refers to (ability -> source, card -> owner, ...)
2 local passes   each entity attends over [itself, its leaves, the entities it points at]
                 one transformer layer per node type per pass
2 global layers  self-attention over [CLS, all entities]
heads            priority (per ABILITY node), target (per entity), yes/no (CLS), value (PLAYER tokens)
```

1. **Entity bag.** No zone nodes, no containment tree. Zone is a leaf on the card.
2. **Down-down.** Edges point from an entity to its context and both local passes follow them. Nothing reads its
   contents. (The code calls these "up" passes because it aggregates along the stored edges; with the edges pointing
   at context it is the down-down design of the earlier tree encoder.)
3. **Actions are nodes.** Every legal option is a node of the graph. Policy loss and softmax cover legal nodes only.
4. **Value from the two player tokens**, antisymmetric by construction. Players are not named.
5. **Hashed, shared leaves.** No feature table in the encoder; small-variance embedding init.
6. **Cacheable.** An entity's local output depends only on what it points at, so it is cached by subgraph hash.

---

## 2. Encoder

### 2.1 Graph

| | |
|---|---|
| Typed node | type only; gets a name leaf (card name, ability text). Both players are named `player`. |
| Leaf | id = `hash64(name) mod (2^31 − 1)`, plus an integer value (0 if non-numeric). One node per feature per state, shared. |
| Edge | directed, labelled (label hashed): reader → read. One edge per ordered pair; a later label overwrites. |
| Size | ≈240 nodes per state: ≈90 entities, ≈150 leaves. |

### 2.2 Entities

| node | leaves | edges out (label → target) |
|---|---|---|
| ROOT | step, `TurnNumber`, decision type, decision text, `StackSize` | `DecisionSource` → object asking for the choice; `ChoicePile`, `KeyChoicePile`, `AmountPile`, `TriggerOrderOptionPile` → option nodes |
| PLAYER | `IsDecisionPlayer`, `IsActivePlayer`, `LifeTotal`, `HandSize`, `LibrarySize`, `GraveyardSize`, `BattlefieldSize`, `CanPlayLand`, mana pool, counters, per-turn counts | `TARGET@k` → picks so far in the current multi-pick decision; `attachment` |
| CARD | name, types, subtypes, colors, mana cost, `ManaValue`, counters, zone | `owner` → player; `CandidateChoice` → decision source |
| PERMANENT | as CARD, plus `Tapped`, `SummoningSick`, `CanAttack`, `CanBlock`, `Attacking`, `PassedInCombat`, `Damage`, `Power`, `Toughness`, status flags | `controller` / `owner` → player; `blocked` → attacker; `defender`; `attachment`, `imprinted`, `paired`, `ExileSource`; `CandidateChoice` |
| STACK_OBJECT | rules text, `Depth`, `Kicks`, `XValue`, cost tags, chosen modes | `controller` → player; `CardSource` → card; `TARGET@i` → targets |
| ABILITY | rules text, costs, effect text per mode, `ManaAbility`, `CanActivate`, trigger event, limits | `source` → its card, permanent or player |

Option-only nodes: `PassAbility` (ABILITY), `StopChoosing` (CARD), one ABILITY node per choice string or amount.

### 2.3 Decisions

| decision | candidates | head |
|---|---|---|
| `PRIORITY` | playable ABILITY nodes, `PassAbility` | priority |
| `CHOOSE_NUM`, `MAKE_CHOICE` | amount / choice ABILITY nodes | priority |
| `CHOOSE_TARGET` (targets, attack and block assignment, trigger order) | the objects themselves, `StopChoosing` | target |
| `CHOOSE_USE` | yes / no | CLS |

- One pick per state. Multi-part decisions are sequences; forced picks produce no state.
- Combat is one creature at a time: each attacker picks a defender, each blocker picks an attacker.
- Each candidate of a target decision has a `CandidateChoice` edge to the decision source; ROOT has `DecisionSource`.
- Hidden information: the opponent's hand is not encoded (`HandSize` is).

---

## 3. Network (`NetGraph`)

| | |
|---|---|
| width / heads / FF | 128 / 4 / 256 (GELU), dropout 0 |
| local passes | 2, separate weights, 6 pre-norm layers each (one per node type) |
| type order within a pass | PLAYER, PERMANENT, CARD, STACK_OBJECT, ABILITY, ROOT; later types see earlier ones updated |
| local layer | node attends over [itself, each out-neighbor + edge-label embedding]; only the node's query is computed |
| global | 2 pre-norm layers + LayerNorm over [CLS, entities]; no positional encoding |
| embeddings | typed node: type vector. Leaf: row + (value / 20) × one learned vector. Init N(0, 0.02²). |
| vocabulary | ids seen in > 10 training states; append-only; unseen leaves dropped with their edges |
| heads | MLP 128 → 256 → out: priority and target per node, yes/no on CLS, value = tanh(s_own − s_opp) on PLAYER tokens |
| losses | KL to target over legal candidates (priority, target, yes/no) + value MSE, unweighted sum |
| leaf dropout | each leaf dropped in training with p = 0.05 (0.1-0.2 at ≈1M states), except `IsDecisionPlayer` |
| parameters | 1.99M + 128 per vocabulary row; 2.14M with the 8-deck vocabulary |
| cache | local outputs keyed by the encoder's 64-bit subgraph hash (`cache.py`); global layers always run |

---

## 4. Training

| | search data (AlphaZero-style) | on-policy (PPO) |
|---|---|---|
| optimizer | Adam, no weight decay | Adam |
| minibatch | 64 states | 64 decisions |
| lr | 1e-4 → 1e-5 cosine from scratch; 3e-5 → 1e-5 warm start | 1e-4 |
| epochs | 12 from scratch on ≈1M states (6 for model 0 of the loop); 3 per warm start | 1-2 passes per 1,620-game block |
| policy target | normalized visit counts | clipped PPO, clip 0.2, ratio per decision |
| value target | `label_i = 0.92·label_{i+1} + 0.08·rootvalue_i` from the result | GAE γ 1, λ 0.9; value coef 0.5; entropy 0 |
| leaf dropout | 0.05 | 0.1 |
| loop | warm start each generation from the last model on all games so far; 20% heuristic value labels | 30% self, 50% previous block, 20% fixed opponent |
| checkpoint | lowest held-out value loss; hold out whole games (every 5th) | |

Requirements seen in both: minibatches of 64 at lr ≤ 1e-4; no cap on logits; a per-batch token budget (the global
layers pad to the largest state); never present a combinatorial option list as one decision.

---

## 5. Primary results

Value = held-out MSE. KL = held-out KL from search visits to the policy over legal candidates. Top-1 = agreement with
the search's most-visited move. A / B = first / second seat of the Faeries mirror test set (63.5K states).

### 5.1 Down-down vs up-up

d256, 9.1M, 1.5M states, 4 epochs, seed 0; only the pass direction differs.

| passes | value A / B | priority KL | priority top-1 |
|---|---|---|---|
| up, up | .037 / .032 | .173 / .171 | .654 / .647 |
| up, down | .034 / .032 | .069 / .066 | |
| **down, down** | .034 / .033 | **.068 / .068** | **.782 / .774** |

The table uses the all-node policy loss. Under the final recipe (legal-only loss, d128, one seed): down-down value
.0329, priority KL .056; up-up .0357, .065.
Burn land drops skipped (Pass as top move, first three drops): down-down 19%, up-up 55-58%.

### 5.2 Cutting containment; the edges that matter

Down-down, final recipe, d128, seed 0, held-out games.

| edges kept between entities | value | priority KL | priority top-1 | target top-1 | s / epoch |
|---|---|---|---|---|---|
| full tree (ROOT → player → zone → card → ability) + pointers | .0322 | .0552 | .826 | .831 | 630 |
| zones and player containment cut | .0327 | .0560 | .823 | .831 | 630 |
| **card → ability and pointers only** | .0329 | .0564 | .823 | .833 | **464** |
| none | .0335 | .0575 | .820 | **.802** | 690 |

Containment costs .0007 value and .001 KL to remove and training is 26% faster. Pointer edges (targets, blockers,
attachments) are worth 3 points of target top-1.

### 5.3 mtg-kernel, on-policy: entity net vs net-8

Same PPO recipe for both (§4), from scratch, one RTX 4090 each, 1,944 evaluation games per cell (±2.2). The entity net
is `NetGraph` (down-down, entity layout) on a Rust port of the encoder. Win rate, entity net / net-8:

| blocks trained | vs g115 | vs Basilisk 1 | vs Basilisk 2 |
|---|---|---|---|
| 50 | **62.6** / 51.5 | **53.9** / 41.0 | **35.4** / 25.7 |
| 100 | **65.4** / 55.4 | **57.7** / 45.7 | **40.1** / 28.1 |
| 175 | **67.8** / 58.6 | **60.8** / 48.9 | **43.2** / 30.1 |
| 275 | (stopped at 181) / 60.9 | / 53.0 | / 33.2 |

Net-8 with its default trainer (A2C): 59.8% vs A48 and 47.6% vs g115, where the entity net (PPO) scored 73.8% and
63-64%. A block takes the entity net 9 minutes and net-8 6.

### 5.4 Down-down vs the MLP and entity-transformer baselines

Data-matched: all trained on the same 1.5M first-generation Faeries states, tested on the mirror test set.
Entity transformer = per-entity tokens (pooled leaf features + ancestor context) into 15 self-attention layers.
MLP = the same per-entity tokens pooled into an MLP.

| model | parameters | value A / B | priority KL | priority top-1 |
|---|---|---|---|---|
| MLP d64 | 0.2M | .041 (both seats) | not logged | not logged |
| entity transformer d256 | 9.04M | .038 / .037 | .050 / .051 | .799 / .794 |
| **down-down GNN d256** | 9.12M | **.036 / .034** | **.045 / .046** | **.816 / .814** |

The entity transformer row had player names in its input; the GNN row has them masked (§6).
Missing: an MLP trained beside a down-down GNN at matched parameters, and any baseline in play against a down-down
GNN.

---

## 6. Supplementary findings

Faeries first-generation data, d128, held-out value, unless noted.

| finding | evidence | used |
|---|---|---|
| Small embedding init | std 0.02 vs 1: .0341 vs .0358 (mean of 4 runs); at std 1 the tables barely move | 0.02 |
| Cosine schedule | 1e-4 → 1e-5: .0332 vs .0358 constant; last checkpoint within .0001 of best | yes |
| Leaf dropout | makes seeds agree on features used; 0.05 beat 0.2 at 21 of 21 checkpoints on 9.8M states (−.001 value and KL) | 0.05 |
| Warm start | 3e-5 beats 1e-4 on new data and forgets less; best epoch is the 2nd or 3rd; needs the full buffer | 3 epochs |
| Checkpoint choice | one recipe, two data orders: .0386 vs .0422 value, 48.8% vs 42.6% in play | lowest held-out value |
| Masking player names | with names + legal-only loss: train .032, held-out .073; masked: .035 | masked |
| Legal-only vs all-node loss | non-Pass top-1 .452 → .864; in play 76.5% vs 71.2% (600 games), level at d128 | legal-only |
| Player-token value | .034 / .032 vs .037 / .033 from CLS (up-up); .032 / .031 vs .034 / .033 (down-down) | yes |
| Scalar value encoding | value / 20 vs 32 buckets: level (.0317-.0322), ordered by construction | scalar |
| Flattening zones | .0323-.0333 vs .0318-.0335 | no zone nodes |
| d128 vs d256 | .0364 vs .0377; in play 74-76.5% vs 64-80% across seeds; 1.75× throughput | d128 |
| Passes | 2 vs 1: summed loss 0.905 vs 1.006; 4 passes (up, up, down, down) overfit (.0344 vs .0322) | 2 |
| Both directions per pass | sequential: level; all types at once: +.005 | no |
| Pointer direction, reverse edges | target ↔ spell either way or both: no measurable change | as emitted |
| MSE vs cross-entropy value | .0384 vs .0388 | MSE |
| Value discount | 0.92 vs 0.95 in play: Burn 58.0% vs 45.5% | 0.92 |
| Heuristic value labels (20%) | 48.4% ± 0.9 vs control over 3,200 games; early land skips 9.7% vs 11.0% | in the loop |
| Value head alone | overfits (train .026, held-out .042) | train jointly |
| Cache | 1.72× forward time per state on CPU, +23% simulations/s; 93% of entity tokens reused | on |
| Flat encoder vs tree encoder | converted data: .033 / .055 / .064 vs .032 / .054 / .063 (value / priority / target), 12-21% faster. Native, loop model 0, different games: .051 / .074 / .093 vs .057 / .078 / .107 | flat |
| Combat edges (`blocked`, `CandidateChoice`, `DecisionSource`) | unconfirmed: block-assignment value .0640 vs .0754 for the tree at loop model 0; not isolated | as emitted |
| PPO passes | 2 vs 1: 66.3% vs 65.8% | either |
| A2C on the entity net | one step per 160 games at lr 4e-4: unstable (64% → 23%); a logit cap made it worse | PPO |

Sources: MageZero `results/value-perspective.md`, `experiments.md`, `gen3-training.md`, `gen5-data.md`,
`caching.md`; mtg-kernel `docs/entities-matched-ppo-findings.md`, `entities-findings.md`.
