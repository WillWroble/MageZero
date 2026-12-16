# MageZero GNN: architecture and encoder spec

**Abstract.** The game state is encoded as a bag of entities (players, cards, permanents, stack objects, abilities)
with hashed feature leaves and a few edges, each running from an entity to what it refers to. The network runs two
local attention passes along those edges ("down-down": every entity reads its context), then two global attention
layers over all entities. Legal actions are nodes; the policy is a softmax over them; value is tanh(own player token
− opponent's). 2.1M parameters at d128. Trained on MCTS search targets in XMage and, unchanged, with PPO in
mtg-kernel, where it beat that engine's own network by 9-13 points under the same recipe.

| | canonical implementation |
|---|---|
| Encoder | `WillWroble/mage`, branch `graph-encoder-flat`, `bd920eb4`: `Mage.Server.Plugins/Mage.Player.AI/src/main/java/mage/player/ai/encoder/StateEncoder.java`, `FeatureGraph.java` |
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
   For this reason candidates have no edge to the object making the choice: such an edge would change every
   attacker's cache key at each blocker of a combat (and it hurt block decisions, S2).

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
| ROOT | step, `TurnNumber`, decision type, decision text, `StackSize` | `OptionPile` → revealed cards offered as options; `ChoicePile`, `KeyChoicePile`, `AmountPile`, `TriggerOrderOptionPile` → option nodes |
| PLAYER | `IsDecisionPlayer`, `IsActivePlayer`, `LifeTotal`, `HandSize`, `LibrarySize`, `GraveyardSize`, `BattlefieldSize`, `CanPlayLand`, mana pool, counters, per-turn counts | `TARGET@k` → picks so far in the current multi-pick decision; `attachment` |
| CARD | name, types, subtypes, colors, mana cost, `ManaValue`, counters, zone | `owner` → player; `DecisionSource` → ROOT if it is the object making the choice |
| PERMANENT | as CARD, plus `Tapped`, `SummoningSick`, `CanAttack`, `CanBlock`, `Attacking`, `PassedInCombat`, `Damage`, `Power`, `Toughness`, status flags | `controller` / `owner` → player; `defender` and `blocker` (an attacker → its defender and its declared blockers); `attachment`, `imprinted`, `paired`, `ExileSource`; `DecisionSource` → ROOT if it is the object making the choice |
| STACK_OBJECT | rules text, `Depth`, `Kicks`, `XValue`, cost tags, chosen modes | `controller` → player; `CardSource` → card; `TARGET@i` → targets |
| ABILITY | rules text, costs, effect text per mode, `ManaAbility`, `CanActivate`, trigger event, limits | `source` → its card, permanent or player |

Option-only nodes: `PassAbility` (ABILITY, no edges), `StopChoosing` (CARD, `owner` → the deciding player), one ABILITY
node per choice string or amount.

### 2.3 Decisions

| decision | candidates | head |
|---|---|---|
| `PRIORITY` | playable ABILITY nodes, `PassAbility` | priority |
| `CHOOSE_NUM`, `MAKE_CHOICE` | amount / choice ABILITY nodes | priority |
| `CHOOSE_TARGET` (targets, attack and block assignment, trigger order) | the objects themselves, `StopChoosing` | target |
| `CHOOSE_USE` | yes / no | CLS |

- One pick per state. Multi-part decisions are sequences; forced picks produce no state.
- Combat is one creature at a time: each attacker picks a defender, each blocker picks an attacker.
- Candidates have no edge to the decision source. The decision source reads ROOT (`DecisionSource`), and
  `StopChoosing` reads the deciding player (`owner`).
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
| options (`graph-encoder-flat`) | `root_first` (ROOT first in each pass), `interleave` (local, global, local, global), `registers`, `local_d_model` / `local_n_heads` / `local_d_ff`; all off in the canonical network. Results: S2 |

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

Only the pass direction differs within each table. Priority KL and top-1 are always scored over the legal
candidates, whichever loss the model was trained with.

**Trained with the all-node policy loss** (softmax over every node of the head's type; d256, 9.1M, 1.5M states,
4 epochs, seed 0; mirror test set):

| passes | value A / B | priority KL | priority top-1 |
|---|---|---|---|
| up, up | .037 / .032 | .173 / .171 | .654 / .647 |
| up, down | .034 / .032 | .069 / .066 | |
| **down, down** | .034 / .033 | **.068 / .068** | **.782 / .774** |

**Trained with the legal-only policy loss** (the loss the design uses; final recipe, d128, 1.2M states, 12 epochs,
seed 0; held-out games):

| passes | value | priority KL |
|---|---|---|
| up, up | .0357 | .065 |
| **down, down** | **.0329** | **.056** |

The gain is much larger under the all-node loss, where the up-up model also has to learn legality (26% of its
probability went to illegal nodes). Under the legal-only loss it is 8% on value and 14% on priority KL, from one
pair of runs.
Burn land drops skipped (Pass as top move, first three drops): down-down 19%, up-up 55-58%. Variants and caveats: S1.

### 5.2 Cutting containment; the edges that matter

Down-down, final recipe, d128, seed 0, held-out games.

| edges kept between entities | value | priority KL | priority top-1 | target top-1 | s / epoch |
|---|---|---|---|---|---|
| full tree (ROOT → player → zone → card → ability) + pointers | .0322 | .0552 | .826 | .831 | 630 |
| zones and player containment cut | .0327 | .0560 | .823 | .831 | 630 |
| **card → ability and pointers only** | .0329 | .0564 | .823 | .833 | **464** |
| none | .0335 | .0575 | .820 | **.802** | 690 |

Containment costs .0007 value and .001 KL to remove and training is 26% faster. Pointer edges (targets, blockers,
attachments) are worth 3 points of target top-1. The flat encoder against the tree, and the combat edges: S2.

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
63-64%. A block takes the entity net 9 minutes and net-8 6. Details: S3.

### 5.4 Baselines: MLP and entity transformer

Both baselines were trained beside **up-up** GNNs, so the tables below are a floor. §5.1 gives the step from up-up to
down-down on top of it.
MLP = per-entity tokens (pooled leaf features + ancestor context) pooled into an MLP.
Entity transformer = the same tokens into 15 self-attention layers, no local passes.

**Up-up GNN vs MLP, matched parameters and data** (4.4M states, four generations, mean of five held-out sets):

| model | parameters | value | priority KL | target KL |
|---|---|---|---|---|
| MLP d256 | 2.26M | .0426 | .0580 | .0494 |
| up-up GNN d128 | 2.46M | **.0392** | **.0556** | **.0438** |

In play against the heuristic search (200 games per deck, same data for both): up-up GNN ahead by +6.6 (13 decks),
+8.1 (3), +7.6 (6) points across three generations.

**Up-up GNN vs entity transformer, matched parameters and data** (9.1M vs 9.04M, four generations, warm starts;
value / priority KL):

| held-out set | up-up GNN (ver15) | entity transformer |
|---|---|---|
| mirror test set | **.031 / .052** | .033 / .056 |
| latest self-play games | **.040 / .055** | .046 / .061 |
| hidden-hand games | **.060 / .085** | .065 / .098 |

Worse on value on 12 of 14 sets and on priority on 13 of 14.

**Then down-down over up-up** (§5.1; same size and data within each pair):

| policy loss | passes | value | priority KL | priority top-1 |
|---|---|---|---|---|
| all-node | up, up | .037 / .032 | .173 / .171 | .654 / .647 |
| all-node | down, down | .034 / .033 | .068 / .068 | .782 / .774 |
| legal-only | up, up | .0357 | .065 | |
| legal-only | down, down | .0329 | .056 | |

Final recipe (down-down, legal-only, P2-1) on the mirror test set: value .031, priority KL .041 / .042, top-1
.827 / .819. The baselines above were all trained with the legal-only loss.

So the baselines sit below up-up, and down-down sits above it. The only direct row: entity transformer .038 / .037,
.050 / .051, .799 / .794 against down-down d256 .036 / .034, .045 / .046, .816 / .814 on the same data (S4).

---

## Supplement

### S1. Direction of the local passes, in detail

**How much of the §5.1 gain is direction once the loss is legal-only?** Less, and it is not cleanly measured. The
legal-only loss (S5) removes the legality problem by itself: an up-up GNN trained with it already reached priority
KL .052 and top-1 .795 (a smaller training set, names kept), and down-down with the legal-only loss and names kept
is at .052 / .055 and .800 / .794. The further gains came with later steps of the recipe, none of which has an up-up
twin:

| step (mirror test set, first / second player) | priority KL | priority top-1 |
|---|---|---|
| up-up, all-node loss | .173 / .171 | .654 / .647 |
| down-down, all-node loss | .068 / .068 | .782 / .774 |
| + player-token value, legal-only loss, names masked | .045 / .046 | .816 / .814 |
| final recipe (d128, small init, scalar values, cosine, leaf dropout) | .041 / .042 | .827 / .819 |

The one same-recipe pair under the legal-only loss (final recipe, d128, one seed):

| | value | priority KL | train value at the end |
|---|---|---|---|
| down, down on the entity layout | **.0329** | **.056** | .034 |
| up, up on the same nodes, abilities reading their card | .0357 (best, epoch 3; .0371 at the end) | .065 | .027 |

Up-up leads for three epochs and then overfits. Down-down is .003 better on value and 14% better on priority.

**Variants that did not beat down-down** (d128, held-out value, two seeds each unless noted):

| variant | result | against down-down |
|---|---|---|
| both directions in one pass, types updated in order | .0352 / .0353 | level (.0351 / .0353) |
| both directions, all types updated at once | .0397 / .0408 | worse by .005, and a larger train / held-out gap |
| four passes: up, up, down, down | .0344 / .0345 | worse (.0322 / .0318); overfits from epoch 5-8 |
| pointer edges kept in their original direction inside down passes | .0322 / .0318, target top-1 .836 / .833 | level (.0322 / .0318, .835 / .835) |

**In behavior.** The earlier up-up models learned to skip land drops. Piloting Burn against the heuristic search
(300 simulations, 200 games):

| model | Pass is the search's top move on the first three land drops | win rate |
|---|---|---|
| up-up, 4 generations of data (ver15) | 54.8% | 47.0% |
| up-up, Pauper data (P1) | 57.5% | 37.5% |
| down-down, first-generation data only | 19.3% | 43.0% |
| down-down + player value, first-generation data only | 24.1% | 46.0% |

Against the up-up model trained on the same data (v4), down-down + player value skipped about half as often on the
four decks where both have game records, at the same win rate over 8 decks (63.8% against 63.6%, 1,600 games each,
on different engine builds). Nothing measured shows down-down winning more games than up-up by itself; the up-up
control on the final recipe was never run.

**Caveats.** One seed per row in the first table. All direction experiments ran on the tree encoder: the canonical
network is down-down by construction, and an up variant of it (edges reversed in the encoder) was never trained. A
counterfactual probe of land judgment (does the value rise when a skipped land is played?) favored down-down on
average (59% against 43% over 40 checkpoints) but ranged 15-90% within each group, so it is not evidence on its own.

### S2. Flat encoder vs tree encoder, and the combat edges

**Flat entity encoder against the full tree, same data.**

The old training data was converted to the entity graph and the final recipe rerun (seed 0, 12 epochs, same
held-out states). This first conversion matched the entity encoder as it stood before the combat edges of S2:
attackers read their blockers, and candidates had no edge to the deciding object.

| held-out set | metric | full tree | entity graph |
|---|---|---|---|
| held-out games | value / priority KL / target KL | .032 / .054 / .063 | .033 / .055 / .064 |
| mirror test set | value / priority KL / target KL | .030 / .040 / .046 | .030 / .040 / .047 |
| | parameters | 2.45M | 2.19M |
| | s / epoch (RTX 4090) | 610 | 480-497 |

Level overall, 12-21% faster. A second seed (compared through epoch 5) and one run on self-play data with hidden
hands agreed: level on the data trained on, priority level or better, value .001-.004 worse on data from other
sources until epoch 11, where it was level.

By decision kind, on the held-out games (paired differences on the same states):

| decision kind | metric | full tree | entity graph | difference ± SE |
|---|---|---|---|---|
| block assignment (23.8K states) | value | .0375 | .0436 | **+.0060 ± .0007** |
| | target KL | .1141 | .1157 | +.0015 ± .0007 |
| attack assignment (71.0K) | value | .0377 | .0379 | +.0002 ± .0003 |
| | target KL | .0451 | .0457 | +.0006 ± .0002 |
| other target decisions (42.9K) | value | .0330 | .0331 | +.0002 ± .0003 |
| | target KL | .0651 | .0651 | +.0000 ± .0002 |
| decisions with a targeted spell on the stack (12.7K) | value | .0373 | .0401 | **+.0028 ± .0007** |
| | priority KL | .0565 | .0551 | −.0014 ± .0009 |
| | target KL | .0870 | .0880 | +.0010 ± .0008 |

The whole loss sat in one place: the value of positions in the middle of a block assignment, 16% worse.

**Combat edges (unconfirmed).**

Two changes were tried on the converted data, then the encoder was changed and tested natively.

| encoding | block value | block target KL | stack target KL |
|---|---|---|---|
| full tree | .0375 | .1141 | .0870 |
| entity graph, first conversion | .0436 | .1157 | .0880 |
| + blocker → attacker, candidate attackers → deciding blocker (replacing ROOT's `DecisionSource` there), target → spell | .0413 | **.1256** | .0868 |

- The candidate edges closed half of the value gap, but choosing which attacker to block got 9% worse. The gap was
  there from epoch 1 and narrowed through epoch 12, so it is not overfitting.
- The reverse target edge changed nothing measurable (±.001 on every stack metric). Two global layers already
  connect a spell and its target.

The next encoder (`9a2bcee5`, since replaced: see below) kept what helped and restored what was removed: `blocked` from blocker to
attacker, `CandidateChoice` from every candidate of every target decision to the object making the choice, and
`DecisionSource` kept on ROOT. It has no reverse target or ownership edges. Tested in the self-play loop against
the same loop on the full tree (run 1), same decks, matchups, seed and settings, generation 0 (768 games of the
heuristic search), each model on its own run's held-out games:

| decisions | metric | full tree (run 1) | **canonical entity encoder** |
|---|---|---|---|
| all | value | .057 | **.051** |
| | priority KL | .078 | **.074** |
| | target KL | .107 | **.093** |
| | yes/no KL | .125 | **.113** |
| block assignment (≈1.8K states) | value | .0754 | **.0640** |
| | target KL | .1553 | **.1418** |
| attack assignment (≈4.7K) | value | .0614 | **.0563** |
| | target KL | .0640 | **.0521** |
| decisions with a targeted spell on the stack (≈1.6K) | value | .0769 | **.0712** |
| | target KL | .1351 | **.1214** |

Lower on every head and every decision kind, and at every one of the 6 epochs on the totals. The block deficit of
S2 is reversed (value −15%, target −9%). The gap between training and held-out loss is also smaller (value .015
against .018; target −.001 against .009).

**Caveats.** The two runs played different games (same distribution, different XMage builds), so this is not a
same-state comparison. It is one model, the first of the loop, on 120K states; the per-kind sets move by about
±.004 between epochs. The new encoder also records decisions the old one could not (choices, amounts, trigger
orders), 6.5% more states. Which of the three combat edges matters most was not isolated; keeping `DecisionSource`
on ROOT is the leading explanation.

**Revisited on matched data (Dec 15): the candidate edges were the problem.** The comparison above was on
different games. Converting the same P2-1 games to each encoding and training the same recipe (d128, leaf dropout
0.05, 6 epochs, seed 0) showed `9a2bcee5` behind the full tree on blocks, and found an encoding that beats it.
Block decisions were split in two: *block or not* (the model's top pick is StopChoosing exactly when the search's
is) and *which attacker* (the top attacker, scored where the search blocks and at least two attackers are offered).

| encoding (gen0 / gen0-test) | block value | block target KL | block or not | which attacker | attack target KL | total |
|---|---|---|---|---|---|---|
| full tree | .0379 / .0325 | .1186 / .1064 | .820 / .795 | .729 / .724 | .0447 / .0300 | .201 / .166 |
| `9a2bcee5` (`CandidateChoice`, `blocked`) | .0420 / .0331 | .1391 / .1179 | .803 / .783 | .675 / .684 | .0448 / .0281 | .203 / .164 |
| **`bd920eb4`** (no candidate edges, `blocker`, source → ROOT, StopChoosing → decider)¹ | .0419 / .0342 | .1179 / .0992 | .823 / .801 | .731 / .731 | .0443 / .0279 | .203 / .162 |
| `bd920eb4` + players read ROOT and the creatures attacking them² | **.0382 / .0323** | **.1136 / .0972** | **.825 / .812** | **.736 / .733** | .0431 / .0280 | **.196 / .158** |

¹ converted from the tree data, StopChoosing's edge labelled `Decider` rather than `owner`; trained with `root_first`; ² `convert_tree --player-root --attacked-by`, not in the XMage encoder.

- The gap of `9a2bcee5` was in *which attacker*, 4-6 points, not in *block or not*. Removing the candidate edges
  closed it.
- Block value follows what the PLAYER tokens read, since the value head reads them: in the tree, the defending
  player read ROOT and every attacker. Giving players those two inputs matched the tree's block value and made
  every head better than the tree.
- Did not help (on `9a2bcee5`, block target and both block metrics within ±.01): 3 global registers, local layers
  at 256 wide (3.3× the parameters, also at 12 epochs), a `Root` edge from every permanent to ROOT (also with ROOT
  first in the pass order), players reading ROOT alone, StopChoosing reading ROOT, removing only the block
  assignment's `CandidateChoice` edges. A `Root` edge on permanents also hurt `bd920eb4` (block target .1236 /
  .1104, attack .0454 / .0318).
- Interleaving local and global layers on `bd920eb4`: total .200 / .161 and block value .0401 / .0319 better, block
  target .1183 / .1041 worse. Mixed.

One seed per row, one deck pair. Data: the P2-1 games converted with `util/convert_tree.py`; runs
`v4-p21-old-ld05-s0`, `entity-p21-native2-ld05-s0`, `entity-p21-native-6f7f-noroot-first-s0`,
`entity-p21-native-6f7f-player-first-s0` on the RunPod volume; block split by `blockacc.py` (this session's
scratch script, not in the repo).

### S3. mtg-kernel, in detail

**Each under its own recipe.**

Before the matched run, the entity net with PPO was compared with net-8 under net-8's native trainer (A2C, one Adam
step per 10 games, CPU).

| opponent | entity net (PPO) | net-8 (A2C) |
|---|---|---|
| A48, at ≈120K training games each | 73.8% | 59.8% |
| g115 | 65.0% (mean of blocks 150-245) | 47.6% (mean of blocks 75-100) |
| Basilisk 1 | 57.7% (block 135) | not run |

These numbers carry a confound found later: every seat was asked combat in the XMage format, which net-8 and the
released networks were not built for. Re-evaluated with each seat in its own format, the entity net's g115 scores
drop by 1.6-3.4 points (peak 63-64%); net-8's A2C rerun against A48 was unchanged at 59-61%. The two were never
re-scored against a common opponent, so treat this table as indicative and §5.3 as the result.

**What it took.**

- **A faithful encoder.** A first port that built the graph from net-8's own feature tensor, with one policy head,
  lost to net-8 (34.6% at block 20).
- **Large-batch clipped updates.** Under A2C with 160-game updates at lr 4e-4 the entity net scored 63.9%, 40.8%,
  42.1%, 43.9% and then 22.8% against net-8 over 100 blocks, with policy entropy swinging between 0.22 and 0.50.
- **No logit cap.** With a `10·tanh(x/10)` cap, tried as a fix, entropy never fell below 0.54 (net-8: 0.24) and
  the same series read 53.0%, 48.6%, 42.4%, 42.1%, 36.3%.
- **One PPO pass is enough.** From a shared block-200 checkpoint, two passes averaged 66.3% against g115 over the
  next four evaluations and one pass 65.8%.

**Caveats.** One seed per arm. The entity run stopped at block 181 on the 5,040-option state of S6, so its
plateau is unknown. The kernel encoder is a port of the earlier tree encoder flattened to the entity layout, with
additions (known library cards, revealed hand cards, trigger-order options) that the canonical encoder does not
have.

### S4. Baselines, in detail

**Baselines**, both on the same graphs, heads and losses as the GNN:

- **MLP.** A reconstruction of a published 166K-parameter MLP policy/value network: each object's token is an MLP
  of the mean of its leaf embeddings plus the sum of its ancestors' tokens (zone, owner, source); tokens are pooled
  per node type into a state vector. No attention, no learned message passing. Tested at d64 (0.2M) and at d256
  with two blocks (2.3M).
- **Entity transformer.** The same per-object tokens (pooled features plus ancestor context, the usual way to
  build entity tokens), then 15 self-attention layers at d256 over [CLS, entities]. 9.04M parameters, matched to
  the d256 GNN's 9.12M. All the capacity is in global attention; nothing is computed along edges.

**Down-down GNN against the entity transformer, same data.**

d256 unless noted, ≈1.5M Faeries states, 4 epochs, legal-only loss, held-out mirror test set (first / second
player). The entity transformer was trained once, with player names in its input.

| model | names | parameters | value | priority KL | priority top-1 |
|---|---|---|---|---|---|
| entity transformer | kept | 9.04M | .038 / .037 | .050 / .051 | .799 / .794 |
| down-down GNN | kept | 9.12M | .076 / .070 | .052 / .055 | .800 / .794 |
| down-down GNN | masked | 9.12M | .036 / .034 | .045 / .046 | .816 / .814 |
| **down-down GNN, final recipe (P2-1)** | masked | 2.45M | **.031** | **.042** | .827 / .819 |

- **No clean pair exists.** With names kept the two are level on policy, and the down-down GNN's value collapses
  (it memorizes value by seat, S5) where the entity transformer's does not. The GNN leads only once names are
  masked, and the entity transformer was never retrained without names or with the final recipe.
- Against the final model the entity transformer is about 20% worse on value and on priority KL with four times
  the parameters, but the two differ in names, recipe and epochs as well as in architecture.
- Its 15 global layers cost about 7 times the GNN's global-attention compute.

An MLP trained on the same data reached .041 on value on this test set (.035 for the GNN it was paired with); on
a 0.4M-state subset the MLPs reached priority KL .053-.054 and top-1 .789-.790.

A weaker, earlier comparison: the entity transformer was also warm-started through three more generations of
data (4.4M states) next to ver15, which is an **up-up** GNN, not the down-down design. The entity transformer was worse on value on 12 of 14 held-out sets and on priority KL on 13,
typically by .002-.006: on the latest self-play games .046 against .040 value and .061 against .055 priority; on
hidden-hand states .065 against .060 and .098 against .085. It was not tested in play.

**Caveats.** The MLP never played against a network opponent. It is about 3× cheaper per state uncached (0.5 ms
against 1.5 ms), though with the cache the GNN served faster in practice (≈3 ms against 7 ms per forward).

---

### S5. Findings by topic

One line each: what was tried, what happened, what the canonical recipe does. Unless noted: Faeries
first-generation data (≈1.2M states), d128, held-out value on held-out games, runs listed as all-node seeds 0 / 1
then legal-only seeds 0 / 1.

**Optimization and regularization**

| finding | evidence | recipe |
|---|---|---|
| **Small embedding init** | std 0.02 against std 1, 4 epochs: .0340 / .0343 / .0341 / .0341 against .0351 / .0353 / .0370 / .0357. At std 1 the tables barely train (median row change 6%, against 150%), so features stay random codes. | N(0, 0.02²) |
| **Cosine learning rate** | 1e-4 → 1e-5 over 8 epochs: .0325 / .0326 / .0341 / .0335, and the last checkpoint is within .0001 of the best. Constant 1e-4: best and last differ by up to .0017. Starting at 1e-3 is unstable. | cosine to 1e-5 |
| **Leaf dropout** | Slows fitting at equal epochs (+.0005 to +.0013 at 4), and keeps improving after: .0343 / .0338 / .0344 / .0341 at 8 epochs. It stops seeds from leaning on different single counters: with it no secondary feature moves value by more than .014 when shuffled, without it up to .07. On 9.8M states, 0.05 beat 0.2 at all 21 matched checkpoints (value −.0009 to −.0017, priority KL −.0008 to −.0015). | 0.05; 0.1-0.2 on ≈1M states |
| **All three together** | 12 epochs: .0314 / .0315 / .0317 / .0316, the best of any recipe, with the smallest checkpoint-to-checkpoint movement. | adopted |
| Attention and residual dropout | 0.25 → 0.1 → 0 improved the summed validation loss 1.10 → 0.98 → 0.905 (d256). | 0 |
| Dropping whole cards and permanents in training | Value .001-.0015 worse; Burn in play 52% against 58%. | rejected |
| Averaging the last 4 checkpoints | −.0008 to −.0018 on every run. Does not remove seed dependence. | optional, unused |
| **Warm start from the previous model** | On new data at 3e-5 against 1e-4: 1e-4 is worse for most of the first epoch (up to +.0024 value) and forgets more of the old data (.038 against .036). The first model to beat its predecessor in play used a 3e-5 warm start. In the loop the best epoch of a warm start was the 2nd or 3rd in almost every generation, the three within .002. Train on all games so far: a model warm-started on its newest games only forgot the older ones and lost 6.5 points on one deck. A warm start must keep the architecture; only leaf dropout may change. | 3e-5 → 1e-5, 3 epochs, full buffer |
| **Choosing the checkpoint** | Two runs of one recipe that differed only in data order diverged after epoch 1 to .0422 and .0386, and to 42.6% and 48.8% in play. | lowest held-out value, validated every 10-20K steps |
| Training the value head alone | Reaches the joint model's best value in 2 epochs, then overfits (train .026, held-out .042). The policy losses regularize the value. | train all heads together |

**Inputs**

| finding | evidence | recipe |
|---|---|---|
| **Masking player names** | With seat names in the input and a legal-only loss, the network memorized value by seat: train .032, held-out .073. Without names: .035, and the best priority KL to that point (.045). An earlier model predicted +0.76 for every first-seat state of an unseen mirror (MSE 0.86-0.95, against 0.040-0.044 without names). | both players are named `player` |
| **Zones as a feature** | Level with zone nodes (§5.2). | no zone nodes |
| **Numbers as a scale** | value/20 times one vector, against 32 learned buckets: level on held-out value within noise (.0317-.0322 in the full recipe) and ordered by construction. Bucket rows learned no order at the old init (cosine between neighbors .04-.08). | scalar |
| **Hidden hand** | On hidden-hand states the d256 GNN's value error was half the MLP's (.055-.065 against .118-.122). | encode what the decider sees |
| Extra global register tokens (4) | Best single-seed mirror-test value (.031 / .029), within noise. | unused |

**Heads and losses**

| finding | evidence | recipe |
|---|---|---|
| **Legal-only policy loss** | Softmax over legal candidates, against every node of the head's type: non-Pass priority top-1 .452 → .864, priority KL .190 → .052, target KL .074 → .063. Masking only at test time does not help (.432 → .440). In play at d256, two independent pairs, 600 games per test: 76.5% against 71.2% against the heuristic search, 54.0% head-to-head. At d128 the two are level (75.0%, 75.3%). On last-chance land drops (56 models) legal-only policies pick the land in 60-87% of Burn states and 94-99% of Faeries states, all-node policies in 28-61% and 69-88%; seeds agree on this to within a few points. Needs names masked (S5). | legal-only |
| Auxiliary legality head | Priority and target within ±.01; no gain in play. | rejected |
| **Value from the player tokens** | Against a CLS read-out: .034 / .032 against .037 / .033 with up-up, .032 / .031 against .034 / .033 with down-down. When the decision flag is moved to the other player the value negates (correlation .98). | player tokens |
| Value read from ROOT | No change from CLS (.036 / .033). | n/a |
| Cross-entropy value loss | .0388 against .0384 for MSE. | MSE |
| Value-label discount (search data) | 0.95 against 0.92 in play: Burn 45.5% against 58.0%, Faeries 74.0% against 79.0%. Higher discounts overfit earlier. | 0.92 |
| Heuristic value labels, 20% of samples | Held-out value +.002 to +.004 on network games, better on heuristic-search games (up to −.006). In play against its control: 48.4% ± 0.9 over 3,200 games (level or slightly behind), with fewer skipped early land drops (9.7% against 11.0%). A trade of a little strength for stable land play; not isolated inside the loop. | used in the loop |

**Structure**

| finding | evidence | recipe |
|---|---|---|
| Two local passes, not one | Summed validation loss 0.905 against 1.006 (d256, dropout 0). | 2 |
| One layer per node type, not one shared layer | 1.134 against 1.320. | per type |
| Types updated in order, not all at once | 0.905 against 1.143; see also §5.1. | sequential |
| No edges at all | Degenerate: nodes of one type are indistinguishable and the priority loss stays at uniform. | n/a |
| **Width** | d128 against d256, legal-only, two seeds: .0370 / .0357 against .0373 / .0381. In play the four d128 runs span 74.0-76.5% and the d256 runs 64-80%. d128 has 1.75× the throughput (6.8K against 3.9K states/s on a T4). d512 and 4 global layers were no better than d256 and 2. | d128, 2 global layers |
| Reverse edges | Target → spell: no measurable change (S2). Player → owned cards: a run was trained but not read out; not adopted, because it makes every owned card's cache key depend on all the others. | none |

**Inference**

| finding | evidence |
|---|---|
| **The cache works on the canonical encoder** | CPU, full search pipeline, 8 games: 3.60 ms against 6.19 ms of forward time per state (1.72×), +23% search simulations per second. Only 6.8% of 6.7M entity tokens were computed; the rest were read from the cache. |
| Reuse by node type (tree encoder, recorded games) | 93% of entity tokens had been seen earlier in the same game: abilities 99%, cards 97%, permanents 91%, players 41%, stack objects 36%. |
| Large batches (T4, tree encoder, up-up) | 512 states: 64.8 ms against 135.7 ms (2.1×). Past that the global layers dominate. |
| The cache needs context-pointing edges emitted by the encoder | The tree encoder's hashes cover a node's contents, so the down-down models on the tree could not be cached at all: about 15% slower per evaluation than the cached up-up model at the batch sizes search produces (8-32 states), about 55% slower at batch 1 and 512. This was a reason for the entity encoder. |
| Small batches are overhead-bound | 11-18 ms at batch 1 on a T4 for every width. |

**Evaluation**

- **Held-out value is a weak guide to play, in both directions.** A .004 gap from data order alone came with 6.2
  points of win rate. The reverse also happened: the all-node policy loss gave the lower held-out value (by
  .001-.005) and lost in play (S5), and a self-play run on most-visited moves reached .038 against .045 for the
  run on sampled moves and lost to it 42.5% to 57.5% (400 games). Compare held-out loss only between models
  trained and tested on the same games.
- **Totals hide combat.** The only real regression of the entity encoder (S2) was invisible in the totals. Report
  stack, attack and block decisions separately.
- **Single probes are noisy.** The land-judgment probe moved 70 points between two trainings of one configuration.
- **Seed noise** on the summed validation loss is about 0.04 at d256.

---

### S6. Encoder and network notes

**A state, as the network sees it.**

The opponent attacks with a 2/2; the decision is which attacker our untapped creature blocks.

```
ROOT          {DECLARE_BLOCKERS, TurnNumber 6, CHOOSE_TARGET, <decision text>, StackSize 0}

PLAYER us     {IsDecisionPlayer, LifeTotal 14, HandSize 3, LibrarySize 41, ...}
PLAYER them   {IsActivePlayer, LifeTotal 20, HandSize 2, ...}

PERMANENT our Squire   {name, Creature, Power 1, Toughness 2, CanBlock, BATTLEFIELD, ...}
                --controller--> PLAYER us
                --DecisionSource--> ROOT               (it is the object making this choice)
PERMANENT their Bear   {name, Creature, Power 2, Toughness 2, Attacking, Tapped, ...}
                --controller--> PLAYER them
                --defender--> PLAYER us
CARD StopChoosing      {name}
                --owner--> PLAYER us

ABILITY ...   one per ability of every permanent and card
                --source--> its permanent or card
CARD ...      one per card in hand and graveyard {name, types, cost, HAND or GRAVEYARD, ...}
                --owner--> its PLAYER

candidates:   [their Bear, StopChoosing], scored by the target head
```

Braces hold leaves. Every arrow is an edge from the node that reads to the node that is read. If we block, the
next state has `their Bear --blocker--> our Squire`.

Notes for a port:

- **Abilities are first-class.** Every static, activated and triggered ability that functions in its card's
  current zone is a node, including the "cast this spell" and "play this land" abilities of cards in hand. They are
  the priority head's candidates, and the main carrier of what a card does (their leaves are rules text).
- **Text is a feature.** Effect text, cost text and decision text are hashed whole, with object ids stripped. Two
  cards with the same ability text share that leaf.
- **Special option nodes** have a name leaf: `PassAbility` (ABILITY, no edges) and `StopChoosing` (CARD, "finish
  choosing targets", `owner` → the deciding player). A choice among strings (a color, a mode) is one ABILITY node per option
  (`<option>Name` plus a `Choice` or `KeyChoice` leaf); a choice of amount is one ABILITY node per value
  (`Amount@i`, with an `AmountChoice` leaf); triggers waiting to be ordered are ABILITY nodes with their usual
  leaves and `source` edge.
- **Left out on purpose:** zones as nodes, player names or seats, library order, any edge from a container to its
  contents.

**Porting the encoder to another engine.**

The mtg-kernel port needed the following to work (§5.3; its first attempt, a graph built from another network's
feature tensor, lost to that network):

1. Port the entity and edge lists of §2.2 rule for rule. Where the engine has no rules text, use a stable
   substitute (card name + ability kind + index).
2. Keep leaves shared and hashed by name. Do not pre-bucket numbers.
3. Turn every engine-specific choice into candidate nodes of one of the two node-scoring heads.
4. Ask combat one creature at a time. Never present a combinatorial list (all subsets, all orders) as one
   decision: one state in the kernel run had 7! = 5,040 trigger orders as options and exhausted GPU memory.
5. Hide what the decider cannot see.

**Local layer.**

For a node *i* of type *t* in pass *p*, with out-edges to nodes *j* (its leaves and the entities it refers to):

```
tokens_i = [ h_i ] + [ h_j + edge_embedding(label_ij)  for each j ]
h_i <- h_i + MultiHeadAttention_{p,t}( query = LN(h_i), keys = values = LN(tokens_i) )
h_i <- h_i + FFN_{p,t}( LN(h_i) )
```

This is a standard pre-norm transformer layer in which only the node's own query is computed. Leaves are read and
never updated.

Within a pass the types run in the order **PLAYER, PERMANENT, CARD, STACK_OBJECT, ABILITY, ROOT**, and each type
sees the types before it already updated in this pass, the others as the previous pass left them. The order puts an
entity after the entities it usually reads. All nodes of one type update at once.

What two passes buy: after pass 1 an ability has read its card, and the card has read its player; in pass 2 the
ability reads a card that already knows whose it is and where it is.

**What the network needs from the trainer.**

- **Clipped or supervised updates in minibatches of 64 at lr ≤ 1e-4.** Every stable run used these. The one
  unstable setup was unclipped A2C with one Adam step per 160 games at lr 4e-4, which swung between 64% and 23%
  against the baseline the network later beat by 10 points (§5.3). Update size, learning rate and clipping were
  not separated.
- **No clamp on the logits.** A `10·tanh(x/10)` cap kept the policy from sharpening (entropy never below 0.54
  against the baseline's 0.24).
- **A memory budget per batch, in tokens.** The global layers pad to the largest state in the batch.
- **Validation split by decision kind.** Totals hide combat: report stack decisions, attack assignments and block
  assignments separately (`H5Graphs.decision_kinds`).

### S7. Limits and open questions

- **The canonical encoder and network have one in-loop data point** (model 0, S2). The run
  (`pauper-e2e-entity-2`) was still going when this was written, and no games have been played between
  old-encoder and new-encoder models.
- **Block assignment is still the hardest decision** (target KL .14, value .064 at model 0). The players' extra
  inputs that fixed block value on converted data (S2) are not in the XMage encoder, and nothing has been played
  with `bd920eb4`.
- **Trigger ordering** is one pick at a time in the canonical encoder. The kernel port lists every order as an
  option, which is a port defect, not the design.
- **Most architecture ablations are one deck's first-generation data with one or two seeds.** The exceptions are
  §5.3 (9 decks, another engine) and the parameter-matched comparison of §5.4 (4 generations).
- **Direction is not isolated under the final recipe.** The large policy gain was measured under the all-node
  loss; under the legal-only loss there is one same-recipe pair, one seed, and no evidence that down-down by itself
  wins more games.
- **The baselines have no clean pair with the final network.** No MLP was ever trained beside a down-down GNN (the
  matched-parameter comparison used up passes). The entity transformer kept player names and the early recipe, and
  never played a game.
- **Width and depth were tuned on ≈1M states.** On 9.8M states of 8 decks, d128 plateaued at value ≈.040 with no
  train / held-out gap, which points at capacity; nothing larger has been trained on the canonical encoder.
- **Cache benefit under on-policy play is unmeasured.** It was measured under tree search, where consecutive
  evaluations share most of the board.

### S8. Model names and sources

| name | what it is |
|---|---|
| v4 | the original network: tree encoder, d256, two up passes, value from CLS, all-node policy loss, 9.1M parameters; Faeries, first-generation data |
| ver15 | v4's recipe warm-started through four generations of Faeries data |
| P1 | the first model trained on 8 Pauper decks; v4's architecture |
| the final recipe, "the pick", P2-1 | tree encoder, d128, two down passes, player-token value, legal-only loss, no names, scalar values, init 0.02, leaf dropout 0.2, cosine 1e-4 → 1e-5, 12 epochs |
| entity layout | P2-1's network with containment cut (§5.2); what mtg-kernel ran |
| canonical | §2 and §3: the entity layout emitted by the encoder itself (`bd920eb4`) |
| net-8, A48, g115, Basilisk 1-2 | mtg-kernel's reference network and released checkpoints |
| run 1 | the first end-to-end self-play run, on the tree encoder with P2-1's network |

| section | where the numbers are |
|---|---|
| §5.1, §5.2, S1, S5 | MageZero `results/value-perspective.md`, `results/experiments.md` |
| S2, cache numbers in S5 | the "Graph encoder architecture review" session of Dec 12-16 2026; run directories `entity-p21-s0`, `entity-p21-2way-s0`, `pauper-e2e-entity-2` on the RunPod volume; `results/entity-graph-smoke.md`, `results/caching.md` |
| §5.3, S3 | mtg-kernel branch `claude/laughing-hamilton-fe0nus`: `docs/entities-matched-ppo-findings.md`, `docs/entities-findings.md` |
| §5.4, S4 | MageZero `results/gnn-vs-mlp-summary.md`, `results/mlp-vs-gnn.md`, `results/gen3-training.md` |
| warm start, leaf dropout 0.05, heuristic labels in S5 | MageZero `results/gen5-data.md` |
| the loop (§4) | MageZero branch `end2end`, `results/e2e.md` |
