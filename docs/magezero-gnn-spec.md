# MageZero GNN: architecture and encoder spec

A policy/value network for Magic: The Gathering, and the state encoding it reads. The state is encoded as a small
graph of game entities; the network is two rounds of typed local attention along that graph's edges followed by two
layers of global attention, about 2.1M parameters. It was developed on MCTS search data (AlphaZero-style, in XMage)
and then trained on-policy with PPO in a second engine (mtg-kernel) with no architectural change, so this document
keeps to what is independent of the RL algorithm: the encoder, the network, and the optimization settings both
setups needed.

**Canonical implementation.** Where this document and the code disagree, the code wins.

| part | repository, branch, commit | files |
|---|---|---|
| State encoder (Java) | `WillWroble/mage`, `graph-encoder-flat`, `9a2bcee5` | `Mage.Server.Plugins/Mage.Player.AI/src/main/java/mage/player/ai/encoder/StateEncoder.java`, `FeatureGraph.java` |
| Network, training, serving, end-to-end loop (Python) | `WillWroble/MageZero`, `graph-encoder-flat-e2e`, `9a3065f` | `src/magezero/model.py`, `dataset.py`, `train.py`, `vocab.py`, `cache.py`, `server.py`, `runner.py`, `configs/run-entity.yml` |

The mtg-kernel port (§5.3) is evidence that the design transfers, not a reference: it predates the canonical
encoder and departs from it in places.

**The results that carry the design** (details and caveats in §5):

| design decision | headline evidence |
|---|---|
| Entities read their context ("down-down"), not their contents | Same network and data, only the pass direction changed (all-node policy loss): priority KL .17 → .068, priority top-1 .66 → .78, value .037 / .033 → .034 / .033. Early land drops skipped a third as often. Under the final legal-only loss the one same-recipe pair gives value .0329 against .0357 and priority KL .056 against .065. |
| Containment edges cut; pointer and candidate edges kept | Cutting the whole containment tree costs .0007 value and .001 priority KL and trains 26% faster; cutting pointer edges too costs 3 points of target top-1. In the self-play loop the canonical encoder beats the full tree on every head: value .051 against .057, target KL .093 against .107. |
| Holds on-policy, in another engine | Under one PPO recipe in mtg-kernel, against that engine's own network (net-8) at block 175: 67.8% against 58.6% vs g115, 60.8% against 48.9% vs Basilisk 1, 43.2% against 30.1% vs Basilisk 2. |
| Beats an MLP at matched parameters | 2.5M against 2.3M parameters: value .0392 against .0426, priority KL .0556 against .0580, target KL .0438 against .0494. In play at full size: +6.6 to +11.4 points. |
| Ahead of a plain transformer over entity tokens, without a clean pair | Entity transformer (9.0M): value .038 / .037, priority KL .050, top-1 .799. Down-down GNN with names masked (9.1M): .036 / .034, .045, .816; final 2.45M model: .031, .042, .827. The transformer kept player names and the early recipe, so this is not an isolated comparison. |

**Contents.** [1 Design](#1-design) · [2 Encoder](#2-encoder) · [3 Network](#3-network) · [4 Training](#4-training)
· [5 Primary results](#5-primary-results) · [6 Supplementary findings](#6-supplementary-findings)
· [7 Limits and open questions](#7-limits-and-open-questions) · [Appendix: sources and model names](#appendix)

---

## 1. Design

### 1.1 In one page

```
game state + the decision being asked
        │  StateEncoder (engine side)
        ▼
entity graph      typed nodes: ROOT, PLAYER, CARD, PERMANENT, STACK_OBJECT, ABILITY
                  leaves: one per feature (hashed name, integer value), shared between entities
                  edges: from an entity to what it refers to (ability -> source, card -> owner, ...)
        │  embed: typed node = type vector; leaf = name vector + value/20 * one learned vector
        ▼
2 local passes    each entity attends over [itself, its leaves, the entities it refers to]
                  one transformer layer per node type per pass; types in a fixed order
        ▼
2 global layers   self-attention over [CLS, every entity]; leaves are not tokens here
        ▼
heads             priority  score per ABILITY node   softmax over the legal ones
                  target    score per entity         softmax over the legal ones
                  yes/no    2 logits from CLS
                  value     tanh(score(own PLAYER token) - score(opponent's))
```

Five decisions define the design. Each is justified in §5 or §6.

1. **A bag of entities, not a tree of zones.** There are no zone nodes and no containment hierarchy. A card's zone
   is a feature of the card. Each entity carries only the few edges that say what it refers to, so the graph is a
   set of small, mostly disconnected pieces, and the global layers relate the pieces. (§5.2)
2. **Edges run from an entity to its context, and the local passes follow them.** An ability reads the card it
   belongs to, a card its owner, a blocker the attacker it blocks, an option the object asking for the choice.
   Nothing reads its contents: a player does not aggregate its cards. This is the project's "down-down" design.
   (§5.1)
3. **Actions are nodes.** Every legal option of every decision is a node of the graph, and the policy is a softmax
   over the legal nodes' scores. There is no fixed action space, and the loss never sees illegal options. (§6.3)
4. **Value is read from the two player tokens** as tanh(own − opponent), so swapping perspective negates it
   exactly. Players are never named. (§6.3, §6.2)
5. **Features are hashed names with integer values**, shared between the entities that have them, embedded from a
   small-variance init. New cards and mechanics need no schema change. (§6.1, §6.2)

A side effect of 1 and 2: an entity's local output depends only on the small subgraph it points to, so it can be
cached by a hash of that subgraph and reused across the states of a search (§3.7).

### 1.2 "Down" and "up": terminology

The names come from the earlier tree-shaped encoder (ROOT contains PLAYERs, which contain ZONEs, which contain
cards, which contain abilities) and are used throughout the results.

| name | what a local pass does | example |
|---|---|---|
| **down** | each node attends over its **context**: what contains it or what it refers to | an ability reads its card; a card reads its zone and player |
| **up** | each node attends over its **contents** | a card reads its abilities; a player reads its zones |

The design is **down-down**: two down passes. In the canonical encoder the edges are already stored pointing from
an entity to its context, so the network has no direction option: `model.py` simply lets every node attend over the
nodes its edges point to, and the code and commit messages call that an "up" pass (it aggregates along the stored
edges). It is the same computation as a down pass on the old tree. When this document says down-down, it means the
network of §3 on the encoder of §2.

### 1.3 A state, as the network sees it

The opponent attacks with a 2/2; the decision is which attacker our untapped creature blocks.

```
ROOT          {DECLARE_BLOCKERS, TurnNumber 6, CHOOSE_TARGET, <decision text>, StackSize 0}
                --DecisionSource--> our Squire

PLAYER us     {IsDecisionPlayer, LifeTotal 14, HandSize 3, LibrarySize 41, ...}
PLAYER them   {IsActivePlayer, LifeTotal 20, HandSize 2, ...}

PERMANENT our Squire   {name, Creature, Power 1, Toughness 2, CanBlock, BATTLEFIELD, ...}
                --controller--> PLAYER us
PERMANENT their Bear   {name, Creature, Power 2, Toughness 2, Attacking, Tapped, ...}
                --controller--> PLAYER them
                --defender--> PLAYER us
                --CandidateChoice--> our Squire        (it is an option of this decision)
CARD StopChoosing      {name}
                --CandidateChoice--> our Squire

ABILITY ...   one per ability of every permanent and card
                --source--> its permanent or card
CARD ...      one per card in hand and graveyard {name, types, cost, HAND or GRAVEYARD, ...}
                --owner--> its PLAYER

candidates:   [their Bear, StopChoosing], scored by the target head
```

Braces hold leaves. Every arrow is an edge from the node that reads to the node that is read. If we block, the
next state has `our Squire --blocked--> their Bear`.

---

## 2. Encoder

Reference: `StateEncoder.processState(game, decisionPlayer, decisionType, decisionText, options, decisionSource,
triggeredAbilities, choice, range)` builds one `FeatureGraph` per decision. The same graph is the inference request
and the training example.

### 2.1 Graph format

- **Typed nodes.** `ROOT` (one per state), `PLAYER` (two), `CARD`, `PERMANENT`, `STACK_OBJECT`, `ABILITY`. A typed
  node carries no data of its own except its type; everything else is leaves and edges. Each gets a **name leaf**
  (edge label `name`): the card name, the ability's rules text, the stack object's text. Both players' name is the
  constant `player`.
- **Leaves.** One node per feature per state, with an integer value: `(Tapped, 0)`, `(LifeTotal, 14)`,
  `(Power, 2)`. A leaf is **shared**: every entity that has the feature points at the same leaf node. Non-numeric
  leaves have value 0.
- **Ids.** A leaf's id is `hash64(name) mod (2^31 − 1)` (a seeded 64-bit string hash); a typed node's id is the same
  hash of its type name; ROOT's is 0. Ids are stable across games, decks and versions, so the encoder has no feature
  table to maintain. The network maps the ids it has seen often enough to embedding rows (§3.2).
- **Edges.** Directed and labelled: `reader --label--> read`. The label is hashed like a leaf name. One edge per
  ordered pair of nodes: a second label for the same pair overwrites the first (a permanent whose owner is also its
  controller has one edge, labelled `controller`; when they differ, both edges exist). Leaf edges are labelled
  `NONE` except `name`, `zone`, `static` (printed, as opposed to current, types and names) and `ExileZone`.
- **Serialization** (`FeatureGraph.getGraphArrays`): nodes in a deterministic order, as `ids[n]`, `values[n]`,
  `edgeChild[e]`, `edgeParent[e]`, `edgeLabel[e]`, where the parent is the reader. Indices are local to the state.
- **Size.** About 230-250 nodes per Pauper state: 2 players, ≈10 permanents, ≈23 cards, ≈53 abilities, ≈150 leaves.
  The global layers see only the ≈90 typed nodes.

### 2.2 Entities and their features

| node | leaves | reads (edge label → target) |
|---|---|---|
| **ROOT** | step, `TurnNumber`, decision type, decision text, `StackSize`, day/night | `DecisionSource` → the object asking for the choice; `ChoicePile` / `KeyChoicePile` / `AmountPile` / `TriggerOrderOptionPile` → that decision's option nodes |
| **PLAYER** | `IsDecisionPlayer`, `IsActivePlayer`, `LifeTotal`, `HandSize`, `LibrarySize`, `GraveyardSize`, `BattlefieldSize`, `CanPlayLand`, mana pool by color, counters, per-turn counts (spells cast, life gained and lost, tokens created), `InPayManaMode`, `Activating`; the picks made so far in a multi-part decision | `TARGET@k` → targets picked so far in the decision in progress; `attachment` → permanents attached to the player |
| **CARD** (hand, graveyard, exile, the card behind a stack object, revealed options) | name, card types, subtypes, colors, mana cost symbols, `ManaValue`, counters, zone (`HAND`, `GRAVEYARD`, `EXILED`, `STACK`, `COMMAND`), exile pile name | `owner` → player; `CandidateChoice` → the decision source, when the card is an option |
| **PERMANENT** | everything a card has (zone `BATTLEFIELD`), current types and subtypes, `Tapped`, `SummoningSick`, `CanAttack`, `CanBlock`, `Attacking`, `PassedInCombat`, `Damage`, `Power`, `Toughness`, status flags (flipped, monstrous, ...) | `controller` / `owner` → player; `blocked` → the attacker it blocks; `defender` → the player or permanent it attacks; `attachment`, `imprinted`, `paired`, `ExileSource` → the linked objects; `CandidateChoice` → the decision source |
| **STACK_OBJECT** | rules text, `Depth` in the stack, `Kicks`, `XValue`, cost tags, chosen modes' text | `controller` → player; `CardSource` → its card; `TARGET@i` → each target of its i-th target slot |
| **ABILITY** | name (rules text), cost symbols and other costs, effect text of each available mode, `ManaAbility`, `CanActivate`, trigger event, `ReachedTriggerLimit`, `UsedAlready`, met watcher conditions | `source` → the card, permanent or player it belongs to |

Notes for a port:

- **Abilities are first-class.** Every static, activated and triggered ability that functions in its card's
  current zone is a node, including the "cast this spell" and "play this land" abilities of cards in hand. They are
  the priority head's candidates, and the main carrier of what a card does (their leaves are rules text).
- **Text is a feature.** Effect text, cost text and decision text are hashed whole, with object ids stripped. Two
  cards with the same ability text share that leaf.
- **Special option nodes** have a name leaf and nothing else: `PassAbility` (ABILITY) and `StopChoosing` (CARD,
  "finish choosing targets"). A choice among strings (a color, a mode) is one ABILITY node per option
  (`<option>Name` plus a `Choice` or `KeyChoice` leaf); a choice of amount is one ABILITY node per value
  (`Amount@i`, with an `AmountChoice` leaf); triggers waiting to be ordered are ABILITY nodes with their usual
  leaves and `source` edge.
- **Left out on purpose:** zones as nodes, player names or seats, library order, any edge from a container to its
  contents.

### 2.3 Decisions

Each state is one decision with a type, a list of candidate nodes, and (for training) a target distribution over
them.

| decision | candidates | head |
|---|---|---|
| `PRIORITY` | the ABILITY nodes of the playable abilities, plus `PassAbility` | priority |
| `CHOOSE_NUM` | the `Amount@i` nodes | priority |
| `MAKE_CHOICE` | the choice nodes | priority |
| `CHOOSE_TARGET` | the legal target entities (any type), plus `StopChoosing` when stopping is legal; for trigger ordering, the pending triggers' ABILITY nodes | target |
| `CHOOSE_USE` (yes / no) | none | yes/no (CLS) |

- **One pick per state.** A decision with several parts (several targets, an order of triggers) is a sequence of
  states. The picks so far are on the deciding player (`TARGET@k` edges, numeric leaves), so each state is complete
  on its own. Forced picks (one legal option) are taken by the engine and produce no state.
- **Combat is a sequence of target decisions.** For each creature that may attack: "which defender does it
  attack?" For each creature that may block: "which attacker does it block?", with the attackers and
  `StopChoosing` as candidates. The engine never asks for a subset of attackers or blockers at once.
- **Every candidate points at the object making the choice.** In a `CHOOSE_TARGET` decision each candidate gets a
  `CandidateChoice` edge to the decision source (the spell's card, the blocking creature, ...), and ROOT gets a
  `DecisionSource` edge to it. A candidate is therefore encoded in the context of who is choosing it before the
  global layers run. Without a source object, candidates point at ROOT. (§5.2 shows why this matters.)

### 2.4 Hidden information

With `perfectInfo` off, the opponent's hand cards are not encoded; `HandSize` still is. The network trained for
hidden-information search (PIMC) and for on-policy play sees exactly what the deciding player may see. MageZero
can apply the same rule to perfect-information data at load time (`H5Graphs.hide_opponent_hand`).

### 2.5 Porting the encoder to another engine

The mtg-kernel port needed the following to work (§5.3; its first attempt, a graph built from another network's
feature tensor, lost to that network):

1. Port the entity and edge lists of §2.2 rule for rule. Where the engine has no rules text, use a stable
   substitute (card name + ability kind + index).
2. Keep leaves shared and hashed by name. Do not pre-bucket numbers.
3. Turn every engine-specific choice into candidate nodes of one of the two node-scoring heads.
4. Ask combat one creature at a time. Never present a combinatorial list (all subsets, all orders) as one
   decision: one state in the kernel run had 7! = 5,040 trigger orders as options and exhausted GPU memory.
5. Hide what the decider cannot see.

---

## 3. Network

Reference: `NetGraph` in `model.py`. The only options are widths, depths and leaf dropout.

### 3.1 Hyperparameters

| | value |
|---|---|
| width `d_model` | 128 |
| attention heads | 4 |
| feed-forward width | 256, GELU |
| dropout (attention, residual) | 0 |
| local passes | 2, separate weights |
| local layers per pass | 6, one per node type |
| global layers | 2, pre-norm, final LayerNorm |
| head MLPs | 128 → 256 → out, ReLU |
| parameters | 1.99M + 128 per vocabulary row; 2.14M with the 8-deck Pauper vocabulary (1,120 leaf rows) |

### 3.2 Embeddings

- Typed node: `type_embedding[type]`.
- Leaf: `embedding[row(id)] + (value / 20) · value_vector`, one learned `value_vector` for all numeric features.
- Edge label: `edge_embedding[row(label)]`, added to the token of the node being read.
- **Init:** every table and `value_vector` at N(0, 0.02²).
- **Vocabulary:** an id gets a row once it occurs in more than 10 training states. Leaves without a row are dropped
  with their edges; unknown edge labels share a zero row. The vocabulary is append-only across training rounds, and
  a new row's initial value is drawn from a random stream keyed by the id, so it does not depend on when the id was
  first seen.

### 3.3 Local passes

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
ability reads a card that already knows whose it is, where it is, and (for a candidate) who is choosing it.

### 3.4 Global layers

The sequence for a state is `[CLS] + all typed nodes` after the local passes, with no positional encoding (the
tokens are a set), through a 2-layer transformer encoder. Batches are padded to the largest state.

### 3.5 Heads

- **priority:** MLP on each node's global token → one score. Read at the state's candidates.
- **target:** a second MLP of the same form.
- **yes/no:** MLP on CLS → 2 logits.
- **value:** MLP on each PLAYER token → score *s*; value = tanh(*s*_own − *s*_opp), where "own" is the player with
  the `IsDecisionPlayer` leaf.

### 3.6 Losses

- Policy heads: KL from the target distribution to a softmax over **that state's legal candidates only**.
- Yes/no: KL to the target over the two answers.
- Value: MSE.
- Total: the unweighted sum. All heads train jointly (§6.3).
- **Leaf dropout:** in training, each leaf is removed (with its edges) with probability *p*, except
  `IsDecisionPlayer`. *p* = 0.05 with ≥ 1M states, 0.1-0.2 below that (§6.1).

With another RL algorithm the policy loss changes and nothing else does: PPO used the same legal-only softmax as
its policy distribution and the same value head as its critic.

### 3.7 Inference cache

A node's local outputs depend only on the subgraph reachable from it, and with this encoder that subgraph is small
(an ability: its leaves, its card, the card's player). The encoder computes a 64-bit hash of each node's subgraph
(`FeatureGraph.getStateHash`, 16 rounds of neighbor mixing); the server keeps the local outputs of nodes it has
seen in a GPU table keyed by that hash and runs the local layers only for new nodes (`cache.py`). The global layers
always run. Measured effect is in §6.5.

---

## 4. Training

### 4.1 Settings common to every setup

| | value |
|---|---|
| optimizer | Adam, no weight decay, mixed precision on GPU |
| minibatch | 64 states (search data) or 64 decisions (PPO) |
| learning rate | 1e-4 from random init; 3e-5 when warm-starting on new data |
| schedule | cosine to 1e-5 over the run |
| held-out split | whole games (every 5th game of each file), never single states |
| checkpoint choice | lowest held-out value loss, checked at least once per epoch |

### 4.2 Search data (AlphaZero-style)

- **Policy target:** the search's visit counts over the candidates, normalized.
- **Value target:** the game result blended back through the game with the search's own root values:
  `label_i = 0.92 · label_{i+1} + 0.08 · rootvalue_i`, starting from ±1 at the end.
- **From random init on a fixed set (≈1.2M states):** 12 epochs, lr 1e-4 → 1e-5, leaf dropout 0.2.
- **In the self-play loop** (`runner.py`, `configs/run-entity.yml`): model 0 from random init, 6 epochs at
  1e-4 → 1e-5; every later model warm-started from the one before, 3 epochs at 3e-5 → 1e-5, on all games so far;
  leaf dropout 0.05; opponent's hand hidden; 20% of value labels replaced by a material heuristic (`--p-heuristic`).
  Search: 300 simulations, hidden-information (PIMC), the priority head as priors at temperature 1.5, moves sampled
  from visits^(1/0.5).

### 4.3 On-policy (PPO, mtg-kernel)

One update per block of 1,620 self-play games; clip 0.2; 1-2 passes over the block; GAE γ = 1, λ = 0.9; value
coefficient 0.5; entropy bonus 0; leaf dropout 0.1; lr 1e-4 constant. The ratio is taken per decision: a decision
made of several states (targets one by one) shares one advantage.

### 4.4 What the network needs from the trainer

- **Clipped or supervised updates in minibatches of 64 at lr ≤ 1e-4.** Every stable run used these. The one
  unstable setup was unclipped A2C with one Adam step per 160 games at lr 4e-4, which swung between 64% and 23%
  against the baseline the network later beat by 10 points (§5.3). Update size, learning rate and clipping were
  not separated.
- **No clamp on the logits.** A `10·tanh(x/10)` cap kept the policy from sharpening (entropy never below 0.54
  against the baseline's 0.24).
- **A memory budget per batch, in tokens.** The global layers pad to the largest state in the batch.
- **Validation split by decision kind.** Totals hide combat: report stack decisions, attack assignments and block
  assignments separately (`H5Graphs.decision_kinds`).

---

## 5. Primary results

**How to read the tables.**

- **value**: MSE between the value head and the value label on held-out games. Lower is better.
- **priority / target KL**: KL from the search's visit distribution to the network's softmax over the legal
  candidates, on held-out games. Lower is better.
- **top-1**: share of held-out decisions where the network's best legal candidate is one of the search's
  most-visited. Higher is better.
- **in play**: win rate over the stated number of games; 200 games is ±3.5 points (one standard error).
- **Noise floor.** Two trainings of one configuration differ by about .001 in held-out value; a difference of about
  .004 has gone with about 6 points of win rate. Treat value gaps under .001 as level.
- Model names (v4, ver15, P2-1, ...) are defined in the [appendix](#appendix).

The architecture experiments of §5.1, §5.2a and §5.4 ran on the earlier tree-shaped encoder, where pass direction
and edge layout were options of the network. The canonical encoder emits the winning layout directly; §5.2b-c
connect the two.

### 5.1 Down-down vs up-up

**Question.** Should an entity's local attention read its context (down) or its contents (up)?

**Setup.** Tree encoder, d256 (9.1M parameters), ≈1.5M Faeries search states, 4 epochs, one seed, everything equal
except the direction of the two local passes. Held-out: the Faeries mirror test set, 63.5K states, reported per
seat (first player / second player). The policy loss here is the original one, a softmax over every node of the
head's type.

| local passes | value read from | value | priority KL | priority top-1 |
|---|---|---|---|---|
| up, up (two runs) | CLS | .036-.037 / .032-.033 | .168-.173 / .171-.175 | .654-.676 / .647-.664 |
| up, up | player tokens | .034 / .032 | .170 / .172 | .659 / .652 |
| up, down | CLS | .034 / .032 | .069 / .066 | not logged |
| **down, down** | CLS | .034 / .033 | **.068 / .068** | **.782 / .774** |
| **down, down** | player tokens | **.032 / .031** | **.063 / .061** | not logged |

- **The gain is in the policy.** One down pass cuts priority KL by 60% and adds 11 points of top-1. Value moves
  by .003 at most, and reading it from the player tokens (§6.3) is worth as much again.
- **The gap is there from the first epoch** (priority KL .08 against .20).
- **Why.** Under up passes an ability's token is built from its own text. Whether its card is in hand or on the
  battlefield, tapped, or the opponent's reaches it only through the global layers. A down pass gives the ability
  its card, and the card its zone and player, before the global layers run. With this loss the up-up model spent
  capacity on legality and still put 26% of its probability on illegal nodes.

**How much of that is direction once the loss is legal-only?** Less, and it is not cleanly measured. The
legal-only loss (§6.3) removes the legality problem by itself: an up-up GNN trained with it already reached priority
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

### 5.2 Cutting containment, and the edges that matter

**Question.** Which edges does the network need? Fewer edges mean smaller dependency sets, which is what makes the
cache (§3.7) effective and training faster.

#### a. Cutting the tree (tree encoder, down-down)

Final recipe, d128, seed 0. Each row removes more edges between entities; leaves always stay.

| layout | edges left between entities | value | priority KL | priority top-1 | target top-1 | s / epoch |
|---|---|---|---|---|---|---|
| full tree | all containment + pointers | .0322 | .0552 | .826 | .831 | ≈630 |
| zones flattened, players cut from their objects | object → ability, pointers | .0327 | .0560 | .823 | .831 | ≈630 |
| **entities** | object → ability, pointers; owner as a feature | .0329 | .0564 | .823 | **.833** | **464** |
| leaves only | none | .0335 | .0575 | .820 | **.802** | 690 |

- **Containment is nearly free to remove:** .0007 of value and .001 of priority KL, inside seed noise. The global
  layers recover it. Training is 26% faster.
- **Pointer edges are not:** removing targets, blockers and attachments too costs 3 points of target top-1.
- Flattening zones alone, over two seeds and both policy losses: .0323-.0333 against .0318-.0335. Level.

"Pointers" are the edges that exist in the game itself rather than in a containment hierarchy: a spell's targets,
which creature blocks which, what is attached to what.

#### b. The entity encoder against the full tree, same data

The old training data was converted to the entity graph and the final recipe rerun (seed 0, 12 epochs, same
held-out states). This first conversion matched the entity encoder as it stood before the combat edges of §5.2c:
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

#### c. The edges that fix it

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

The canonical encoder (`9a2bcee5`) keeps what helped and restores what was removed: `blocked` from blocker to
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
§5.2b is reversed (value −15%, target −9%). The gap between training and held-out loss is also smaller (value .015
against .018; target −.001 against .009).

**Caveats.** The two runs played different games (same distribution, different XMage builds), so this is not a
same-state comparison. It is one model, the first of the loop, on 120K states; the per-kind sets move by about
±.004 between epochs. The new encoder also records decisions the old one could not (choices, amounts, trigger
orders), 6.5% more states. Which of the three combat edges matters most was not isolated; keeping `DecisionSource`
on ROOT is the leading explanation.

**Summary of §5.2.** Keep: ability → source, object → owner or controller, the game's own pointers (targets,
blocks, attachments), candidate → decision source, ROOT → decision source. Drop: zones, containment, reverse
pointers.

### 5.3 On-policy, in another engine: against net-8 in mtg-kernel

**Question.** Does the design hold outside XMage and outside search?

**Setup.** mtg-kernel is a Rust engine with its own reference network, net-8, and its own trainer. The entity net
there is MageZero's `NetGraph` imported unchanged (d128, two down passes, entity layout, legal-only policy,
player-token value, leaf dropout 0.1), fed by a Rust port of the XMage encoder with the opponent's hand hidden.
Both networks trained from random init by self-play (30% self, 50% the previous block's network, 20% a fixed
released network), 1,620 games per block over 9 Pauper decks. Evaluation: 1,944 games per point against released
mtg-kernel networks (g115, Basilisk 1, Basilisk 2; in ascending strength), ±2.2 points at 95%. Each arm ran on
one RTX 4090 with 16 CPU cores; the engine plays the games on CPU, the GPU scores and trains.

#### a. Same PPO recipe for both

PPO for both arms: lr 1e-4, minibatches of 64 decisions, clip 0.2, 2 passes, one update per block. The only
differences are the network, its encoder, and the combat format each encoder was built for.

Win rate, entity net / net-8:

| training blocks | vs g115 | vs Basilisk 1 | vs Basilisk 2 |
|---|---|---|---|
| 25 | **56.3%** / 48.1% | **45.3%** / 36.6% | **28.0%** / 21.1% |
| 50 | **62.6%** / 51.5% | **53.9%** / 41.0% | **35.4%** / 25.7% |
| 100 | **65.4%** / 55.4% | **57.7%** / 45.7% | **40.1%** / 28.1% |
| 175 | **67.8%** / 58.6% | **60.8%** / 48.9% | **43.2%** / 30.1% |
| 275 | (stopped at 181) / 60.9% | (stopped) / 53.0% | (stopped) / 33.2% |

- At the blocks shown the entity net leads by 8-11 points against g115 and by 7-13 against the Basilisks. The
  lead opens over the first 20 blocks (1.3 points at block 5, 5.8 at block 15).
- The entity net at block 175 is ahead of net-8 at block 275 against all three opponents.
- A block took about 9 minutes for the entity net and 6 for net-8, so at equal wall-clock the entity net at block
  175 faces net-8 at about block 260, and still leads.
- Clip fraction: entity net 3.5% in block 1, 15-16% around blocks 12-30, 9-10% by block 150; net-8 5.5-7.5%.
  Policy entropy fell in both (net-8's faster early and lower late). Neither collapsed.

#### b. Each under its own recipe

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
re-scored against a common opponent, so treat this table as indicative and §5.3a as the result.

#### c. What it took

- **A faithful encoder.** A first port that built the graph from net-8's own feature tensor, with one policy head,
  lost to net-8 (34.6% at block 20).
- **Large-batch clipped updates.** Under A2C with 160-game updates at lr 4e-4 the entity net scored 63.9%, 40.8%,
  42.1%, 43.9% and then 22.8% against net-8 over 100 blocks, with policy entropy swinging between 0.22 and 0.50.
- **No logit cap.** With a `10·tanh(x/10)` cap, tried as a fix, entropy never fell below 0.54 (net-8: 0.24) and
  the same series read 53.0%, 48.6%, 42.4%, 42.1%, 36.3%.
- **One PPO pass is enough.** From a shared block-200 checkpoint, two passes averaged 66.3% against g115 over the
  next four evaluations and one pass 65.8%.

**Caveats.** One seed per arm. The entity run stopped at block 181 on the 5,040-option state of §2.5, so its
plateau is unknown. The kernel encoder is a port of the earlier tree encoder flattened to the entity layout, with
additions (known library cards, revealed hand cards, trigger-order options) that the canonical encoder does not
have.

### 5.4 Against an MLP and against a plain entity transformer

**Question.** Is the gain from the graph passes, or would any network of this size on these features do as well?

**Baselines**, both on the same graphs, heads and losses as the GNN:

- **MLP.** A reconstruction of a published 166K-parameter MLP policy/value network: each object's token is an MLP
  of the mean of its leaf embeddings plus the sum of its ancestors' tokens (zone, owner, source); tokens are pooled
  per node type into a state vector. No attention, no learned message passing. Tested at d64 (0.2M) and at d256
  with two blocks (2.3M).
- **Entity transformer.** The same per-object tokens (pooled features plus ancestor context, the usual way to
  build entity tokens), then 15 self-attention layers at d256 over [CLS, entities]. 9.04M parameters, matched to
  the d256 GNN's 9.12M. All the capacity is in global attention; nothing is computed along edges.

#### a. Down-down GNN against the entity transformer, matched size and data

d256 unless noted, ≈1.5M Faeries states, 4 epochs, legal-only loss, held-out mirror test set (first / second
player). The entity transformer was trained once, with player names in its input.

| model | names | parameters | value | priority KL | priority top-1 |
|---|---|---|---|---|---|
| entity transformer | kept | 9.04M | .038 / .037 | .050 / .051 | .799 / .794 |
| down-down GNN | kept | 9.12M | .076 / .070 | .052 / .055 | .800 / .794 |
| down-down GNN | masked | 9.12M | .036 / .034 | .045 / .046 | .816 / .814 |
| **down-down GNN, final recipe (P2-1)** | masked | 2.45M | **.031** | **.042** | .827 / .819 |

- **No clean pair exists.** With names kept the two are level on policy, and the down-down GNN's value collapses
  (it memorizes value by seat, §6.2) where the entity transformer's does not. The GNN leads only once names are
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

#### b. GNN against the MLP at matched parameters

4.37M states from four generations, 6 epochs from random init (the d256 GNN: 3 epochs from a warm start), best
checkpoint of each; mean over the five held-out sets of model-against-model games. These GNNs predate down-down
(up passes, value from CLS), so the table understates the current network.

| model | parameters | value | priority KL | target KL | value on hidden-hand states |
|---|---|---|---|---|---|
| MLP d64 | 0.21M | .0444 | .0604 | .0512 | .114 |
| MLP d256 | 2.26M | .0426 | .0580 | .0494 | .113 |
| **GNN d128** | 2.46M | **.0392** | **.0556** | **.0438** | .105 |
| GNN d256 | 9.1M | .0384 | .0528 | .0420 | **.060** |

- At equal size the GNN keeps 80% of the full-size value gap, half of the priority gap and three quarters of the
  target gap. Widening the MLP 10× closes a third of the value gap.
- The MLP is capacity-bound: its training loss barely moves over 6 epochs. The GNN is data-bound.
- On the first generation alone (0.4M states) the two are level on value and priority, and the GNN is 3 points
  ahead on target top-1. The gap opens with data.

#### c. In play

Faeries against the heuristic search, value-only search, 200 games per deck, GNN and MLP trained on the same data
in each row. These are also up-up GNNs.

| generation of data | decks | GNN | MLP | gap |
|---|---|---|---|---|
| 1 | 13 | 54.4% | 47.8% | +6.6 (GNN ahead on 11 of 13) |
| 2 | 3 | 50.3% | 42.2% | +8.1 |
| 2, earlier policy loss | 3 | 49.7% | 38.3% | +11.4 |
| 4 | 6 | 48.8% | 41.2% | +7.6 (GNN ahead on 5 of 6) |
| 4, an unlucky GNN training run | 6 | 42.6% | 42.0% | +0.6 |

The last row is the same GNN recipe with a different data order (§6.6). The two networks' value distributions are
indistinguishable in aggregate (same calibration, AUC .895 against .893); the difference shows in what the search
does with them: the MLP's search spends mana on its own turn and reaches the opponent's turn with a third fewer
instant-speed options.

**Caveats.** The MLP never played against a network opponent. It is about 3× cheaper per state uncached (0.5 ms
against 1.5 ms), though with the cache the GNN served faster in practice (≈3 ms against 7 ms per forward).

---

## 6. Supplementary findings

One line each: what was tried, what happened, what the canonical recipe does. Unless noted: Faeries
first-generation data (≈1.2M states), d128, held-out value on held-out games, runs listed as all-node seeds 0 / 1
then legal-only seeds 0 / 1.

### 6.1 Optimization and regularization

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

### 6.2 Inputs

| finding | evidence | recipe |
|---|---|---|
| **Masking player names** | With seat names in the input and a legal-only loss, the network memorized value by seat: train .032, held-out .073. Without names: .035, and the best priority KL to that point (.045). An earlier model predicted +0.76 for every first-seat state of an unseen mirror (MSE 0.86-0.95, against 0.040-0.044 without names). | both players are named `player` |
| **Zones as a feature** | Level with zone nodes (§5.2a). | no zone nodes |
| **Numbers as a scale** | value/20 times one vector, against 32 learned buckets: level on held-out value within noise (.0317-.0322 in the full recipe) and ordered by construction. Bucket rows learned no order at the old init (cosine between neighbors .04-.08). | scalar |
| **Hidden hand** | On hidden-hand states the d256 GNN's value error was half the MLP's (.055-.065 against .118-.122). | encode what the decider sees |
| Extra global register tokens (4) | Best single-seed mirror-test value (.031 / .029), within noise. | unused |

### 6.3 Heads and losses

| finding | evidence | recipe |
|---|---|---|
| **Legal-only policy loss** | Softmax over legal candidates, against every node of the head's type: non-Pass priority top-1 .452 → .864, priority KL .190 → .052, target KL .074 → .063. Masking only at test time does not help (.432 → .440). In play at d256, two independent pairs, 600 games per test: 76.5% against 71.2% against the heuristic search, 54.0% head-to-head. At d128 the two are level (75.0%, 75.3%). On last-chance land drops (56 models) legal-only policies pick the land in 60-87% of Burn states and 94-99% of Faeries states, all-node policies in 28-61% and 69-88%; seeds agree on this to within a few points. Needs names masked (§6.2). | legal-only |
| Auxiliary legality head | Priority and target within ±.01; no gain in play. | rejected |
| **Value from the player tokens** | Against a CLS read-out: .034 / .032 against .037 / .033 with up-up, .032 / .031 against .034 / .033 with down-down. When the decision flag is moved to the other player the value negates (correlation .98). | player tokens |
| Value read from ROOT | No change from CLS (.036 / .033). | n/a |
| Cross-entropy value loss | .0388 against .0384 for MSE. | MSE |
| Value-label discount (search data) | 0.95 against 0.92 in play: Burn 45.5% against 58.0%, Faeries 74.0% against 79.0%. Higher discounts overfit earlier. | 0.92 |
| Heuristic value labels, 20% of samples | Held-out value +.002 to +.004 on network games, better on heuristic-search games (up to −.006). In play against its control: 48.4% ± 0.9 over 3,200 games (level or slightly behind), with fewer skipped early land drops (9.7% against 11.0%). A trade of a little strength for stable land play; not isolated inside the loop. | used in the loop |

### 6.4 Structure

| finding | evidence | recipe |
|---|---|---|
| Two local passes, not one | Summed validation loss 0.905 against 1.006 (d256, dropout 0). | 2 |
| One layer per node type, not one shared layer | 1.134 against 1.320. | per type |
| Types updated in order, not all at once | 0.905 against 1.143; see also §5.1. | sequential |
| No edges at all | Degenerate: nodes of one type are indistinguishable and the priority loss stays at uniform. | n/a |
| **Width** | d128 against d256, legal-only, two seeds: .0370 / .0357 against .0373 / .0381. In play the four d128 runs span 74.0-76.5% and the d256 runs 64-80%. d128 has 1.75× the throughput (6.8K against 3.9K states/s on a T4). d512 and 4 global layers were no better than d256 and 2. | d128, 2 global layers |
| Reverse edges | Target → spell: no measurable change (§5.2c). Player → owned cards: a run was trained but not read out; not adopted, because it makes every owned card's cache key depend on all the others. | none |

### 6.5 Inference

| finding | evidence |
|---|---|
| **The cache works on the canonical encoder** | CPU, full search pipeline, 8 games: 3.60 ms against 6.19 ms of forward time per state (1.72×), +23% search simulations per second. Only 6.8% of 6.7M entity tokens were computed; the rest were read from the cache. |
| Reuse by node type (tree encoder, recorded games) | 93% of entity tokens had been seen earlier in the same game: abilities 99%, cards 97%, permanents 91%, players 41%, stack objects 36%. |
| Large batches (T4, tree encoder, up-up) | 512 states: 64.8 ms against 135.7 ms (2.1×). Past that the global layers dominate. |
| The cache needs context-pointing edges emitted by the encoder | The tree encoder's hashes cover a node's contents, so the down-down models on the tree could not be cached at all: about 15% slower per evaluation than the cached up-up model at the batch sizes search produces (8-32 states), about 55% slower at batch 1 and 512. This was a reason for the entity encoder. |
| Small batches are overhead-bound | 11-18 ms at batch 1 on a T4 for every width. |

### 6.6 Evaluation

- **Held-out value is a weak guide to play, in both directions.** A .004 gap from data order alone came with 6.2
  points of win rate. The reverse also happened: the all-node policy loss gave the lower held-out value (by
  .001-.005) and lost in play (§6.3), and a self-play run on most-visited moves reached .038 against .045 for the
  run on sampled moves and lost to it 42.5% to 57.5% (400 games). Compare held-out loss only between models
  trained and tested on the same games.
- **Totals hide combat.** The only real regression of the entity encoder (§5.2b) was invisible in the totals. Report
  stack, attack and block decisions separately.
- **Single probes are noisy.** The land-judgment probe moved 70 points between two trainings of one configuration.
- **Seed noise** on the summed validation loss is about 0.04 at d256.

---

## 7. Limits and open questions

- **The canonical encoder and network have one in-loop data point** (model 0, §5.2c). The run
  (`pauper-e2e-entity-2`) was still going when this was written, and no games have been played between
  old-encoder and new-encoder models.
- **Block assignment is still the hardest decision** (target KL .14, value .064 at model 0).
- **Trigger ordering** is one pick at a time in the canonical encoder. The kernel port lists every order as an
  option, which is a port defect, not the design.
- **Most architecture ablations are one deck's first-generation data with one or two seeds.** The exceptions are
  §5.3 (9 decks, another engine) and the parameter-matched comparison of §5.4b (4 generations).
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

---

## Appendix

### Model names used above

| name | what it is |
|---|---|
| v4 | the original network: tree encoder, d256, two up passes, value from CLS, all-node policy loss, 9.1M parameters; Faeries, first-generation data |
| ver15 | v4's recipe warm-started through four generations of Faeries data |
| P1 | the first model trained on 8 Pauper decks; v4's architecture |
| the final recipe, "the pick", P2-1 | tree encoder, d128, two down passes, player-token value, legal-only loss, no names, scalar values, init 0.02, leaf dropout 0.2, cosine 1e-4 → 1e-5, 12 epochs |
| entity layout | P2-1's network with containment cut (§5.2a); what mtg-kernel ran |
| canonical | §2 and §3: the entity layout emitted by the encoder itself, with the combat edges of §5.2c |
| net-8, A48, g115, Basilisk 1-2 | mtg-kernel's reference network and released checkpoints |
| run 1 | the first end-to-end self-play run, on the tree encoder with P2-1's network |

### Sources

| section | where the numbers are |
|---|---|
| §5.1, §5.2a, §6.1-§6.4 | MageZero `results/value-perspective.md`, `results/experiments.md` |
| §5.2b-c, §6.5 (canonical encoder) | the "Graph encoder architecture review" session of Dec 12-14 2026; run directories `entity-p21-s0`, `entity-p21-2way-s0`, `pauper-e2e-entity-2` on the RunPod volume; `results/entity-graph-smoke.md` |
| §5.3 | mtg-kernel branch `claude/laughing-hamilton-fe0nus`: `docs/entities-findings.md`, `docs/entities-matched-ppo-findings.md` |
| §5.4, §6.6 | MageZero `results/gnn-vs-mlp-summary.md`, `results/mlp-vs-gnn.md`, `results/gen3-training.md` |
| §6.1 (warm start, leaf dropout 0.05), §6.3 (heuristic labels) | MageZero `results/gen5-data.md` |
| §4.2 (the loop), §7 | MageZero branch `end2end`, `results/e2e.md` |
| §6.5 (tree encoder) | MageZero `results/caching.md` |
