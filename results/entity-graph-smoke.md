# Entity-graph encoder: Python smoke test (Dec 13)

Checks that this branch (`graph-encoder-flat`) reads, trains on and serves XMage `graph-encoder-flat` at `6f7f2c6b`
(unchanged, built in a 4-core / 16 GB cloud container, CPU only). Cost: $0 (no pods).

**Data.** XMage's own `Mage.MageZero/config/config.yml` with Faeries (A) vs Burn (B), both offline search, 300 sims,
priors off, sampling off, 16 games, 4 threads: 6 min, no ERROR or FATAL lines, Faeries 11/16.
- Burn-vs-Faeries: 2,084 states (PRIORITY 1,613, CHOOSE_TARGET 412, MAKE_CHOICE 11, CHOOSE_USE 48).
- Faeries-vs-Burn: 1,068 states (PRIORITY 551, CHOOSE_TARGET 468, CHOOSE_USE 49). No CHOOSE_NUM in this matchup.
- About 230-250 nodes per state: 2 PLAYER, ~10 PERMANENT, ~23 CARD, ~53 ABILITY, ~148 LEAF, no zones.
- Every candidate has its head's type (no `check_candidates` warning): trigger ordering's ABILITY candidates are
  CHOOSE_TARGET candidates (3 and 6 states), MAKE_CHOICE's are ABILITY nodes.
- `heuristic_values` correlates .91 / .96 with the stored stateScore. `hide_opponent_hand` removes 5-7% of nodes.

**Training.** `train.py --epochs 3 --lr 1e-4 --min-lr 1e-5 --arch '{"leaf_dropout": 0.05}' --p-heuristic 0.2
--hide-opponent-hand`, holdout 5: 2.02M parameters, 254 leaf rows, 16 edge labels, 14 s per epoch on CPU.
Held-out value .746 -> .634 -> .618; priority legal top-1 .814 -> .840; target legal top-1 .683 -> .725.

**Serving.** That model on `server.py`, Faeries (A) with priority, target and binary priors against offline Burn,
8 games: all finished, no ERROR lines, no server tracebacks, Faeries 6/8. The node cache (XMage's subtree hashes)
computed 6.8% of 6.7M internal nodes; batches of 4-8 states took about 10 ms.

Conclusion: the Python side runs end to end on the entity graph; no numbers here say anything about strength.
