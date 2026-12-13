# End-to-end RL loop (`end2end` branch)

`mz train` / `src/magezero/runner.py`: one model for the 8 Pauper decks, trained on one pod. Model g is trained after
generation g's games. In each generation, every deck takes player A once against each of three opponents, each with
its own deck drawn independently: the offline search, model g-2 ("previous") and model g-1 ("current"). Player A is
model g-1. Gen 0 is all offline. Then model g trains on every generation so far (warm start from model g-1).

Settings (`configs/run.yml`, `curriculum.yml`, `game.yml`): PIMC-3h's net (P2 architecture) from random init
(`embed_std` 0.02); `--p-heuristic 0.2`, `--drop-player-names`, `--hide-opponent-hand`, legal-only policy; every 5th
game held out, the epoch with the lowest held-out value served. Model 0: 6 epochs, lr 1e-4 → 1e-5; later models:
3 epochs, lr 3e-5 → 1e-5. Games: XMage `8557c141`, 300 sims, PIMC and the opponent's hand hidden on every seat
(offline included), priority priors 1.5 on the network seats, target priors off, `prior_bonus` 0, no noise,
`max_pending` 8, td 0.92; moves sampled from visits^(1/T), T = 0.5 on network seats and 1 on offline ones.

Live metrics: `metrics.log` in the run directory (every minute: evals/s, games, each server's batches, GPU, load);
per-generation throughput, win rates and training memory in `run.json`.

## JVM layout sweep (Dec 6)

Micro generations (`configs/sweep-run.yml`): gen 0 (24 matchups x 8 games, all offline, 8 JVMs x 4 threads) trained
model 0 (2 epochs); then gen 1 (24 matchups x 8 games, model 0 on the network seats) once per layout, each on its own
RTX PRO 6000 pod from the shared gen 0 (`runpod/e2e.sh FROM=e2e-sweep CURRICULUM=configs/sweep-<layout>.yml`; runs
`/workspace/runs/e2e-sweep{,-8x4,-4x4,-4x8}`). Every pod: EPYC 9555 host, CPU quota 27.2 cores (`cpu.max`), 8 GB heap
per JVM.

| layout (JVMs x threads) | game threads | gen 1 wall | games/h | evals/s (mean) |
|---|---|---|---|---|
| 8 x 2 | 16 | 71.4 min | 161 | 1,739 |
| 8 x 4 | 32 | 55.6 min | 207 | 2,304 |
| 4 x 4 | 16 | 50.4 min | 228 | 2,454 |
| **4 x 8** | 32 | **43.0 min** | **267** | **3,061** |

- Fewer JVMs with more threads each is faster: every JVM adds its own startup (card database build), GC and a tail of
  long games. The last ~10 minutes of every layout ran with 1-2 JVMs left.
- The inference server is far from saturated: 1-4 requests and 10-50 states per batch, < 20 ms queued, GPU 20-35%.
  No change to the server's batching or waitress threads is needed at this scale.
- Gen 0 (all offline, 8 x 4): ≈ 10,000 evals/s and ≈ 16 games/min; network seats cut that to ≈ 4.5 games/min.
- One game of 192 failed at 4 x 8 (an XMage engine error in Spy vs Elves, not memory).
- Model 0 (192 games, 31K decision states): 50 s for 2 epochs, held-out value .146 → .107; peak RSS 2.3 GB for 1.27
  GB of shards.

Cost ≈ $12 (≈ 4.5 pod-hours at $2.69/h, including a first gen-0 pod that stopped on a JHDF5 native-library race
between JVMs starting together, fixed in `e791eb8`).

Conclusion: 4 JVMs x 8 threads (now the default in `configs/curriculum.yml`).

## Run 1: pauper-e2e (launched Dec 6)

`configs/run.yml`: 10 generations, 32 games per matchup (768 games per generation), 4 x 8, `buffer_max_gb` 45.
Expected: ≈ 2.9 h of games per generation at 267 games/h plus training (minutes early, up to ≈ 45 min at gen 9),
≈ 32-36 h in all, ≈ $90-100 on one RTX PRO 6000. Run directory `/workspace/runs/pauper-e2e`.

| gen | games | wall (games) | games/h | evals/s | A vs offline | A vs previous | A vs current | train | held-out value |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 766/768 | 62 min | 737 | 8,360 | 52.3% | 38.4% | 46.3% | 7 min, 2.2 GB shards, 4.9 GB RSS | .067 → .055 (epoch 5) |
| 1 | 767/768 | 138 min | 334 | 3,820 | 67.5% | 77.3% | 46.9% | 8 min, 4.5 GB shards, 9.8 GB RSS | .049 (epoch 1-2 of 3) |
| 2 | 768/768 | 202 min | 228 | 2,955 | 82.8% | 46.1% | 57.4% | 11 min, 6.9 GB shards, 15.8 GB RSS | .049 (epoch 3) |
| 3 | 768/768 | 188 min | 245 | 2,868 | 76.2% | 50.4% | 47.7% | 15 min, 9.3 GB shards, 21.7 GB RSS | .047 (epoch 3) |
| 4 | 768/768 | 187 min | 246 | 2,786 | 81.2% | 44.9% | 53.9% | | |
| *from gen 5 the offline search plays mirrors (`5c37281`): vs-offline is the 8 mirrors, the same every gen* |||||||||
| 5 | 768/768 | 113 min on the last pod (+ 2.4 h on a half-quota pod) | 289 | 3,105 | 79.7% | 51.2% | 46.1% | 31 min, 13.7 GB shards, 32.7 GB RSS | .047 (epoch 2-3) |
| 6 | 768/768 | 166 min | 278 | 2,935 | 78.5% | 47.3% | 50.8% | | |
| 7 | 768/768 | 164 min | 280 | 3,048 | 84.4% | 53.1% | 48.4% | 41 min, 17.9 GB shards, 42.0 GB RSS | |
| *from gen 8 the yardstick is model 2 in mirrors (`fixed_model`, `45b55e8`), replacing the offline search* |||||||||
| 8 | 768/768 | ≈ 5.6 h (≈ 3.3 h before the pod was deleted + 137 min resumed) | 140 (resumed part) | 1,744 | 56.6% (vs model 2) | 52.7% | 43.8% | 38 min (3 × 500 s plus validation) | .047 (epoch 2-3) |
| 9 | 767/768 | 293 min | 157 | 1,933 | 59.0% (vs model 2) | 50.6% | 49.2% | 46 min, 22.8 GB shards, 53.7 GB RSS | .046 (epoch 2) |
| 10 | 768/768 | 292 min | 158 | 1,967 | 61.3% (vs model 2) | 45.3% | 53.1% | 59 min, 25.1 GB shards, 59.4 GB RSS | .046 (epoch 2-3) |
| 11 | 768/768 | 264 min | 174 | 2,095 | 57.0% (vs model 2) | 55.1% | 57.8% | 60 min, 27.4 GB shards, 65.3 GB RSS | .045 (epoch 1, 3) |
| 12 | 768/768 | 316 min | 146 | 1,852 | 62.9% (vs model 2) | 47.3% | 52.7% | 109 min, 29.9 GB shards, 71.6 GB RSS | .045 (epoch 1-3) |

Gen 0 is offline vs offline on every seat: its win rates reflect the drawn deck pairs only. 2 games lost to XMage
engine errors.
Gen 1: model 0 is player A; "previous" is still the offline search (no model 2 gens back yet), so 2 of 3 opponents
are offline. The offline seats sample at T = 1, the network ones at T = 0.5, which accounts for part of the gap.

Gen 5 (first mirror gen), model 4 vs the offline search, wins out of 32: Affinity 29, Burn 27, CawGates 27, Elves 24,
Faeries 27, Rally 26, Spy 23, Wildfire 21. Gen 6 (model 5): Affinity 25, Burn 22, CawGates 29, Elves 25,
Faeries 25, Rally 25, Spy 25, Wildfire 25. Gen 7 (model 6): Affinity 28, Burn 26, CawGates 29, Elves 29,
Faeries 26, Rally 26, Spy 24, Wildfire 28. Gen 5's games started on a pod with half the usual CPU quota (13.6 cores);
it was relaunched after 2.4 h (7 of 24 matchups done) on a 27.2-core host. RunPod doesn't let us choose the host:
check `cpu.txt` after every launch.

Before gen 8 the pod was restarted in place on the new code (RunPod `podEditJob` with a new startup script): same
machine and CPU quota, no new host lottery; model 7 retrained from the start.

Gen 8 (model 7 vs model 2, mirrors), wins out of 32: Affinity 25, Burn 21, CawGates 14, Elves 19, Faeries 18,
Rally 20, Spy 16, Wildfire 12. Games run about half as fast as with the offline yardstick: both seats of the mirrors
now call the GPU, and three servers share it. At ≈ 8 AM EST Dec 7 the RunPod balance ran out and RunPod deleted the
run pod and the files pod; the network volume kept the state. After a top-up the run resumed on a new pod
(`aw3gr6vv5a70pg`, 27.2 cores, serving its own files on :8000): 14 of 24 matchups were done, the other 10 were
replayed (≈ 76 finished games lost).

Gen 9 (model 8 vs model 2, mirrors), wins out of 32: Affinity 19, Burn 20, CawGates 26, Elves 16, Faeries 19,
Rally 14, Spy 18, Wildfire 19.

Gen 10 (model 9 vs model 2, mirrors), wins out of 32: Affinity 17, Burn 17, CawGates 24, Elves 19, Faeries 20,
Rally 17, Spy 22, Wildfire 21.

Gen 11 (model 10 vs model 2, mirrors), wins out of 32: Affinity 21, Burn 17, CawGates 26, Elves 17, Faeries 17,
Rally 15, Spy 19, Wildfire 14.

Gen 12 (model 11 vs model 2, mirrors), wins out of 32: Affinity 25, Burn 21, CawGates 23, Elves 22, Faeries 17,
Rally 17, Spy 19, Wildfire 17.

### Land skips (Burn, gens 0-9)

`util/land_pass.py` over every Burn shard of the run, each seat's own shard (Pass the most-visited move with a land
play legal, in Burn's own main phase, at < 3 own lands; < 4 in brackets; states in brackets after). "Network" is any
seat a model played, "offline" the offline search's seat (none from gen 8).

| gen | network: < 3 lands | < 4 | offline: < 3 lands | < 4 |
|---|---|---|---|---|
| 0 | | | 13.5% (1383) | 14.7% |
| 1 | 11.3% (788) | 12.5% | 15.0% (394) | 15.3% |
| 2 | 9.8% (858) | 13.2% | 19.2% (203) | 19.0% |
| 3 | 9.2% (836) | 10.2% | 6.1% (132) | 5.1% |
| 4 | 6.9% (867) | 9.5% | 3.0% (133) | 2.7% |
| 5 | 11.4% (906) | 13.7% | 10.5% (190) | 12.1% |
| 6 | 11.8% (863) | 13.0% | 13.7% (226) | 13.8% |
| 7 | 7.1% (787) | 9.8% | 11.8% (204) | 12.6% |
| 8 | 9.0% (982) | 10.3% | | |
| 9 | 8.1% (955) | 10.1% | | |

- No creep: the network seats stay at 7-12% (< 3 lands) with no trend, at or below the offline search's own rate
  (13.5% at gen 0, 3-19% after on far fewer states). The P-line rose by generation (P2-1 ≈5%, P2-2 ≈9%, P2-3 ≈13%),
  as did PIMC-greedy 2-4% → PIMC-2 8.8% → PIMC-3 10.2%.
- Not the same measurement as those head-to-heads: these games sample moves (τ 0.5 on network seats, 1 on offline),
  against mixed opponents, and count every decision with the hand hidden. At ≈800 states per gen, one standard error
  is ≈1 point.

### Policy target entropy (gens 0-8)

Entropy of the search's visit distribution, the stored policy target, over every player A shard plus Burn's player
B shards. Decisions with 2+ candidates; mean entropy in nats, the same over log(candidates), and the top move's share
of visits. Gen 0 is the offline search; later rows are model-played seats only.

| gen | priority states | entropy | / log n | top share | target states | entropy | / log n | top share |
|---|---|---|---|---|---|---|---|---|
| 0 | 40,992 | .782 | .837 | .616 | 28,839 | .845 | .846 | .589 |
| 1 | 42,186 | .800 | .840 | .608 | 27,719 | .890 | .908 | .543 |
| 2 | 44,111 | .809 | .838 | .605 | 30,397 | .908 | .910 | .535 |
| 3 | 43,466 | .795 | .825 | .615 | 27,797 | .896 | .908 | .543 |
| 4 | 41,870 | .790 | .818 | .619 | 27,165 | .925 | .901 | .541 |
| 5 | 40,892 | .777 | .812 | .625 | 27,041 | .888 | .898 | .552 |
| 6 | 40,150 | .780 | .812 | .623 | 26,123 | .902 | .897 | .549 |
| 7 | 42,077 | .770 | .805 | .629 | 26,435 | .881 | .895 | .553 |
| 8 | 38,944 | .781 | .807 | .625 | 24,576 | .896 | .893 | .553 |

- Priority sharpens slowly: from gen 2 the top move's share rises .605 → .625-.629 and the normalised entropy falls
  .838 → .805. Targets are flatter than the offline search's from gen 1 on (.91 vs .85) and stay there.
- Both stay close to uniform (80-90% of the maximum entropy): 300 visits spread over few candidates. This is the
  search's output, not the network's own prior.

### End of run 1 and cost

The pod (`aw3gr6vv5a70pg`) was gone by 9:20 PM EST Dec 7, well before its 14 h cap, so it terminated itself after
the script ended: `completed_at` 8:14 PM EST Dec 7, model 9 trained.

Pod time at $2.69/h: `4uaagn9hdog7qa` ≈ 13.8 h, `lcn99bzobaz9wp` (half quota) ≈ 2.4 h, `8yfad7rxumul3i` ≈ 12.3 h
(until RunPod deleted it at the empty balance), `aw3gr6vv5a70pg` ≈ 8.7 h: ≈ 37 h, **≈ $100** (sweep not included),
against the ≈ $90-100 expected. Gens 8-9 cost about twice the earlier gens (model-vs-model mirrors).

Extended by 2 generations (`9e6f132`, `generations: 12`) on Dec 8: pod `hdkvm3mgl4p0nv` (27.2 cores), gen 10
started ≈ 8:50 AM EST with model 9 as player A, model 8 previous, model 2 fixed. Expected ≈ 11.5 h, ≈ $31.
Gen 11's games ended ≈ 7:10 PM EST and the pod went away ≈ 8:10 PM, an hour later, as model 11's training takes;
`completed_at` 8:08 PM EST (read from the volume when gen 12 started). ≈ 11.5 pod hours, ≈ $31
(the balance fell $34 between 9:20 PM Dec 7 and 9:25 PM Dec 8, storage included).

Gen 12 (`8b5dc72`, `generations: 13`): pod `a7nc6vr10yarcn` (27.2 cores), started ≈ 10:15 PM EST Dec 8 with model 11
as player A, model 10 previous, model 2 fixed. Expected ≈ 5.5 h, ≈ $15.
Gen 12's games ended ≈ 3:37 AM EST Dec 9; model 12 trained in 109 min (model 11: 60) and the run completed 5:26 AM
(`completed_at`, read from the volume afterwards). ≈ 7.2 pod hours, ≈ $19 (the balance fell $21 from 9:25 PM Dec 8, storage included).

## Model 12 with PIMC vs the offline search at perfect information (Dec 9)

Model 12 (`pauper-e2e/models/gen12`) as player A, PIMC with the opponent's hand hidden (as in its training games),
against the offline search with the hand visible and no PIMC, on the 8 mirrors, 200 games each: `generate.sh` with
`runpod/configs/gen5/<deck>-vs-<deck>.yml`, `PIMC=true SEE_HAND=false PRIORS=true TARGET_PRIORS=false MAX_PENDING=8
THREADS=auto` (27 game threads, one JVM), XMage `8557c141`, 300 sims, priority priors 1.5, most-visited move, no
noise, `timeout_ms` 60000. The setup of the PIMC-greedy vs offline runs in `gen5-data.md`. Pod `v2no28l8z4z8sx`, started
≈ 9:50 AM EST; output `/workspace/runs/gen5-e2e-m12-pimc-offline`, logs `/workspace/runs/e2e-m12-pimc-vs-offline`.

| mirror | model 12 vs offline | PIMC-greedy vs offline | PIMC-sampling vs offline (Dec 2) |
|---|---|---|---|
| Affinity | 70.5% (141/200) | 77.0% (154/200) | · |
| Burn | 62.0% (124/200) | 75.5% (Dec 2) | 56.5% |
| CawGates | 81.5% (163/200) | 85.5% (171/200) | · |
| Elves | 82.5% (165/200) | 86.5% (173/200) | · |
| Faeries | 58.5% (117/200) | 48.0% (Dec 2) | 53.5% |
| Rally | 61.5% (123/200) | 59.5% (119/200) | · |
| Spy | 51.3% (102/199) | 59.5% (119/200) | · |
| Wildfire | 66.0% (132/200) | 71.5% (143/200) | · |
| all | **66.7% ± 1.2 (1067/1599)** | **70.4% ± 1.1 (1126/1600)** | 55.0% (2 mirrors) |

One failed game (Spy); its cause is not in the logs that were kept. The run finished 3:11 PM EST: ≈ 5.4 pod hours, ≈ $15
(the balance fell $16.57, storage included), plus a 15-minute pod to read Wildfire's result after the first one terminated.

- On Burn and Faeries together, model 12 (60.3%) is level with PIMC-greedy (61.8%), the mix reversed: +10.5 on Faeries,
  −13.5 on Burn. Spy is a coin flip; CawGates and Elves above 80%.

PIMC-greedy's other 6 mirrors (Dec 9) were run in the same setup as model 12's: `MODEL=pauper-PIMC-greedy-gnn/PIMC-greedy
CKPT=model-e3.pt.gz`, the same overrides, output `/workspace/runs/gen5-pimc-greedy-offline-pi` (Burn and Faeries are from
Dec 2, in the same directory). Pod `a69rushrxn84wi`, 6:12-10:49 PM EST, ≈ 4.6 pod hours, ≈ $12. No failed games.

- PIMC-greedy beats the offline search by 3.7 points more than model 12 does (≈ 2.3 SE). It is ahead on 6 of the 8
  mirrors, behind on Faeries (−10.5) and Rally (−2). Ten generations of run 1 have not caught up with a model trained
  once on about half as many states, from P2-3 vs P2-2 games.

## Model 12 vs PIMC-greedy (Dec 9-10, stopped early)

Head-to-head, model 12 as player A, PIMC with the hand hidden and the most-visited move on both seats: `runpod/configs/h2h-<deck>.yml`,
`MAX_PENDING=8`, XMage `8557c141`, 300 sims. Output `/workspace/runs/h2h-e2e-m12-vs-pimc-greedy`. Pod `1v8xf500jqo1th`,
5:56 PM-12:18 AM EST, ≈ 6.4 pod hours, ≈ $17; stopped during Elves, once the result was clear.

| mirror | model 12 wins |
|---|---|
| Affinity | 35.0% (70/200) |
| Burn | 33.0% (66/200) |
| CawGates | 35.5% (71/200) |
| all | **34.5% ± 1.9 (207/600)** |

No failed games.

- PIMC-greedy beats model 12 by about 30 points in direct play, a far wider gap than vs the offline search shows (3.7).

## Run 2: no sampling (Dec 10)

`configs/run-greedy.yml` (`pauper-e2e-greedy`): run 1 with the most-visited move on every seat from gen 1
(`curriculum-greedy.yml`, `sample: false`), run 1's model 2 (`pauper-e2e/models/gen2`) as the fixed opponent in
mirrors from gen 1, 10 generations. Gen 0 is run 1's (its games and model 0, copied with `FROM=pauper-e2e`); the
matchup draws, priors, training and XMage `8557c141` are as in run 1.

Pod `wtjrqbi373f5dl` (RTX PRO 6000, 27.2 cores, 4 JVMs x 8 threads), 9:12 PM EST Dec 9 to 9:12 PM EST Dec 11 (gens
0-9): ≈ 48 pod hours, ≈ $129. Extended to 13 generations (gens 10-12, `c4aca63`) to match run 1: pod `trkkse0w4nge6v`,
2:40 AM to ≈ 8:45 PM EST Dec 12, ≈ 18 pod hours, ≈ $48 (plus two 15-minute pods to read the volume, ≈ $0.60). Run 2
in all: ≈ 66 pod hours, ≈ $178. No failed games. The fixed opponent plays greedily
too, so "vs model 2" here is not comparable with run 1's (where model 2 sampled at T 0.5).

| gen | player A | A vs model 2 (run 1) | A vs previous | A vs current | held-out total (value) |
|---|---|---|---|---|---|
| 0 | offline (run 1's gen 0) | · | 38.4% | 46.3% | |
| 1 | model 0 | 43.4% | 62.9% (offline) | 55.1% | |
| 2 | model 1 | 44.1% | 55.5% | 51.2% | .269 (.043) |
| 3 | model 2 | 48.0% | 42.2% | 56.2% | .253 (.042) |
| 4 | model 3 | 47.3% | 49.2% | 47.8% | .241 (.041) |
| 5 | model 4 | 49.6% | 51.6% | 43.4% | .232 (.041) |
| 6 | model 5 | 57.0% | 53.5% | 47.3% | .226 (.040) |
| 7 | model 6 | 54.7% | 48.8% | 53.9% | .219 (.040) |
| 8 | model 7 | 51.2% | 53.1% | 49.6% | .216 (.040) |
| 9 | model 8 | 61.3% | 42.6% | 51.6% | .214 (.039) |
| 10 | model 9 | 60.5% | 47.3% | 48.8% | .212 (.039) |
| 11 | model 10 | 65.2% | 54.3% | 53.9% | .210 (.038) |
| 12 | model 11 | 62.9% | 53.5% | 53.9% | .205 (.038) |

256 games per cell (± 3.1). Held-out loss is model N's (trained after gen N) on gen N's held-out games; model 12 trained
3 epochs in 42 min on 1.64M states.

- The run passes model 2 at model 5 and holds 60-65% from model 8 on, about where run 1 was against its sampling
  model 2 (56.6-62.9% for models 7-11). Whether sampling helps or hurts needs a head-to-head of the two runs' models.

## Run 2's model 12 vs run 1's model 12 (Dec 13)

Does training on greedy play beat training on sampled play? Head-to-head, run 2's model 12 (no sampling) as player A,
run 1's model 12 (sampling) as player B; PIMC with the hand hidden and the most-visited move on both seats, priority
priors on: `runpod/configs/h2h-<deck>.yml`, `MAX_PENDING=8`, XMage `8557c141`, 300 sims. Output
`/workspace/runs/h2h-e2e-greedy-m12-vs-sample-m12`. Pod `4mai5fopqegn4x`, ≈ 9:55-11:12 AM EST, ≈ 1.3 pod hours, ≈ $3.50
(plus a 3-minute pod to read the volume, ≈ $0.15).

| mirror | run 2 (greedy) wins |
|---|---|
| Burn | 40.0% (80/200) |
| Faeries | 45.0% (90/200) |
| both | **42.5% ± 2.5 (170/400)** |

No failed games.

- The sampling-trained model wins, by 15 points (3 SE) over both mirrors. The test favours run 2: both seats play the
  most-visited move, the regime run 2 trained in and run 1 did not. Run 2 also had an online opponent (run 1's model 2)
  from gen 1, while run 1 played the offline search through gen 7.
- Against their own yardstick the runs look level: model 11 vs model 2 scored 62.9% in both (run 1 sampling on both
  seats, run 2 greedy on both). Run 2 got as good at beating model 2 in its own regime without getting as strong.
- Why the Dec 2 test (`gen5-data.md`, PIMC-greedy vs PIMC-sampling, 55.3% for greedy) pointed the other way:
  - Temperature: its sampling arm sampled at T 1.5 on both seats, enough to damage the games (PIMC-sampling skipped
    9-14% of land drops in play, and its value head rated the skipped land as better in 76% of positions). Run 1
    sampled at T 0.5 on the network seats, which mostly chooses among moves the search rates about equally.
  - One shot vs a loop: Dec 2 trained once on strong players' games (P2-3 vs P2-2), where only move quality counts. In
    the loop the model trains on its own games, and greedy play on both seats keeps it on the same lines.
  - Size: the Dec 2 head-to-head was about 2 SE, all of it on Burn (60.5%; Faeries 50.0%).
- Confounds: the runs also differ in opponent mix from gen 1 to gen 7 (above), and there is one seed per arm.
- Conclusion: keep low-temperature sampling (T 0.5) in the loop; the Dec 2 result argues only against high temperatures.
- Neither run approaches PIMC-greedy (one training pass on about 5,100 games of P2-3 vs P2-2): run 1's model 12 won
  34.5% against it (above), so run 2's would likely do worse.
