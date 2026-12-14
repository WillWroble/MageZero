# MTG Engine Standard for Reinforcement Learning

**Status:** Proposal for discussion.

The goal of this standard is to establish a common set of capabilities for Magic: The Gathering engines used in reinforcement learning research. Engines may differ in their internal implementation, representation, and performance optimizations. The standard is intended to make it possible to compare and combine engines, encoders, network architectures, and RL algorithms without requiring everyone to use the same engine.

## 1. Factorized decision interface

Combat and other compound decisions should be factorized into a small, reusable set of decision types, such as priority, target selection, choice, amount, and yes/no.

For example, attack and block assignments should be expressible as sequences of individual target decisions rather than a single enumeration of all possible assignments. The state exposed at each step should include the selections already made and the legal options for the next selection. The same decision types should be reusable across different cards and game mechanics.

## 2. Opt-in heuristic decisions

Strategically meaningful decisions made by engine heuristics must be optional. An RL agent should be able to opt out of these heuristics and make the underlying decisions itself.

This includes manual mana tapping and payment, all legally available priority windows, and full combat and other micro-decisions. Forced actions that involve no strategic choice may still be resolved automatically.

## 3. Full functional game state

The engine should expose the functional semantics of the game state to the encoder, rather than restrict it to a predetermined ML feature representation.

This includes:

- The current properties of cards, permanents, players, and stack objects.
- Static, activated, and triggered abilities, including dynamically granted or temporarily modified abilities on permanents.
- Card-specific counters, watchers, and other stateful variables that affect game mechanics.
- Relationships between game objects, including ownership, control, ability sources, attachments, targets, and combat assignments.
- Ideally, reusable static card, ability, cost, and effect text, allowing encoders to derive semantic features directly from the engine.

This is particularly important for graph-based encoders such as the [MageZero entity network](magezero-gnn-spec.md), but the state interface should remain independent of any particular encoder or architecture. Exposure of hidden information must respect the observation mode defined in requirement 11.

## 4. Spellbench support

Engines should support evaluation through Spellbench to enable standardized cross-engine comparisons of agents and reproducible benchmarking.

## 5. Search support

Engines should support search over game states, including the ability to explore alternative decision sequences from the same state without mutating other search branches.

The engine should not be tied to a specific search algorithm. Efficient state copying or equivalent reversible state transitions should be supported.

## 6. Legality validation

Game rules and legal action generation should be extensively validated against other engines. Discrepancies should be investigated against the game rules and captured in reproducible regression tests.

Cross-engine agreement is useful evidence of correctness, but is not a substitute for resolving discrepancies according to the rules of Magic.

## 7. GPU-accelerated RL pipelines

Engines should support synchronous RL pipelines with batched GPU policy/value inference across concurrently running games or search states.

The interface should permit efficient communication with an external network evaluator, without requiring a particular ML framework, inference runtime, or transport protocol.

## 8. Persistent game-state recording

Engines should support saving game states to a persistent file format for post-hoc analysis and offline training.

Recorded trajectories should preserve decision states, legal candidates, selected actions, game boundaries and outcomes, and search statistics when available. The format should allow the recorded states to be examined independently of live gameplay.

## 9. Deterministic gameplay

Engine gameplay must be deterministic given the same initial conditions, random seed, and sequence of decisions. Random game events should be reproducible through seeded randomness.

This requirement applies to the game engine itself. Neural network inference, search algorithms, and agent performance do not necessarily need to be deterministic.

## 10. Stable entity identifiers and references

Cards, permanents, abilities, players, and stack objects should have stable identifiers over their relevant lifetimes.

References between entities should be exposed consistently so that encoders can represent relationships and track objects across successive states. Identifiers need not be shared between engines.

## 11. Configurable information visibility

Engines should support:

- Perfect-information gameplay and observations.
- Player-perspective observations restricted to the information available to the deciding player.
- Sampling hidden information consistent with that player's knowledge for search algorithms such as PIMC and ISMCTS.

The encoder should have access to everything the decision player legally knows, including previously revealed information to the extent that it remains known under the game rules and observation history.

---

The aim is to standardize capabilities, not implementations. An engine should expose game semantics, enforce legality, and provide efficient state transitions, while leaving representation, strategic decision-making, and learning algorithms to the encoder and agent.
