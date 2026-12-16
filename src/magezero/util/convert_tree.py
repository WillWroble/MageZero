"""Converts shards from XMage's tree encoder (policy-choice-fix / graph-encoder: ZONE nodes, containment edges) to the
entity graph that graph-encoder-flat emits, so old data can train and test the new architecture.

Per state, as StateEncoder (graph-encoder-flat) would have encoded it:
- a player's Hand / Graveyard / CommandZone cards: owner edge to the player and a zone leaf (HAND, GRAVEYARD, COMMAND);
  its Battlefield permanents: controller edge to the player and zone leaf BATTLEFIELD; BattlefieldSize and
  GraveyardSize move from the zone to the player; emblem abilities in the CommandZone get a source edge to the player
- the Stack zone goes (StackSize moves to ROOT); a stack object's isController leaf becomes a controller edge (to the
  decider: old shards hold only their own player's decisions, and isController is relative to that player); its source
  card's edge is labelled CardSource, and that card gets zone leaf STACK and an owner edge to the stack's controller
- Exile and its piles go: an exiled card gets zone leaf EXILED and its pile's name leaf (label ExileZone); a pile
  linked to a permanent ("exiled") becomes ExileSource edges from the permanent
- an ability hanging from a card, permanent or stack object (containment) points to it instead (label source)
- ROOT's edges to the players, and the edges to PassAbility and StopChoosing, go; player names become "player"
- CanPlayLand only on the active player
Not recoverable from old data (left out): ROOT's TurnNumber (old shards hold only the decider's states, so whole turns
go unrecorded), an exiled card's owner, a permanent's owner when it isn't its controller, the owner of a revealed card
(OptionPile). A stack source card's owner is taken to be the stack object's controller.
two_way (--two-way): also each target -> its stack object (TargetedBy); each blocker -> the attacker it blocks (Blocked)
in place of the attacker -> blocker edge (blocker); and in a block assignment (CHOOSE_TARGET in DECLARE_BLOCKERS, every candidate an attacker or StopChoosing) each candidate
attacker -> the blocker being decided (CandidateBlocker), instead of ROOT's DecisionSource edge to it.
owns (--owns): also each owner edge's reverse, player -> card (Owns).
blocked (--blocked): each blocker -> the attacker it blocks (blocked) in place of the attacker -> blocker edge.
candidate_choice (--candidate-choice): as XMage graph-encoder-flat 9a2bcee5 encodes a target decision's options: each
option -> the decision source (CandidateChoice; -> ROOT when the state has no DecisionSource edge). The options are the
OptionPile cards, whose ROOT edges go, or else the decision's candidates (StopChoosing included when it is one); in a
block assignment also every other attacking creature, as XMage offers them all and the search prunes illegal blocks.
root_edge (--root-edge): each permanent reads ROOT (ROOT -> permanent, label Root), unless it already does.
player_root (--player-root): each player reads ROOT (ROOT -> player, label Root).
stop_root (--stop-root): the StopChoosing card reads ROOT (ROOT -> StopChoosing, label Root), unless it already does.
stop_decider (--stop-decider): the StopChoosing card reads the deciding player (label Decider).
attacked_by (--attacked-by): each defender (player or planeswalker) also reads the creatures attacking it (label
AttackedBy), alongside each attacker's defender edge to it.
source_reads_root (--source-reads-root): the decision source reads ROOT (DecisionSource reversed); it takes the place of
a permanent's Root edge.
no_block_choice (--no-block-choice): with candidate_choice, a block assignment's attackers don't read the blocker
(no CandidateChoice edges to them; StopChoosing keeps its own).

  PYTHONPATH=. python util/convert_tree.py OLD_DIR NEW_DIR [--two-way] [--owns] [--blocked] [--candidate-choice] [--root-edge] [--player-root]
  [--stop-root] [--stop-decider] [--source-reads-root] [--attacked-by]
  [--no-block-choice]   (every .h5/.hdf5 under OLD_DIR, same relative paths)"""
import sys
from pathlib import Path

import h5py
import numpy as np

from dataset import KEYS, shard_problem, states_of
from vocab import feature_id as F

TYPES = ("PLAYER", "ZONE", "STACK_OBJECT", "PERMANENT", "CARD", "ABILITY")
ROOT, LEAF = "ROOT", "LEAF"
PLAYER_ZONES = {"Hand": "HAND", "Graveyard": "GRAVEYARD", "CommandZone": "COMMAND", "Battlefield": "BATTLEFIELD"}
NEW_LEAVES = ("HAND", "GRAVEYARD", "COMMAND", "BATTLEFIELD", "STACK", "EXILED", "player")


def kinds(ids):
    """Old node kind per node: a type name, ROOT (id 0) or LEAF."""
    out = np.full(len(ids), LEAF, dtype=object)
    for t in TYPES:
        out[ids == F(t)] = t
    out[ids == 0] = ROOT
    return out


def convert(s: dict, two_way: bool = False, owns: bool = False, blocked: bool = False, candidate_choice: bool = False,
            root_edge: bool = False, player_root: bool = False, stop_root: bool = False,
            no_block_choice: bool = False, stop_decider: bool = False, source_reads_root: bool = False,
            attacked_by: bool = False) -> dict:
    """One shard's arrays (KEYS and /game_offsets) in the old layout -> the same keys in the entity layout."""
    ids, values = s["/indices"].astype(np.int64), s["/values"].astype(np.int64)
    N = len(s["/row"])
    node_state, e_state = states_of(s["/offsets"]), states_of(s["/edge_offsets"])
    child = s["/edge_child"].astype(np.int64) + s["/offsets"][e_state]
    parent = s["/edge_parent"].astype(np.int64) + s["/offsets"][e_state]
    label = s["/edge_label"].astype(np.int64)
    kind = kinds(ids)
    ck, pk = kind[child], kind[parent]
    leaf_c = ck == LEAF
    NONE, NAME = F("NONE"), F("name")

    # each typed node's name (its name leaf's id)
    name = np.zeros(len(ids), np.int64)
    named = (label == NAME) & leaf_c
    name[parent[named]] = ids[child[named]]

    # players: each state's decider, and the other player
    players = np.flatnonzero(kind == "PLAYER")
    is_dec = np.zeros(len(ids), bool)
    is_dec[parent[ids[child] == F("IsDecisionPlayer")]] = True
    active = np.zeros(len(ids), bool)
    active[parent[ids[child] == F("IsActivePlayer")]] = True
    decider = np.full(N, -1)
    decider[node_state[players[is_dec[players]]]] = players[is_dec[players]]
    other = np.full(N, -1)
    other[node_state[players[~is_dec[players]]]] = players[~is_dec[players]]

    # zones: a player's zone and its kind; Exile, Stack; exile piles and their permanent
    zone = kind == "ZONE"
    zone_player = np.full(len(ids), -1)
    held = zone[child] & (pk == "PLAYER")
    zone_player[child[held]] = parent[held]
    zone_kind = {k: zone & (name == F(k)) & (zone_player >= 0) for k in PLAYER_ZONES}
    exile, stack = zone & (name == F("Exile")), zone & (name == F("Stack"))
    pile = np.zeros(len(ids), bool)
    pile[child[zone[child] & exile[parent]]] = True
    pile_perm = np.full(len(ids), -1)
    linked = zone[child] & (pk == "PERMANENT")
    pile[child[linked]] = True
    pile_perm[child[linked]] = parent[linked]
    pile_name = np.full(len(ids), -1)  # each pile's name leaf node
    pn = named & pile[parent]
    pile_name[parent[pn]] = child[pn]

    # new leaves, one node of each per state (as StateEncoder shares leaves by name)
    new_ids = [ids, np.array([F(n) for n in NEW_LEAVES] * N, np.int64)]
    new_values = [values, np.zeros(len(NEW_LEAVES) * N, np.int64)]
    new_state = [node_state, np.repeat(np.arange(N), len(NEW_LEAVES))]
    base = len(ids) + np.arange(N) * len(NEW_LEAVES)
    leaf_of = {n: base + i for i, n in enumerate(NEW_LEAVES)}
    root = np.flatnonzero(kind == ROOT)
    root_of = np.full(N, -1)
    root_of[node_state[root]] = root

    keep = np.ones(len(label), bool)
    add = []  # (child, parent, label) arrays

    def edge(c, p, lbl):  # lbl: a label name, a label id, or one label id per edge
        c, p = np.asarray(c, np.int64), np.asarray(p, np.int64)
        add.append((c, p, np.broadcast_to(np.asarray(F(lbl) if isinstance(lbl, str) else lbl, np.int64), c.shape)))

    # player zones
    for k, new in PLAYER_ZONES.items():
        z = zone_kind[k]
        into = z[parent]
        ent = into & ~leaf_c & (ck != "ABILITY")
        edge(zone_player[parent[ent]], child[ent], "controller" if k == "Battlefield" else "owner")
        edge(leaf_of[new][node_state[child[ent]]], child[ent], "zone")
        counters = into & leaf_c & (label != NAME)  # BattlefieldSize, GraveyardSize
        edge(child[counters], zone_player[parent[counters]], label[counters])
        emblem = into & (ck == "ABILITY")
        edge(zone_player[parent[emblem]], child[emblem], "source")
        keep &= ~into
    keep &= ~(zone[child] & (pk == "PLAYER"))

    # stack
    into = stack[parent]
    size = into & leaf_c & (ids[child] == F("StackSize"))
    edge(child[size], root_of[node_state[child[size]]], NONE)
    keep &= ~into & ~stack[child]
    so = np.flatnonzero(kind == "STACK_OBJECT")
    is_ctrl = np.zeros(len(ids), bool)
    ic = ids[child] == F("isController")
    is_ctrl[parent[ic]] = True
    keep &= ~ic
    controller = np.where(is_ctrl[so], decider[node_state[so]], other[node_state[so]])
    edge(controller, so, "controller")
    so_ctrl = np.full(len(ids), -1)
    so_ctrl[so] = controller
    src = (pk == "STACK_OBJECT") & np.isin(ck, ("CARD", "PERMANENT")) & (label == NONE)  # its source card or permanent
    label[src] = F("CardSource")
    has_zone = np.zeros(len(ids), bool)  # cards that already get a zone from a player zone or exile
    for k in PLAYER_ZONES:
        has_zone[child[zone_kind[k][parent] & ~leaf_c]] = True
    has_zone[child[pile[parent] & ~leaf_c]] = True
    on_stack = src & (ck == "CARD") & ~has_zone[child]
    edge(leaf_of["STACK"][node_state[child[on_stack]]], child[on_stack], "zone")
    edge(so_ctrl[parent[on_stack]], child[on_stack], "owner")

    # exile
    into = pile[parent] & (ck == "CARD")
    edge(leaf_of["EXILED"][node_state[child[into]]], child[into], "zone")
    edge(pile_name[parent[into]], child[into], "ExileZone")
    from_perm = into & (pile_perm[parent] >= 0)
    edge(child[from_perm], pile_perm[parent[from_perm]], "ExileSource")
    keep &= ~pile[parent] & ~pile[child] & ~exile[parent] & ~exile[child]

    # abilities point to their source; ROOT's players, Pass and StopChoosing lose their edges
    own = (ck == "ABILITY") & np.isin(pk, ("CARD", "PERMANENT", "STACK_OBJECT")) & (label == NONE)
    edge(parent[own], child[own], "source")
    keep &= ~own
    keep &= ~((pk == ROOT) & (ck == "PLAYER"))
    keep &= ~((ck == "ABILITY") & (name[child] == F("PassAbility")))
    keep &= ~((ck == "CARD") & (name[child] == F("StopChoosing")))

    # player names; CanPlayLand only on the active player
    pname = named & (pk == "PLAYER")
    keep &= ~pname
    edge(leaf_of["player"][node_state[parent[pname]]], parent[pname], "name")
    keep &= ~((ids[child] == F("CanPlayLand")) & ~active[parent])

    cand_state = states_of(s["/policy_offsets"])
    cand = s["/policy_node"].astype(np.int64) + s["/offsets"][cand_state]
    attacking = np.zeros(len(ids), bool)
    attacking[parent[ids[child] == F("Attacking")]] = True

    def block_assignments():
        """Per state: a block assignment (CHOOSE_TARGET in DECLARE_BLOCKERS, every candidate an attacker or StopChoosing)."""
        stop_node = np.zeros(len(ids), bool)
        stop_node[parent[named & (ids[child] == F("StopChoosing"))]] = True
        blockers_step = np.zeros(N, bool)
        blockers_step[node_state[parent[(pk == ROOT) & (ids[child] == F("DECLARE_BLOCKERS"))]]] = True
        n_att = np.bincount(cand_state, attacking[cand], minlength=N)
        n_other = np.bincount(cand_state, ~attacking[cand] & ~stop_node[cand], minlength=N)
        return (s["/row"][:, 3] == 3) & blockers_step & (n_att > 0) & (n_other == 0)

    if two_way:
        aimed = (pk == "STACK_OBJECT") & ~leaf_c & np.isin(label, [F(f"TARGET@{i}") for i in range(10)])
        edge(parent[aimed], child[aimed], "TargetedBy")
        blocks = label == F("blocker")
        edge(parent[blocks], child[blocks], "Blocked")
        keep &= ~blocks
        source = np.full(N, -1)
        ds = (pk == ROOT) & (label == F("DecisionSource"))
        source[node_state[parent[ds]]] = child[ds]
        assign = block_assignments() & (source >= 0)
        m = assign[cand_state] & attacking[cand]
        edge(source[cand_state[m]], cand[m], "CandidateBlocker")
        keep &= ~(ds & assign[node_state[parent]])

    if blocked:
        blocks = label == F("blocker")
        edge(parent[blocks], child[blocks], "blocked")
        keep &= ~blocks

    if candidate_choice:
        source = np.array(root_of)  # the decision source, else ROOT
        ds = (pk == ROOT) & (label == F("DecisionSource"))
        source[node_state[parent[ds]]] = child[ds]
        pile = (pk == ROOT) & (label == F("OptionPile"))
        has_pile = np.zeros(N, bool)
        has_pile[node_state[child[pile]]] = True
        edge(source[node_state[child[pile]]], child[pile], "CandidateChoice")
        keep &= ~pile
        assign = block_assignments()
        m = (s["/row"][cand_state, 3] == 3) & ~has_pile[cand_state]
        if no_block_choice:
            m &= ~(assign[cand_state] & attacking[cand])
        edge(source[cand_state[m]], cand[m], "CandidateChoice")
        # a block assignment's options are every attacking creature, as XMage lists them; the recorded candidates
        # hold only those the search kept (an attacker this blocker can't block is pruned)
        if not no_block_choice:
            att = np.flatnonzero(attacking & assign[node_state])
            edge(source[node_state[att]], att, "CandidateChoice")

    if source_reads_root:  # before root_edge, so a permanent source keeps this label rather than Root
        ds = keep & (pk == ROOT) & (label == F("DecisionSource"))
        edge(parent[ds], child[ds], "DecisionSource")
        keep &= ~ds

    if root_edge:  # added last, so a permanent that already reads ROOT (CandidateChoice) keeps that edge
        perm = np.flatnonzero(kind == "PERMANENT")
        edge(root_of[node_state[perm]], perm, "Root")

    if attacked_by:
        d = label == F("defender")  # attacker -> defender: the defender reads the attacker
        edge(parent[d], child[d], "AttackedBy")

    if player_root:
        edge(root_of[node_state[players]], players, "Root")

    if stop_decider:
        stop = parent[named & (ids[child] == F("StopChoosing"))]
        edge(decider[node_state[stop]], stop, "Decider")

    if stop_root:
        stop = parent[named & (ids[child] == F("StopChoosing"))]
        edge(root_of[node_state[stop]], stop, "Root")

    c = np.concatenate([child[keep]] + [a[0] for a in add])
    p = np.concatenate([parent[keep]] + [a[1] for a in add])
    lbl = np.concatenate([label[keep]] + [a[2] for a in add])
    ids, values, node_state = np.concatenate(new_ids), np.concatenate(new_values), np.concatenate(new_state)
    kind = np.concatenate([kind, np.full(len(ids) - len(kind), LEAF, dtype=object)])
    # one edge per (parent, child) pair, as FeatureGraph keeps them; then the nodes still in use (typed nodes other
    # than zones, leaves with a parent), in state order
    _, first = np.unique(np.stack([p, c]), axis=1, return_index=True)
    first = np.sort(first)
    c, p, lbl = c[first], p[first], lbl[first]
    if owns:
        owned = lbl == F("owner")
        c, p = np.concatenate([c, p[owned]]), np.concatenate([p, c[owned]])
        lbl = np.concatenate([lbl, np.full(int(owned.sum()), F("Owns"), lbl.dtype)])
    used = (kind != "ZONE") & (kind != LEAF)
    used[c] = True
    used &= kind != "ZONE"
    assert used[p].all() and used[c].all(), "an edge touches a removed node"
    nodes = np.flatnonzero(used)
    nodes = nodes[np.argsort(node_state[nodes], kind="stable")]
    new_index = np.full(len(ids), -1)
    new_index[nodes] = np.arange(len(nodes))
    offsets = np.concatenate([[0], np.cumsum(np.bincount(node_state[nodes], minlength=N))]).astype(np.int64)
    e_state = node_state[p]
    order = np.argsort(e_state, kind="stable")
    c, p, lbl, e_state = c[order], p[order], lbl[order], e_state[order]
    cand_state = states_of(s["/policy_offsets"])
    cand = new_index[s["/policy_node"].astype(np.int64) + s["/offsets"][cand_state]]
    assert (cand >= 0).all(), "a policy candidate was removed"
    out = {"/indices": ids[nodes].astype(np.int32), "/values": values[nodes].astype(np.int32), "/offsets": offsets,
           "/edge_child": (new_index[c] - offsets[e_state]).astype(np.int32),
           "/edge_parent": (new_index[p] - offsets[e_state]).astype(np.int32), "/edge_label": lbl.astype(np.int32),
           "/edge_offsets": np.concatenate([[0], np.cumsum(np.bincount(e_state, minlength=N))]).astype(np.int64),
           "/policy_node": (cand - offsets[cand_state]).astype(np.int32)}
    for key in ("/policy_visits", "/policy_offsets", "/row", "/game_offsets"):
        out[key] = s[key]
    return out


def convert_file(src: str, dst: str, **options) -> None:
    with h5py.File(src, "r") as f:
        s = {key: f[key][...] for key in KEYS + ("/game_offsets",)}
    problem = shard_problem(s)
    if problem:  # as H5Graphs skips them
        print(f"[warn] skipping inconsistent shard {src}: {problem}")
        return
    out = convert(s, **options)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dst, "w") as f:
        for key, a in out.items():
            f[key] = a
    print(f"{src}: {len(s['/indices']) / len(s['/row']):.1f} -> {len(out['/indices']) / len(out['/row']):.1f} nodes per state")


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    for f in sorted(list(src.rglob("*.h5")) + list(src.rglob("*.hdf5"))):
        try:
            convert_file(str(f), str(dst / f.relative_to(src)), **{o[2:].replace("-", "_"): True for o in sys.argv[3:]})
        except (OSError, KeyError) as e:  # as H5Graphs skips them
            print(f"[warn] skipping unreadable shard {f}: {e}")
