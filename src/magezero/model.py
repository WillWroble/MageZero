import gzip
import math
from enum import Enum, IntEnum
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from vocab import FeatureVocab

"""
MageZero graph network for AlphaZero style MCTS. Input: StateEncoder's entity graph, nodes typed
(ROOT, PLAYER, STACK_OBJECT, PERMANENT, CARD, ABILITY) or LEAF, edges from an entity to what it refers to
(an ability to its source, a card to its owner, a permanent to its controller, a stack object to its targets, ...).
  embeddings: typed node = type embedding; leaf = leaf vocab row + numeric value * one learned vector
  local layers: 2 passes (separate weights), each one LocalLayer per type, run in STAGES order; every node attends over
      [itself, its children + edge label embedding], i.e. its leaves and the entities it refers to.
      Embeddings and local layers are local_d_model wide; a linear map takes the nodes to d_model if it differs
  global layers: 2-layer TransformerEncoder over [CLS, registers, the state's internal nodes]
      ├── MLP(d -> 256 -> 1)  per node      priority       (read at ABILITY nodes)
      ├── MLP(d -> 256 -> 1)  per node      target         (read at any internal node)
      ├── MLP(d -> 256 -> 2)  CLS           choose_use     (false, true)
      └── MLP(d -> 256 -> 1)  PLAYER nodes  value          tanh(own player's score - opponent's)
"""


GLOBAL_MAX = 2**31-1

D_MODEL = 128
N_HEADS = 4
D_FF = 256
DROPOUT = 0.0
N_PASSES = 2
GLOBAL_LAYERS = 2
HIDDEN_MLP = 256
EMBED_STD = 0.02  # the embedding tables' initial rows: small, so Adam's steps are large relative to them
VALUE_SCALE = 20  # a leaf's numeric value scales one learned vector by v / VALUE_SCALE: most numbers in Magic are 0-20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"  # autocast + GradScaler


class ActionType(Enum):
    """Java ActionEncoder.ActionType (stored as its ordinal)."""
    PRIORITY = 0
    CHOOSE_NUM = 1
    BLANK = 2
    CHOOSE_TARGET = 3
    MAKE_CHOICE = 4
    CHOOSE_USE = 5


class NodeType(IntEnum):
    """Java FeatureGraph.Node.Type, plus the root."""
    ROOT = 0
    PLAYER = 1
    STACK_OBJECT = 2
    PERMANENT = 3
    CARD = 4
    ABILITY = 5
    LEAF = 6


# local stage order: an entity after the ones it usually refers to, so they arrive updated in the same pass
STAGES = (NodeType.PLAYER, NodeType.PERMANENT, NodeType.CARD, NodeType.STACK_OBJECT, NodeType.ABILITY, NodeType.ROOT)
# the priority head scores ABILITY nodes: playable abilities, and the choice and amount options MCTS reads it for
PRIORITY_ACTIONS = (ActionType.PRIORITY, ActionType.CHOOSE_NUM, ActionType.MAKE_CHOICE)
PRIORITY_TYPES = (NodeType.ABILITY,)
# the target head scores any entity: targets, players, revealed cards, and triggers to order (ABILITY nodes)
TARGET_TYPES = (NodeType.PLAYER, NodeType.STACK_OBJECT, NodeType.PERMANENT, NodeType.CARD, NodeType.ABILITY)

HEADS = ("priority", "choose_target", "choose_use", "value")
POLICY_HEADS = HEADS[:3]


class Graphs(NamedTuple):
    """A batch of state graphs, concatenated: the network's input."""
    node_type: torch.Tensor     # [N] NodeType
    node_row: torch.Tensor      # [N] leaf vocab row; -1 for typed nodes and leaves outside the vocab
    node_value: torch.Tensor    # [N] numeric value (0 for non-numeric)
    node_offsets: torch.Tensor  # [B+1] first node of each state
    edge_child: torch.Tensor    # [E] node index (batch-wide)
    edge_parent: torch.Tensor   # [E] node index (batch-wide)
    edge_label: torch.Tensor    # [E] edge vocab row + 1; 0 for labels outside the vocab

    def to(self, device):
        return Graphs(*(t.to(device, non_blocking=True) for t in self))


class Targets(NamedTuple):
    """Training labels for a batch of states."""
    value: torch.Tensor         # [B] result label
    action_type: torch.Tensor   # [B] ActionType value
    use_visits: torch.Tensor    # [B, 2] CHOOSE_USE visits (false, true)
    cand_node: torch.Tensor     # [C] policy candidate node index (batch-wide)
    cand_visits: torch.Tensor   # [C] MCTS visits
    cand_graph: torch.Tensor    # [C] state of each candidate

    def to(self, device):
        return Targets(*(t.to(device, non_blocking=True) for t in self))


class Plan(NamedTuple):
    """NetGraph.plan's output: index tensors for one batch of graphs, and the global sequence width."""
    leaves: torch.Tensor      # nodes with a leaf embedding
    stages: list              # (layer name, nodes, children, edge labels, each child's parent position), plus
                              # with a node cache (cache slots of the nodes, nodes read from the cache, their slots)
    internal: torch.Tensor    # global tokens
    gi: torch.Tensor          # state of each global token
    pos: torch.Tensor         # position of each global token in its state's sequence
    counts: torch.Tensor      # global tokens per state
    width: int                # padded sequence length (1 + the largest count)

    def to(self, device):
        def move(x):
            return x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x
        return Plan(move(self.leaves), [tuple(move(x) for x in st) for st in self.stages],
                    *(move(x) for x in self[2:]))


def graph_index(offsets: torch.Tensor) -> torch.Tensor:
    """State of each node, from a batch's node offsets."""
    return torch.repeat_interleave(torch.arange(offsets.numel() - 1, device=offsets.device), offsets.diff())


def segment_logsumexp(x: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    """Log-sum-exp over the rows of x that share an index in seg (values 0..n-1); returns n rows."""
    index = seg.view(-1, *([1] * (x.dim() - 1))).expand_as(x)
    with torch.no_grad():  # the max only stabilizes; the result and its gradient don't depend on it
        m = x.new_full((n, *x.shape[1:]), float("-inf")).scatter_reduce(0, index, x, "amax")
    return m + x.new_zeros((n, *x.shape[1:])).index_add(0, seg, (x - m[seg]).exp()).log()


class LocalLayer(nn.TransformerEncoderLayer):
    """A pre-norm transformer layer run over each node's [node, children...] sequence, keeping only
    the node's output token. The children's output tokens would be discarded, so only the node's
    query is computed: attention from the node to itself and its children, then the FFN on the node.
    Same parameters, init and result as nn.TransformerEncoderLayer, without padding to the largest
    child count and without running the FFN on children."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__(d_model, n_heads, d_ff, dropout, activation="gelu", batch_first=True, norm_first=True)

    def forward(self, node: torch.Tensor, child: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        """node: [S, d] this stage's nodes; child: [E, d] child tokens (child embedding + edge label
        embedding); seg: [E] position in `node` of each child's parent. Returns the nodes' new embeddings."""
        S, d = node.shape
        H, dh = self.self_attn.num_heads, self.self_attn.head_dim
        w, b = self.self_attn.in_proj_weight, self.self_attn.in_proj_bias
        q, k, v = F.linear(self.norm1(node), w, b).chunk(3, dim=-1)
        k_child, v_child = F.linear(self.norm1(child), w[d:], b[d:]).chunk(2, dim=-1)
        seg = torch.cat([torch.arange(S, device=seg.device), seg])  # each node also attends to itself
        k = torch.cat([k, k_child]).view(-1, H, dh)
        v = torch.cat([v, v_child]).view(-1, H, dh)
        score = (q.reshape(S, H, dh)[seg] * k).sum(-1).float() / math.sqrt(dh)  # [S+E, H]
        attn = (score - segment_logsumexp(score, seg, S)[seg]).exp()
        attn = F.dropout(attn, self.self_attn.dropout, self.training)
        out = torch.zeros(S, H, dh, device=node.device).index_add_(
            0, seg, (attn.to(v.dtype).unsqueeze(-1) * v).float())
        node = node + self.dropout1(self.self_attn.out_proj(out.view(S, d)))
        return node + self._ff_block(self.norm2(node))


def mlp(d_model: int, out_dim: int, *tail: nn.Module) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_model, HIDDEN_MLP), nn.ReLU(), nn.Linear(HIDDEN_MLP, out_dim), *tail)


class NetGraph(nn.Module):
    """Architecture (saved in checkpoints as `arch`): widths and depths, and
      leaf_dropout: in training, each leaf token (with its edges) is dropped with this probability, except the
                    IsDecisionPlayer leaf (decision_row), so no single feature can carry the value
      decision_row: the IsDecisionPlayer leaf's vocab row (set by train.py); its PLAYER is the own player, whose score
                    the value adds and the opponent's subtracts, so the two perspectives are exact negatives
      local_d_model, local_n_heads, local_d_ff: the embeddings' and local layers' widths (default: the global ones)
      registers: learned tokens in the global sequence after CLS, read by no head
      root_first: ROOT runs first in each local pass instead of last, so what reads ROOT gets it updated in that pass
      interleave: local pass, global layer, local pass, global layer, ... (one global layer per pass) instead of all
                  local passes then all global layers; each local pass reads the internal nodes as the last global layer
                  left them. Not with the node cache"""

    def __init__(self, num_embeddings: int = 0, num_edge_labels: int = 0, d_model: int = D_MODEL,
                 n_heads: int = N_HEADS, d_ff: int = D_FF, dropout: float = DROPOUT, n_passes: int = N_PASSES,
                 global_layers: int = GLOBAL_LAYERS, leaf_dropout: float = 0.0, decision_row: int = -1,
                 local_d_model: int = None, local_n_heads: int = None, local_d_ff: int = None, registers: int = 0,
                 root_first: bool = False, interleave: bool = False):
        super().__init__()
        ld, lh, lff = local_d_model or d_model, local_n_heads or n_heads, local_d_ff or d_ff
        self.arch = dict(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout, n_passes=n_passes,
                         global_layers=global_layers, leaf_dropout=leaf_dropout, decision_row=decision_row,
                         local_d_model=ld, local_n_heads=lh, local_d_ff=lff, registers=registers,
                         root_first=root_first, interleave=interleave)
        if interleave and (global_layers != n_passes or ld != d_model):
            raise ValueError("interleave needs one global layer per local pass, and local layers as wide as the global ones")
        self.embedding = nn.Embedding(num_embeddings, ld)                         # leaves
        self.edge_embedding = nn.Embedding(num_edge_labels + 1, ld, padding_idx=0)  # row 0: unknown label
        self.type_embedding = nn.Embedding(len(NodeType), ld)
        self.value_vector = nn.Parameter(EMBED_STD * torch.randn(ld))
        with torch.no_grad():
            for table in (self.embedding, self.edge_embedding, self.type_embedding):
                table.weight.mul_(EMBED_STD)

        self.local_layers = nn.ModuleList(
            nn.ModuleDict({t.name: LocalLayer(ld, lh, lff, dropout) for t in STAGES})
            for _ in range(n_passes))
        self.project = nn.Linear(ld, d_model) if ld != d_model else nn.Identity()

        self.cls = nn.Parameter(torch.randn(d_model))
        self.registers = nn.Parameter(torch.randn(registers, d_model)) if registers else None  # old checkpoints have none
        global_layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                                  batch_first=True, norm_first=True)
        self.global_layers = nn.TransformerEncoder(global_layer, global_layers, norm=nn.LayerNorm(d_model),
                                                   enable_nested_tensor=False)

        self.priority_head = mlp(d_model, 1)
        self.target_head = mlp(d_model, 1)
        self.binary_head = mlp(d_model, 2)
        self.value_head = mlp(d_model, 1)

    def resize_embedding(self, num_embeddings: int, init_rows=None, name: str = "embedding") -> None:
        """Grow an embedding table to `num_embeddings` rows, keeping existing rows unchanged.
        Used when a new generation adds ids to a vocab. `init_rows` supplies the added rows
        (vocab.initial_rows draws each from its id, so an id starts from the same row whatever
        generation first sees it); without it they get nn.Embedding's default init."""
        old = getattr(self, name)
        if num_embeddings == old.num_embeddings:
            return
        if num_embeddings < old.num_embeddings:
            raise ValueError("vocabs are append-only; an embedding table cannot shrink")
        new = nn.Embedding(num_embeddings, old.embedding_dim, padding_idx=old.padding_idx).to(old.weight.device)
        with torch.no_grad():
            new.weight[:old.num_embeddings] = old.weight
            if init_rows is not None:
                added = num_embeddings - old.num_embeddings
                new.weight[old.num_embeddings:] = torch.as_tensor(
                    init_rows, dtype=new.weight.dtype, device=new.weight.device)[:added]
        setattr(self, name, new)

    def plan(self, g: Graphs, cached=None) -> "Plan":
        """The forward pass's index work, which depends only on the graphs' structure. Built where `g` lives;
        the server builds it on the CPU, where its nonzero() and max() calls don't stall the GPU.
        cached: (slot, compute) per node from NodeCache.lookup. The local layers then run only on the nodes
        to compute, store them at their slots, and read every other internal node from its slot."""
        B, N = g.node_offsets.numel() - 1, g.node_type.numel()
        visible = g.node_row >= 0
        if self.training and self.arch["leaf_dropout"]:
            visible &= (torch.rand(N, device=visible.device) >= self.arch["leaf_dropout"]) | (g.node_row == self.arch["decision_row"])
        leaves = visible.nonzero().squeeze(1)

        # leaves outside the vocab have no embedding, so their edges are dropped
        keep = (g.node_type[g.edge_child] != NodeType.LEAF) | visible[g.edge_child]
        child, parent, label = g.edge_child[keep], g.edge_parent[keep], g.edge_label[keep]

        # one stage per type: its nodes, their children, and each child's parent position
        if cached is not None:
            slot, compute = (t.to(g.node_type.device) for t in cached)
        stages = []
        for t in ((NodeType.ROOT,) + STAGES[:-1] if self.arch["root_first"] else STAGES):
            run = g.node_type == t
            if cached is not None:
                fill = (run & ~compute).nonzero().squeeze(1)
                run &= compute
            nodes = run.nonzero().squeeze(1)
            if len(nodes) or cached is not None and len(fill):
                edges = run[parent].nonzero().squeeze(1)
                stage = (t.name, nodes, child[edges], label[edges], torch.searchsorted(nodes, parent[edges]))
                stages.append(stage if cached is None else stage + (slot[nodes], fill, slot[fill]))

        # global tokens: [CLS, registers, internal nodes] per state
        internal = (g.node_type != NodeType.LEAF).nonzero().squeeze(1)
        gi = graph_index(g.node_offsets)[internal]
        counts = torch.bincount(gi, minlength=B)
        first = 1 + self.arch["registers"]
        pos = torch.arange(len(internal), device=gi.device) - (counts.cumsum(0) - counts)[gi] + first
        return Plan(leaves, stages, internal, gi, pos, counts, int(counts.max()) + first)

    def global_sequence(self, h, plan, B, x=None):
        """[CLS, registers, internal nodes] per state, padded to plan.width: CLS and the registers from x if given."""
        first = 1 + self.arch["registers"]
        z = self.project(h[plan.internal])
        if x is None:
            x = z.new_zeros(B, plan.width, z.shape[1])
            x[:, 0] = self.cls
            if self.registers is not None:
                x[:, 1:first] = self.registers
        else:
            x = x.clone()
        x[plan.gi, plan.pos] = z
        return x

    def forward(self, g: Graphs, plan: "Plan" = None, cache: torch.Tensor = None):
        """Returns per-node priority and target scores [N] (-inf at leaves), choose_use logits
        [B, 2] (false, true) and value [B]. `plan`: self.plan(g), built ahead (see plan); computed here if omitted.
        `cache`: NodeCache.table [passes, slots, d], with a plan built from its lookup."""
        if plan is None:
            plan = self.plan(g)
        B, N = g.node_offsets.numel() - 1, g.node_type.numel()

        # initial embeddings: typed nodes their type, leaves their name and numeric value
        value = (g.node_value[plan.leaves].float() / VALUE_SCALE).unsqueeze(1) * self.value_vector
        h = self.type_embedding(g.node_type).index_add(0, plan.leaves, self.embedding(g.node_row[plan.leaves]) + value)

        # local layers: types earlier in STAGES arrive updated in this pass, the rest from the last one.
        # Cached nodes are read from the cache at their own stage, so later stages see them as if computed.
        # Inference writes rows in place; an out-of-place copy rewrites every node, leaves included, at each stage
        inplace = not torch.is_grad_enabled()
        internal, gi, pos = plan.internal, plan.gi, plan.pos
        first = 1 + self.arch["registers"]
        pad = torch.arange(plan.width, device=h.device) >= (plan.counts + first).unsqueeze(1)
        interleave = self.arch["interleave"]
        if interleave and cache is not None:
            raise ValueError("interleave: local outputs depend on the global layers, so they can't be cached")
        x = None
        for p, layers in enumerate(self.local_layers):
            for name, nodes, c, lbl, seg, *fill in plan.stages:
                if len(nodes):
                    out = layers[name](h[nodes], h[c] + self.edge_embedding(lbl), seg)
                    h = h.index_copy_(0, nodes, out) if inplace else h.index_copy(0, nodes, out)
                    if cache is not None:
                        cache[p].index_copy_(0, fill[0], out)
                if cache is not None and len(fill[1]):
                    h = h.index_copy_(0, fill[1], cache[p][fill[2]]) if inplace else h.index_copy(0, fill[1], cache[p][fill[2]])
            if interleave:  # this pass's global layer; CLS and the registers carry over from the last one
                x = self.global_layers.layers[p](self.global_sequence(h, plan, B, x), src_key_padding_mask=pad)
                h = h.index_copy(0, internal, x[gi, pos])

        # global layers: self-attention over [CLS, registers, internal nodes], one padded sequence per state
        if interleave:
            x = self.global_layers.norm(x)
        else:
            x = self.global_layers(self.global_sequence(h, plan, B), src_key_padding_mask=pad)
        cls, z = x[:, 0], x[gi, pos]

        def per_node(head):
            return torch.full((N,), float("-inf"), device=h.device).index_copy(
                0, internal, head(z).squeeze(-1).float())

        # value: the own player's score minus the opponent's
        player = g.node_type[internal] == NodeType.PLAYER
        dec = (g.node_type[g.edge_child] == NodeType.LEAF) & (g.node_row[g.edge_child] == self.arch["decision_row"])
        own = torch.zeros(N, dtype=torch.bool, device=h.device)
        own[g.edge_parent[dec]] = True
        score = self.value_head(z[player]).squeeze(-1).float() * torch.where(own[internal[player]], 1.0, -1.0)
        value = torch.tanh(torch.zeros(B, device=h.device).index_add(0, gi[player], score))
        return per_node(self.priority_head), per_node(self.target_head), self.binary_head(cls), value


def node_policy_loss(scores, states, node_graph, t: Targets):
    """KL from the normalized MCTS visits to a softmax over each state's candidates, for `states` ([B] bool).
    correct: states whose top-scored candidate is one of MCTS's most visited."""
    B = states.shape[0]
    in_states = states[t.cand_graph]
    cand, visits, graph = t.cand_node[in_states], t.cand_visits[in_states], t.cand_graph[in_states]
    s = scores[cand].float()
    lse = segment_logsumexp(s, graph, B)
    p = visits / torch.zeros(B, device=s.device).index_add(0, graph, visits)[graph]
    n = states.sum()
    loss = (torch.xlogy(p, p) - p * (s - lse[graph])).sum() / n.clamp(min=1)
    with torch.no_grad():
        best_s = torch.full((B,), float("-inf"), device=s.device).scatter_reduce(0, graph, s, "amax")
        best_v = torch.zeros(B, device=s.device).scatter_reduce(0, graph, visits, "amax")
        hit = ((s == best_s[graph]) & (visits == best_v[graph])).float()
        correct = (torch.zeros(B, device=s.device).index_add(0, graph, hit) > 0).sum()
    return loss, n, correct


def use_loss(logits, t: Targets, states=None):
    """KL from the normalized CHOOSE_USE visits to the 2-way softmax, over `states` ([B] bool; default all)."""
    states = (t.action_type == ActionType.CHOOSE_USE.value) & (t.use_visits.sum(1) > 0) & (True if states is None else states)
    p = t.use_visits[states]
    p = p / p.sum(1, keepdim=True)
    logq = torch.log_softmax(logits[states].float(), 1)
    n = states.sum()
    loss = (torch.xlogy(p, p) - p * logq).sum() / n.clamp(min=1)
    with torch.no_grad():
        correct = (p.gather(1, logq.argmax(1, keepdim=True)).squeeze(1) == p.max(1).values).sum()
    return loss, n, correct


def is_action(t: Targets, actions) -> torch.Tensor:
    """[B] bool: states whose decision is one of `actions`."""
    return torch.isin(t.action_type, torch.tensor([a.value for a in actions], device=t.action_type.device))


def losses(out, g: Graphs, t: Targets, states=None) -> dict:
    """Per head: (loss, states it covers, states where the top choice matches MCTS's), over `states` ([B] bool;
    default all). Value: MSE over every state. Policy heads: over the states of their decision types that have visits,
    a softmax over the candidates trained toward the normalized visits: priority for PRIORITY_ACTIONS, target for
    CHOOSE_TARGET."""
    priority, target, use_logits, value = out
    node_graph = graph_index(g.node_offsets)
    visited = torch.zeros_like(t.value).index_add(0, t.cand_graph, t.cand_visits) > 0
    if states is not None:
        visited &= states
    v = slice(None) if states is None else states
    return {
        "priority": node_policy_loss(priority, is_action(t, PRIORITY_ACTIONS) & visited, node_graph, t),
        "choose_target": node_policy_loss(target, is_action(t, (ActionType.CHOOSE_TARGET,)) & visited, node_graph, t),
        "choose_use": use_loss(use_logits, t, states),
        "value": (F.mse_loss(value[v].float(), t.value[v]) if t.value[v].numel() else value.new_zeros(()),
                  t.value[v].shape[0], 0),
    }


def accumulate(stats: dict, heads: dict) -> None:
    """Add one batch's per-head (loss, states, correct) to running sums."""
    for name, (loss, n, correct) in heads.items():
        s = stats.setdefault(name, [0.0, 0, 0])
        n = int(n)
        s[0] += float(loss) * n
        s[1] += n
        s[2] += int(correct)


def averages(stats: dict) -> dict:
    """Mean loss per head, over the states each head covered."""
    out = {}
    for name in HEADS:
        total, n, _ = stats.get(name, (0.0, 0, 0))
        out[name] = total / max(n, 1)
    return out


def decision_states(stats: dict) -> int:
    """States that trained a policy head."""
    n = 0
    for name in POLICY_HEADS:
        n += stats.get(name, (0.0, 0, 0))[1]
    return n


def load_model(path):
    if path.endswith('.gz'):
        with gzip.open(path, 'rb') as f:
            return torch.load(f, map_location="cpu")
    return torch.load(path, map_location="cpu")


def load_checkpoint(path):
    """(model, leaf vocab, edge label vocab) from a checkpoint."""
    checkpoint = load_model(path)
    vocab = FeatureVocab.from_state_dict(checkpoint["feature_vocab"])
    edge_vocab = FeatureVocab.from_state_dict(checkpoint["edge_vocab"])
    vocab.require_encoding(GLOBAL_MAX)
    edge_vocab.require_encoding(GLOBAL_MAX)
    model = NetGraph(len(vocab), len(edge_vocab), **checkpoint["arch"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, vocab, edge_vocab
