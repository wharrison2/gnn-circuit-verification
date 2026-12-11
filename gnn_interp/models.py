"""Graph classifier over attribution graphs: one logit per graph (positive class = label 1: an incorrect step in the
arithmetic study, a motivated step in the motivated-reasoning study).

``conv`` options:
    graphconv -- Morris et al. (2019) GraphConv: a separate weight for the node's own state plus a weighted sum over
                 incoming edges. Sum aggregation with the signed attribution weights, no degree normalisation (the
                 main model).
    deepsets  -- node-wise linear layers, no message passing (ablation: does the graph structure matter?).
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GraphConv, global_max_pool, global_mean_pool
from torch_geometric.utils import dropout_edge

from .graph_data import N_TYPES

CONVS = ("graphconv", "deepsets")
READOUTS = ("all", "pool")


class NodeEncoder(nn.Module):
    """Type-specific linear projection of raw features plus type, layer and position embeddings."""

    def __init__(self, type_dims: list[int], hidden: int, n_model_layers: int, max_pos: int):
        """``type_dims``: raw input width per node type; ``n_model_layers``, ``max_pos``: embedding table sizes."""
        super().__init__()
        self.dims = type_dims  # raw input width per node type (``graph_data.type_dims``)
        self.proj = nn.ModuleList(nn.Linear(d, hidden) for d in type_dims)
        self.type_emb = nn.Embedding(N_TYPES, hidden)
        self.layer_emb = nn.Embedding(n_model_layers + 2, hidden)  # embedding, layers, logits
        self.pos_emb = nn.Embedding(max_pos, hidden)  # token position counted back from the last token

    def forward(self, data) -> torch.Tensor:
        """(num_nodes, hidden) initial node states for a (batched) PyG ``Data``."""
        h = data.x.new_zeros(data.num_nodes, self.type_emb.embedding_dim)
        for t, (lin, d) in enumerate(zip(self.proj, self.dims)):
            m = data.node_type == t
            if m.any():
                h[m] = lin(data.x[m, :d])  # each node type has its own input width
        return h + self.type_emb(data.node_type) + self.layer_emb(data.layer_idx) + self.pos_emb(data.pos_idx)


def _make_conv(kind: str, h: int) -> nn.Module:
    """One message-passing layer of width ``h`` (``kind`` in ``CONVS``)."""
    if kind == "graphconv":
        return GraphConv(h, h, aggr="add")
    if kind == "deepsets":
        return nn.Linear(h, h)  # a GraphConv layer without the neighbour term
    raise ValueError(kind)


class GraphClassifier(nn.Module):
    """Encoder -> ``n_conv`` layers -> readout -> LayerNorm -> linear head.

    Each layer: conv -> LayerNorm -> ReLU -> dropout. ``readout`` "all" concatenates the final state of the logit
    node of the token the graph explains (``data.anchor_index``), the mean over nodes and the per-dimension max;
    "pool" uses only mean and max (for graphs without logit nodes: ``graph_data.ablate(d, "drop_logits")``).
    ``virtual_node``: one extra state per graph, added to every node before each conv and updated between convs
    from the mean of the node states (an MLP, residual), so information crosses the graph in one hop.
    """

    def __init__(self, type_dims: list[int], conv: str = "graphconv", hidden: int = 32, n_conv: int = 2,
                 dropout: float = 0.2, edge_dropout: float = 0.1, readout: str = "all",
                 n_model_layers: int = 26, max_pos: int = 64, virtual_node: bool = False):
        """
        Args:
            type_dims: raw input width per node type (``graph_data.type_dims``).
            conv: "graphconv" (the main model) or "deepsets" (no message passing).
            hidden: width of every node state.
            n_conv: number of message-passing layers (2: a feature's state sees its sources' sources).
            dropout: node-state dropout after each layer; edge_dropout: fraction of edges dropped per training step.
            readout: "all" (first-incorrect-token logit node + mean + max) or "pool" (mean + max).
            n_model_layers, max_pos: sizes of the layer and position embedding tables (Gemma 2 2B: 26 layers).
            virtual_node: add a graph-level state (ablation).
        """
        super().__init__()
        assert conv in CONVS and readout in READOUTS, (conv, readout)
        assert not (virtual_node and n_conv < 2), "a virtual node needs n_conv >= 2 to pass anything on"
        self.kind, self.readout, self.edge_dropout = conv, readout, edge_dropout
        self.encoder = NodeEncoder(type_dims, hidden, n_model_layers, max_pos)
        self.convs = nn.ModuleList(_make_conv(conv, hidden) for _ in range(n_conv))
        self.post = nn.ModuleList(nn.Sequential(nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
                                  for _ in range(n_conv))
        self.vn_init = nn.Parameter(torch.zeros(hidden)) if virtual_node else None
        self.vn_mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU()) for _ in range(n_conv - 1)
        ) if virtual_node else None
        out = hidden * {"all": 3, "pool": 2}[readout]
        self.head = nn.Sequential(nn.LayerNorm(out), nn.Linear(out, 1))

    def _conv(self, conv, h, ei, w):
        """Apply one layer: DeepSets ignores the edges."""
        return conv(h) if self.kind == "deepsets" else conv(h, ei, w)  # GraphConv: signed, weighted sum over in-edges

    def forward(self, data) -> torch.Tensor:
        """One logit per graph in the batch: encode nodes, pass messages along attribution edges, read out."""
        h = self.encoder(data)
        ei, w = data.edge_index.long(), data.edge_weight  # bundles keep int32 indices (``hint_graphs.unpack``)
        if self.training and self.edge_dropout > 0:  # edge dropout (Rong et al. 2020), training only
            ei, keep = dropout_edge(ei, p=self.edge_dropout)
            w = w[keep]
        batch = data.batch if data.batch is not None else h.new_zeros(h.shape[0], dtype=torch.long)
        vn = None if self.vn_init is None else self.vn_init.expand(data.anchor_index.numel(), -1)  # one per graph
        for i, (conv, post) in enumerate(zip(self.convs, self.post)):
            if vn is not None:
                h = h + vn[batch]
            h = post(self._conv(conv, h, ei, w))
            if vn is not None and i < len(self.convs) - 1:
                vn = vn + self.vn_mlps[i](global_mean_pool(h, batch, size=vn.shape[0]))

        pooled = [global_mean_pool(h, batch), global_max_pool(h, batch)]  # whole-graph summary, strongest signal
        if self.readout == "all":
            pooled.insert(0, h[data.anchor_index])  # the logit node of the token the graph explains
        return self.head(torch.cat(pooled, -1)).squeeze(-1)  # a logit; its sigmoid is P(label 1)
