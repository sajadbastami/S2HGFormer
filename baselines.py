# baselines.py
"""
Unified, Fair, Pure-PyTorch Implementations of 9 Q1 Benchmark Baselines:
  1. GCN         (Kipf & Welling, ICLR 2017)
  2. GAT         (Velickovic et al., ICLR 2018)
  3. ML-GCN      (Chen et al., CVPR 2019 - adapted for multi-label graph nodes)
  4. R-GCN       (Schlichtkrull et al., ESWC 2018)
  5. HAN         (Wang et al., WWW 2019 - meta-path node + semantic attention)
  6. Simple-HGN  (Lv et al., KDD 2021 - edge-type attention + residual + L2 norm)
  7. HGT         (Hu et al., WWW 2020 - type-specific QKV & relation attention)
  8. HINormer    (Mao et al., WWW 2023 - local hetero encoder + global relation attention)
  9. SGFormer    (Wu et al., NeurIPS 2023 / TPAMI 2026 - O(N) linear global attn + GNN)

All models share the exact same TypeAlignedInput projection so every baseline
ingests heterogeneous feature dimensions (IMDB, Yelp, etc.) fairly.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# SHARED GRAPH & SPARSE UTILITIES (O(|E|) MEMORY SAFE)
# ============================================================================
def build_norm_adj_sparse(
    num_nodes: int,
    edge_index: np.ndarray,
    add_self_loops: bool = True,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    src, dst = edge_index[0], edge_index[1]
    if add_self_loops:
        self_idx = np.arange(num_nodes, dtype=np.int64)
        src = np.concatenate([src, self_idx])
        dst = np.concatenate([dst, self_idx])

    adj = sp.csr_matrix(
        (np.ones(len(src), dtype=np.float32), (src, dst)),
        shape=(num_nodes, num_nodes),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    adj_norm = sp.diags(inv_sqrt).dot(adj).dot(sp.diags(inv_sqrt)).tocoo()

    idx = torch.tensor(np.vstack([adj_norm.row, adj_norm.col]), dtype=torch.long)
    val = torch.tensor(adj_norm.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, (num_nodes, num_nodes), device=device).coalesce()


def scipy_to_torch_norm_sparse(
    mat: sp.csr_matrix, device: torch.device
) -> torch.Tensor:
    n = mat.shape[0]
    m = mat.copy().tocsr()
    m = m + m.T
    m.setdiag(1.0)
    m.eliminate_zeros()
    deg = np.asarray(m.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    m_norm = sp.diags(inv_sqrt).dot(m).dot(sp.diags(inv_sqrt)).tocoo()
    idx = torch.tensor(np.vstack([m_norm.row, m_norm.col]), dtype=torch.long)
    val = torch.tensor(m_norm.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, (n, n), device=device).coalesce()


def edge_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Numerically stable, PyTorch-version-agnostic edge softmax grouped by dst node.
    scores: [E, H], dst: [E]
    """
    try:
        max_per_node = torch.full(
            (num_nodes, scores.size(1)), -1e9, device=scores.device, dtype=scores.dtype
        )
        max_per_node.scatter_reduce_(
            0, dst.unsqueeze(1).expand_as(scores), scores, reduce="amax", include_self=True
        )
        shifted = (scores - max_per_node[dst]).clamp(-15.0, 0.0)
    except Exception:
        shifted = scores.clamp(-10.0, 10.0)

    exp_s = torch.exp(shifted)
    denom = torch.zeros(
        (num_nodes, scores.size(1)), device=scores.device, dtype=scores.dtype
    )
    denom.index_add_(0, dst, exp_s)
    return exp_s / (denom[dst] + 1e-12)


def sparse_multihead_aggregate(
    edge_index: torch.Tensor,
    alpha: torch.Tensor,
    v_heads: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """
    Memory-safe O(|E|) multi-head message aggregation using sparse matmul per head.
    edge_index: [2, E] (row=src, col=dst -> message flows src -> dst)
    alpha:      [E, H]
    v_heads:    [N, H, d_k]
    Returns:    [N, H * d_k]
    """
    num_heads = alpha.size(1)
    # Transpose (dst, src) so sp_mat @ V aggregates src into dst
    idx_ds = torch.stack([edge_index[1], edge_index[0]], dim=0)
    outs = []
    for h in range(num_heads):
        sp_a = torch.sparse_coo_tensor(idx_ds, alpha[:, h], (num_nodes, num_nodes))
        outs.append(torch.sparse.mm(sp_a, v_heads[:, h, :]))
    return torch.cat(outs, dim=-1)


class TypeAlignedInput(nn.Module):
    """Maps heterogeneous node features of varying dimensions into a shared d-dim space."""

    def __init__(self, type_in_dims: List[int], hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.type_in_dims = type_in_dims
        self.projs = nn.ModuleList([nn.Linear(d_t, hidden_dim) for d_t in type_in_dims])
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, node_types: torch.Tensor) -> torch.Tensor:
        h = torch.zeros(
            (x.size(0), self.norm.normalized_shape[0]), device=x.device, dtype=x.dtype
        )
        for t, d_t in enumerate(self.type_in_dims):
            mask = node_types == t
            if mask.any():
                h[mask] = self.projs[t](x[mask, :d_t])
        return self.dropout(F.gelu(self.norm(h)))


# ============================================================================
# 1. GCN (Also supports arbitrary depth K for Depth Scalability study)
# ============================================================================
class GCNBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_classes: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.convs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(g["x"], g["node_types"])
        adj = g["adj_norm"]
        for conv in self.convs:
            h = torch.sparse.mm(adj, h)
            h = self.dropout(F.relu(conv(h)))
        z_t = h[: g["num_targets"]]
        return self.cls(z_t), z_t


# ============================================================================
# 2. GAT (Also supports arbitrary depth K & genuine t-SNE extraction)
# ============================================================================
class GATLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        wh = self.lin(h).view(n, self.num_heads, self.head_dim)
        s_src = (wh * self.att_src).sum(dim=-1)  # [N, H]
        s_dst = (wh * self.att_dst).sum(dim=-1)  # [N, H]
        e = F.leaky_relu(s_src[edge_index[0]] + s_dst[edge_index[1]], negative_slope=0.2)
        alpha = self.dropout(edge_softmax(e, edge_index[1], n))
        return sparse_multihead_aggregate(edge_index, alpha, wh, n)


class GATBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_classes: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.layers = nn.ModuleList(
            [GATLayer(hidden_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(g["x"], g["node_types"])
        ei = g["edge_index_sl"]
        for layer in self.layers:
            h = self.dropout(F.elu(layer(h, ei)))
        z_t = h[: g["num_targets"]]
        return self.cls(z_t), z_t


# ============================================================================
# 3. ML-GCN (Multi-Label Graph Baseline: Node GCN + PPMI Label-Graph GCN)
# ============================================================================
class MLGCNBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.node_gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.node_gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.node_ln = nn.LayerNorm(hidden_dim)

        # Label-graph GCN (Chen et al., CVPR 2019)
        self.label_init = nn.Parameter(torch.empty(num_classes, hidden_dim))
        nn.init.xavier_uniform_(self.label_init)
        self.lbl_gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.lbl_gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.dropout = nn.Dropout(dropout)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(g["x"], g["node_types"])
        adj = g["adj_norm"]
        h = self.dropout(F.relu(self.node_gcn1(torch.sparse.mm(adj, h))))
        h = self.node_ln(F.relu(self.node_gcn2(torch.sparse.mm(adj, h))) + h)
        z_t = h[: g["num_targets"]]

        m_hat = g["ppmi_adj"]
        w_l = F.leaky_relu(self.lbl_gcn1(torch.matmul(m_hat, self.label_init)), 0.2)
        w_l = self.lbl_gcn2(torch.matmul(m_hat, self.dropout(w_l)))
        logits = torch.matmul(z_t, w_l.T) / math.sqrt(z_t.size(-1)) + self.bias
        return logits, z_t


# ============================================================================
# 4. R-GCN (Relation-Specific Graph Convolutional Network)
# ============================================================================
class RGCNBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_relations: int,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.rel_w1 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)])
        self.self_w1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)

        self.rel_w2 = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)])
        self.self_w2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(g["x"], g["node_types"])
        rel_adjs = g["rel_adjs"]

        out1 = self.self_w1(h)
        for r, adj_r in enumerate(rel_adjs):
            if adj_r is not None:
                out1 = out1 + torch.sparse.mm(adj_r, self.rel_w1[r](h))
        h = self.dropout(F.gelu(self.ln1(out1)))

        out2 = self.self_w2(h)
        for r, adj_r in enumerate(rel_adjs):
            if adj_r is not None:
                out2 = out2 + torch.sparse.mm(adj_r, self.rel_w2[r](h))
        h = self.dropout(F.gelu(self.ln2(out2)))

        z_t = h[: g["num_targets"]]
        return self.cls(z_t), z_t


# ============================================================================
# 5. HAN (Heterogeneous Graph Attention Network over Meta-Path Adjacencies)
# ============================================================================
class HANBaseline(nn.Module):
    def __init__(
        self,
        target_in_dim: int,
        num_metapaths: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_metapaths = num_metapaths
        self.in_lin = nn.Sequential(
            nn.Linear(target_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mp_gat1 = nn.ModuleList(
            [GATLayer(hidden_dim, num_heads, dropout) for _ in range(num_metapaths)]
        )
        self.mp_gat2 = nn.ModuleList(
            [GATLayer(hidden_dim, num_heads, dropout) for _ in range(num_metapaths)]
        )
        self.sem_fc = nn.Linear(hidden_dim, hidden_dim // 2)
        self.sem_q = nn.Linear(hidden_dim // 2, 1, bias=False)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        x_t = g["x"][: g["num_targets"], : g["type_in_dims"][0]]
        h0 = self.in_lin(x_t)
        mp_eis = g["global_mp_edge_indices"]

        sem_embs = []
        sem_scores = []
        for m in range(self.num_metapaths):
            hm = self.dropout(F.elu(self.mp_gat1[m](h0, mp_eis[m])))
            hm = F.elu(self.mp_gat2[m](hm, mp_eis[m])) + h0
            sem_embs.append(hm)
            sem_scores.append(self.sem_q(torch.tanh(self.sem_fc(hm))).mean(dim=0))

        beta = F.softmax(torch.stack(sem_scores, dim=0), dim=0)  # [M, 1]
        z_t = sum(beta[m] * sem_embs[m] for m in range(self.num_metapaths))
        z_t = self.out_ln(z_t)
        return self.cls(z_t), z_t


# ============================================================================
# 6. Simple-HGN (Edge-Type Attention + Residual Attention + L2 Norm)
# ============================================================================
class SimpleHGNLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_relations: int,
        num_heads: int = 4,
        edge_dim: int = 32,
        dropout: float = 0.2,
        beta_res: float = 0.05,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.beta_res = beta_res

        self.lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rel_emb = nn.Embedding(num_relations + 1, edge_dim)
        self.rel_lin = nn.Linear(edge_dim, num_heads * self.head_dim, bias=False)

        self.att_l = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.att_r = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.att_e = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.att_l)
        nn.init.xavier_uniform_(self.att_r)
        nn.init.xavier_uniform_(self.att_e)

        self.res_fc = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        prev_alpha: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = h.size(0)
        wh = self.lin(h).view(n, self.num_heads, self.head_dim)
        re = self.rel_lin(self.rel_emb(edge_type)).view(-1, self.num_heads, self.head_dim)

        s_l = (wh * self.att_l).sum(dim=-1)
        s_r = (wh * self.att_r).sum(dim=-1)
        s_e = (re * self.att_e).sum(dim=-1)

        e = F.leaky_relu(s_l[edge_index[0]] + s_r[edge_index[1]] + s_e, 0.2)
        alpha = edge_softmax(e, edge_index[1], n)
        if prev_alpha is not None:
            alpha = (1.0 - self.beta_res) * alpha + self.beta_res * prev_alpha
        out = sparse_multihead_aggregate(edge_index, self.dropout(alpha), wh, n)
        out = out + self.res_fc(h)
        return out, alpha


class SimpleHGNBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_relations: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.layer1 = SimpleHGNLayer(hidden_dim, num_relations, num_heads, 32, dropout)
        self.layer2 = SimpleHGNLayer(hidden_dim, num_relations, num_heads, 32, dropout)
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(g["x"], g["node_types"])
        ei, et = g["edge_index_sl"], g["edge_type_sl"]
        h, alpha = self.layer1(h, ei, et, None)
        h = self.dropout(F.elu(h))
        h, _ = self.layer2(h, ei, et, alpha)
        z_t = F.normalize(h[: g["num_targets"]], p=2, dim=-1)
        return self.cls(z_t), z_t


# ============================================================================
# 7. HGT (Heterogeneous Graph Transformer - Hu et al., WWW 2020)
# ============================================================================
class HGTLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_node_types: int,
        num_relations: int,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_node_types = num_node_types
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.k_lin = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.q_lin = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.v_lin = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.a_lin = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.skip = nn.Parameter(torch.ones(num_node_types))

        # Per-relation per-head diagonal scaling (memory-safe & faithful to HGT)
        self.rel_att = nn.Parameter(torch.ones(num_relations + 1, num_heads, self.head_dim))
        self.rel_pri = nn.Parameter(torch.ones(num_relations + 1, num_heads))
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        node_types: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        n = h.size(0)
        q = torch.zeros_like(h)
        k = torch.zeros_like(h)
        v = torch.zeros_like(h)
        for t in range(self.num_node_types):
            m = node_types == t
            if m.any():
                q[m] = self.q_lin[t](h[m])
                k[m] = self.k_lin[t](h[m])
                v[m] = self.v_lin[t](h[m])

        q = q.view(n, self.num_heads, self.head_dim)
        k = k.view(n, self.num_heads, self.head_dim)
        v = v.view(n, self.num_heads, self.head_dim)

        # Compute edge attention per relation type to avoid huge edge tensors
        src, dst = edge_index[0], edge_index[1]
        scores = torch.zeros((edge_index.size(1), self.num_heads), device=h.device, dtype=h.dtype)
        for r in edge_type.unique().tolist():
            r_mask = edge_type == r
            e_s, e_d = src[r_mask], dst[r_mask]
            k_r = k[e_s] * self.rel_att[r].unsqueeze(0)
            s_r = (q[e_d] * k_r).sum(dim=-1) * self.rel_pri[r].unsqueeze(0) / math.sqrt(self.head_dim)
            scores[r_mask] = s_r

        alpha = self.dropout(edge_softmax(scores, dst, n))
        agg = sparse_multihead_aggregate(edge_index, alpha, v, n)

        out = torch.zeros_like(h)
        for t in range(self.num_node_types):
            m = node_types == t
            if m.any():
                g_t = torch.sigmoid(self.skip[t])
                out[m] = g_t * self.dropout(F.gelu(self.a_lin[t](agg[m]))) + (1.0 - g_t) * h[m]
        return self.norm(out)


class HGTBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_relations: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.l1 = HGTLayer(hidden_dim, len(type_in_dims), num_relations, num_heads, dropout)
        self.l2 = HGTLayer(hidden_dim, len(type_in_dims), num_relations, num_heads, dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(g["x"], g["node_types"])
        h = self.l1(h, g["node_types"], g["edge_index_sl"], g["edge_type_sl"])
        h = self.l2(h, g["node_types"], g["edge_index_sl"], g["edge_type_sl"])
        z_t = h[: g["num_targets"]]
        return self.cls(z_t), z_t


# ============================================================================
# 8. HINormer (Local Hetero Structure Encoder + Global Relation-Aware Attention)
# ============================================================================
class HINormerBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_relations: int,
        num_classes: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Local heterogeneous relation-aware encoder
        self.rel_w = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)])
        self.local_norm = nn.LayerNorm(hidden_dim)

        # Global type-token attention (scalable linear-kernel attention)
        self.type_tokens = nn.Embedding(len(type_in_dims), hidden_dim)
        self.q_lin = nn.Linear(hidden_dim, hidden_dim)
        self.k_lin = nn.Linear(hidden_dim, hidden_dim)
        self.v_lin = nn.Linear(hidden_dim, hidden_dim)
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.in_proj(g["x"], g["node_types"])
        # Local multi-relation aggregation
        h_loc = h0
        for r, adj_r in enumerate(g["rel_adjs"]):
            if adj_r is not None:
                h_loc = h_loc + torch.sparse.mm(adj_r, self.rel_w[r](h0))
        h = self.local_norm(F.gelu(h_loc) + self.type_tokens(g["node_types"]))

        # Linear-complexity global attention over target nodes
        h_t = h[: g["num_targets"]]
        n_t = h_t.size(0)
        q = F.elu(self.q_lin(h_t)).view(n_t, self.num_heads, self.head_dim) + 1.0
        k = F.elu(self.k_lin(h_t)).view(n_t, self.num_heads, self.head_dim) + 1.0
        v = self.v_lin(h_t).view(n_t, self.num_heads, self.head_dim)

        kv = torch.einsum("nhd,nhm->hdm", k, v)
        z = torch.einsum("nhd,hdm->nhm", q, kv)
        k_sum = k.sum(dim=0)
        denom = torch.einsum("nhd,hd->nh", q, k_sum).unsqueeze(-1).clamp(min=1e-6)
        attn_out = (z / denom).reshape(n_t, -1)

        h_t = self.norm1(h_t + self.dropout(self.out_lin(attn_out)))
        z_t = self.norm2(h_t + self.dropout(self.ffn(h_t)))
        return self.cls(z_t), z_t


# ============================================================================
# 9. SGFormer (Wu et al., NeurIPS 2023 / TPAMI 2026 - O(N) Global Attn + GNN)
# ============================================================================
class SGFormerBaseline(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_classes: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        alpha_fuse: float = 0.5,
    ):
        super().__init__()
        self.in_proj = TypeAlignedInput(type_in_dims, hidden_dim, dropout)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.alpha_fuse = alpha_fuse

        # Exact O(N) linear global attention (Frobenius-normalized Q, K)
        self.q_lin = nn.Linear(hidden_dim, hidden_dim)
        self.k_lin = nn.Linear(hidden_dim, hidden_dim)
        self.v_lin = nn.Linear(hidden_dim, hidden_dim)
        self.attn_ln = nn.LayerNorm(hidden_dim)

        # Residual GNN branch (supports depth K for depth study)
        self.gnn_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.gnn_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden_dim, num_classes)

    def _linear_global_attn(self, h: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        q = F.normalize(self.q_lin(h).view(n, self.num_heads, self.head_dim), p=2, dim=-1)
        k = F.normalize(self.k_lin(h).view(n, self.num_heads, self.head_dim), p=2, dim=-1)
        v = self.v_lin(h).view(n, self.num_heads, self.head_dim)

        # Exact SGFormer associative attention: (V + Q (K^T V)) / (1 + Q (K^T 1))
        kvs = torch.einsum("nhd,nhm->hdm", k, v)
        num = torch.einsum("nhd,hdm->nhm", q, kvs) + v
        k_sum = k.sum(dim=0)  # [H, D]
        den = (torch.einsum("nhd,hd->nh", q, k_sum) + 1.0).unsqueeze(-1).clamp(min=1e-6)
        out = (num / den).reshape(n, -1)
        return self.attn_ln(h + self.dropout(out))

    def forward(self, g: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.in_proj(g["x"], g["node_types"])

        # Branch 1: Global linear attention on targets
        z_attn = self._linear_global_attn(h0[: g["num_targets"]])

        # Branch 2: Multi-layer GNN
        h = h0
        adj = g["adj_norm"]
        for conv, ln in zip(self.gnn_layers, self.gnn_norms):
            h_prop = torch.sparse.mm(adj, h)
            h = ln(h + self.dropout(F.relu(conv(h_prop))))
        z_gnn = h[: g["num_targets"]]

        z_t = self.alpha_fuse * z_attn + (1.0 - self.alpha_fuse) * z_gnn
        return self.cls(z_t), z_t


# ============================================================================
# GRAPH TENSOR PACKAGING HELPER FOR BASELINES
# ============================================================================
def prepare_baseline_graph(
    bundle: Dict, ppmi_adj: torch.Tensor, device: torch.device
) -> Dict:
    num_nodes = bundle["num_nodes"]
    num_targets = bundle["num_targets"]
    ei = bundle["edge_index_global"]
    et = bundle["edge_type_global"]
    num_rel = int(et.max()) + 1

    # Add self-loops for GAT / Simple-HGN / HGT
    self_idx = np.arange(num_nodes, dtype=np.int64)
    ei_sl = np.concatenate([ei, np.vstack([self_idx, self_idx])], axis=1)
    et_sl = np.concatenate([et, np.full(num_nodes, num_rel, dtype=np.int64)])

    adj_norm = build_norm_adj_sparse(num_nodes, ei, add_self_loops=True, device=device)

    rel_adjs = []
    for r in range(num_rel):
        r_mask = et == r
        if r_mask.any():
            rel_adjs.append(
                build_norm_adj_sparse(num_nodes, ei[:, r_mask], add_self_loops=False, device=device)
            )
        else:
            rel_adjs.append(None)

    global_mp_eis = []
    for mp_sp in bundle["global_mp_adjs"]:
        m = mp_sp.copy().tocsr()
        m = m + m.T
        m.setdiag(1.0)
        m_coo = m.tocoo()
        global_mp_eis.append(
            torch.tensor(np.vstack([m_coo.row, m_coo.col]), dtype=torch.long, device=device)
        )

    return {
        "x": torch.tensor(bundle["x_global"], dtype=torch.float32, device=device),
        "node_types": torch.tensor(bundle["node_types_global"], dtype=torch.long, device=device),
        "type_in_dims": bundle["type_in_dims"],
        "num_nodes": num_nodes,
        "num_targets": num_targets,
        "num_relations": num_rel,
        "adj_norm": adj_norm,
        "rel_adjs": rel_adjs,
        "edge_index_sl": torch.tensor(ei_sl, dtype=torch.long, device=device),
        "edge_type_sl": torch.tensor(et_sl, dtype=torch.long, device=device),
        "global_mp_edge_indices": global_mp_eis,
        "ppmi_adj": ppmi_adj.to(device),
    }


def build_baseline_model(
    model_name: str,
    bundle: Dict,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
) -> nn.Module:
    t_dims = bundle["type_in_dims"]
    c = bundle["num_classes"]
    num_rel = int(bundle["edge_type_global"].max()) + 1
    m_cnt = len(bundle["metapath_names"])

    if model_name == "GCN":
        return GCNBaseline(t_dims, c, hidden_dim, num_layers=num_layers, dropout=dropout)
    if model_name == "GAT":
        return GATBaseline(t_dims, c, hidden_dim, num_layers=num_layers, num_heads=4, dropout=dropout)
    if model_name == "ML-GCN":
        return MLGCNBaseline(t_dims, c, hidden_dim, dropout=dropout)
    if model_name == "R-GCN":
        return RGCNBaseline(t_dims, num_rel, c, hidden_dim, dropout=dropout)
    if model_name == "HAN":
        return HANBaseline(t_dims[0], m_cnt, c, hidden_dim, num_heads=4, dropout=dropout)
    if model_name == "Simple-HGN":
        return SimpleHGNBaseline(t_dims, num_rel, c, hidden_dim, num_heads=4, dropout=dropout)
    if model_name == "HGT":
        return HGTBaseline(t_dims, num_rel, c, hidden_dim, num_heads=4, dropout=dropout)
    if model_name == "HINormer":
        return HINormerBaseline(t_dims, num_rel, c, hidden_dim, num_heads=4, dropout=dropout)
    if model_name == "SGFormer":
        return SGFormerBaseline(t_dims, c, hidden_dim, num_layers=num_layers, num_heads=4, dropout=dropout)
    raise ValueError(f"Unknown baseline: {model_name}")