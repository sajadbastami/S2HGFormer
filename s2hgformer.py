# s2hgformer.py
"""
Unified End-to-End S2HGFormer Architecture (Q1 Publication Release - Final v7)
Phases:
  1. Hub-Attenuated Heterogeneous PPR Subgraph Extraction
  2. Target-Adaptive Meta-Path Weighting + Type-Pure Shared-Projection Boundary Context Tokens
  3. Compact Pre-LN Dual-Branch Type-Modulated Subgraph Transformer (LayerScale, BF16-Safe, K<=24)
  4. Calibrated Residual PPMI Label-GNN with Prior-Free Propagation & Regularized Dynamic Gating
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# PHASE 1 & 2 UTILITIES: PPR, LOCAL ADJACENCY & TYPE-PURE BOUNDARY TOKENS
# ============================================================================
def build_hub_attenuated_transition(
    num_nodes: int,
    edge_index: np.ndarray,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    src, dst = edge_index[0], edge_index[1]
    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    adj_bin = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(num_nodes, num_nodes),
    )
    adj_bin.sum_duplicates()
    adj_bin.data[:] = 1.0
    adj_bin.setdiag(0.0)
    adj_bin.eliminate_zeros()

    deg = np.asarray(adj_bin.sum(axis=1)).ravel().astype(np.float32)
    inv_log_deg = 1.0 / np.log1p(np.maximum(deg, 1.0))
    d_damp = sp.diags(inv_log_deg)
    adj_tilde = d_damp.dot(adj_bin).dot(d_damp).tocsr()

    row_sum = np.asarray(adj_tilde.sum(axis=1)).ravel()
    inv_row = np.zeros_like(row_sum, dtype=np.float32)
    mask = row_sum > 0
    inv_row[mask] = 1.0 / row_sum[mask]
    p_trans = sp.diags(inv_row).dot(adj_tilde).tocsr()
    return p_trans, deg


def extract_ppr_subgraphs(
    num_nodes: int,
    edge_index: np.ndarray,
    target_global_ids: np.ndarray,
    budget_b: int = 32,
    damping: float = 0.85,
    num_steps: int = 5,
    sampling_mode: str = "ppr",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p_trans, deg = build_hub_attenuated_transition(num_nodes, edge_index)
    p_trans_t = p_trans.T.tocsr()

    n_t = len(target_global_ids)
    sub_nodes = np.zeros((n_t, budget_b), dtype=np.int64)
    pad_mask = np.zeros((n_t, budget_b), dtype=bool)
    ppr_vals = np.zeros((n_t, budget_b), dtype=np.float32)
    log_degs = np.zeros((n_t, budget_b), dtype=np.float32)

    rng = np.random.default_rng(seed)

    if sampling_mode == "random":
        adj_csr = p_trans.tocsr()
        for idx, t_id in enumerate(target_global_ids):
            nbrs_1 = adj_csr.indices[adj_csr.indptr[t_id] : adj_csr.indptr[t_id + 1]]
            cand = set(nbrs_1.tolist())
            if len(cand) < budget_b - 1:
                for u in nbrs_1[:20]:
                    nbrs_2 = adj_csr.indices[adj_csr.indptr[u] : adj_csr.indptr[u + 1]]
                    cand.update(nbrs_2.tolist())
            cand.discard(int(t_id))
            cand_arr = np.array(list(cand), dtype=np.int64)
            if len(cand_arr) > budget_b - 1:
                chosen = rng.choice(cand_arr, size=budget_b - 1, replace=False)
            else:
                chosen = cand_arr
            nodes = np.concatenate([[t_id], chosen])
            k = len(nodes)
            sub_nodes[idx, :k] = nodes
            pad_mask[idx, :k] = True
            ppr_vals[idx, 0] = 1.0
            log_degs[idx, :k] = np.log1p(deg[nodes])
        return sub_nodes, pad_mask, ppr_vals, log_degs

    batch_sz = 256
    for start in range(0, n_t, batch_sz):
        end = min(start + batch_sz, n_t)
        b_targets = target_global_ids[start:end]
        b_len = len(b_targets)

        e_mat = sp.csr_matrix(
            (np.ones(b_len, dtype=np.float32), (b_targets, np.arange(b_len))),
            shape=(num_nodes, b_len),
        )
        pi = e_mat.copy()
        for _ in range(num_steps):
            pi = (1.0 - damping) * e_mat + damping * p_trans_t.dot(pi)

        pi_csc = pi.tocsc()
        for local_i in range(b_len):
            g_idx = start + local_i
            t_id = int(b_targets[local_i])
            c_start, c_end = pi_csc.indptr[local_i], pi_csc.indptr[local_i + 1]
            nz_nodes = pi_csc.indices[c_start:c_end]
            nz_scores = pi_csc.data[c_start:c_end]

            other_mask = nz_nodes != t_id
            other_nodes = nz_nodes[other_mask]
            other_scores = nz_scores[other_mask]

            if len(other_nodes) > budget_b - 1:
                top_k = np.argpartition(-other_scores, budget_b - 1)[: budget_b - 1]
                top_k = top_k[np.argsort(-other_scores[top_k])]
                sel_nodes = other_nodes[top_k]
                sel_scores = other_scores[top_k]
            else:
                order = np.argsort(-other_scores)
                sel_nodes = other_nodes[order]
                sel_scores = other_scores[order]

            t_score = float(pi_csc[t_id, local_i])
            nodes = np.concatenate([[t_id], sel_nodes])
            scores = np.concatenate([[t_score], sel_scores])
            k = len(nodes)

            sub_nodes[g_idx, :k] = nodes
            pad_mask[g_idx, :k] = True
            ppr_vals[g_idx, :k] = scores
            log_degs[g_idx, :k] = np.log1p(deg[nodes])

    return sub_nodes, pad_mask, ppr_vals, log_degs


def extract_local_physical_adj(
    num_nodes: int,
    edge_index: np.ndarray,
    sub_nodes: np.ndarray,
    pad_mask: np.ndarray,
) -> np.ndarray:
    p_trans, _ = build_hub_attenuated_transition(num_nodes, edge_index)
    adj_sym = (p_trans + p_trans.T).tocsr()

    n_t, b_sz = sub_nodes.shape
    phys_adj = np.zeros((n_t, 1, b_sz, b_sz), dtype=np.float32)

    for i in range(n_t):
        k = int(pad_mask[i].sum())
        nodes = sub_nodes[i, :k]
        a_loc = adj_sym[nodes][:, nodes].toarray().astype(np.float32)
        row_s = a_loc.sum(axis=1, keepdims=True)
        a_loc = np.where(row_s > 1e-8, a_loc / np.maximum(row_s, 1e-8), 0.0)
        a_loc = a_loc + np.eye(k, dtype=np.float32)
        a_loc = a_loc / a_loc.sum(axis=1, keepdims=True)
        phys_adj[i, 0, :k, :k] = a_loc

    return phys_adj


def extract_typed_boundary_tokens(bundle: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Offline, zero-label-leakage, Type-Pure Boundary Context Tokens:
      - 1-hop relation- & destination-type-pure neighbor summaries (sym-normalized)
      - 2-hop canonical meta-path neighbor summaries (pure target type 0)
      - 2-hop target-to-target diffused context (pure target type 0)
    Returns:
      ctx_feats: [N_t, C_ctx, max_d] float32
      ctx_types: [C_ctx] int64 (true node type ID of each context token)
    """
    n_nodes = bundle["num_nodes"]
    n_t = bundle["num_targets"]
    x_global = bundle["x_global"]
    ntypes = bundle["node_types_global"]
    type_in_dims = bundle["type_in_dims"]
    max_d = x_global.shape[1]
    ei = bundle["edge_index_global"]
    et = bundle["edge_type_global"]
    num_rel = int(et.max()) + 1
    num_types = len(type_in_dims)

    tokens: List[np.ndarray] = []
    token_types: List[int] = []

    def _sym_agg(mat: sp.csr_matrix, x_mat: np.ndarray, d_valid: int) -> np.ndarray:
        rsum = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
        csum = np.asarray(mat.sum(axis=0)).ravel().astype(np.float32)
        r_inv = np.where(rsum > 1e-8, np.power(np.maximum(rsum, 1e-8), -0.5), 0.0)
        c_inv = np.where(csum > 1e-8, np.power(np.maximum(csum, 1e-8), -0.5), 0.0)
        m_norm = sp.diags(r_inv).dot(mat).dot(sp.diags(c_inv))
        agg_sub = m_norm.dot(x_mat[:, :d_valid]).astype(np.float32)
        norms = np.linalg.norm(agg_sub, axis=1, keepdims=True)
        agg_sub = np.where(norms > 1e-8, agg_sub / np.maximum(norms, 1e-8), 0.0)
        out = np.zeros((mat.shape[0], max_d), dtype=np.float32)
        out[:, :d_valid] = agg_sub
        return out

    # 1. Relation- & destination-type-pure 1-hop context tokens
    for r in range(num_rel):
        for dt in range(num_types):
            mask_rt = (et == r) & (ei[0] < n_t) & (ntypes[ei[1]] == dt)
            if mask_rt.any():
                src_r = ei[0, mask_rt]
                dst_r = ei[1, mask_rt]
                a_rt = sp.csr_matrix(
                    (np.ones(len(src_r), dtype=np.float32), (src_r, dst_r)),
                    shape=(n_t, n_nodes),
                )
                a_rt.sum_duplicates()
                tokens.append(_sym_agg(a_rt, x_global, type_in_dims[dt]))
                token_types.append(dt)

    # 2. Canonical 2-hop meta-path neighbor summaries (pure target type 0)
    x_t = x_global[:n_t]
    d_0 = type_in_dims[0]
    for mp_sp in bundle["global_mp_adjs"]:
        m = mp_sp.copy().tocsr()
        m = m + m.T
        m.setdiag(0.0)
        m.eliminate_zeros()
        if m.nnz > 0:
            tokens.append(_sym_agg(m, x_t, d_0))
            token_types.append(0)

    # 3. 2-hop target-to-target hub-attenuated diffusion (pure target type 0)
    p_trans, _ = build_hub_attenuated_transition(n_nodes, ei)
    p_to_t = p_trans[:, :n_t]
    p2_t = p_trans[:n_t].dot(p_to_t).tocsr()
    p2_t.setdiag(0.0)
    p2_t.eliminate_zeros()
    if p2_t.nnz > 0:
        tokens.append(_sym_agg(p2_t, x_t, d_0))
        token_types.append(0)

    if not tokens:
        tokens.append(x_t.copy())
        token_types.append(0)

    return np.stack(tokens, axis=1).astype(np.float32), np.array(token_types, dtype=np.int64)


# ============================================================================
# PHASE 4 UTILITIES: ZERO-LEAKAGE PPMI ADJACENCY & PRIOR BIAS
# ============================================================================
def compute_ppmi_adjacency(y_train: np.ndarray, eps: float = 1e-8) -> torch.Tensor:
    y_tr = y_train.astype(np.float64)
    n_tr, c = y_tr.shape
    co_occ = y_tr.T @ y_tr
    p_i = np.diag(co_occ) / max(n_tr, 1)
    p_ij = co_occ / max(n_tr, 1)

    ppmi = np.zeros((c, c), dtype=np.float64)
    for i in range(c):
        for j in range(c):
            denom = p_i[i] * p_i[j]
            if p_ij[i, j] > 0.0 and denom > 0.0:
                val = math.log((p_ij[i, j] + eps) / (denom + eps))
                if val > 0.0:
                    ppmi[i, j] = val

    m_tilde = ppmi + np.eye(c, dtype=np.float64)
    deg = m_tilde.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    m_hat = (d_inv_sqrt[:, None] * m_tilde) * d_inv_sqrt[None, :]
    return torch.tensor(m_hat, dtype=torch.float32)


def compute_prior_bias(y_train: np.ndarray, eps: float = 1e-4) -> torch.Tensor:
    priors = np.clip(y_train.mean(axis=0), eps, 1.0 - eps)
    log_odds = np.log(priors / (1.0 - priors))
    return torch.tensor(log_odds, dtype=torch.float32)


# ============================================================================
# PHASE 2 MODULE: TARGET-ADAPTIVE LEARNABLE META-PATH WEIGHTING
# ============================================================================
class AdaptiveMetaPathWeighting(nn.Module):
    def __init__(self, hidden_dim: int, num_channels: int, temperature: float = 1.0):
        super().__init__()
        self.num_channels = num_channels
        self.temperature = temperature
        self.weight_net = nn.Sequential(
            nn.Linear(hidden_dim + num_channels, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_channels),
        )

    def forward(
        self, h_target: torch.Tensor, mp_adjs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.num_channels == 1:
            weights = torch.ones((h_target.size(0), 1), device=h_target.device, dtype=h_target.dtype)
            return mp_adjs[:, 0], weights

        path_density = mp_adjs[:, :, 0, 1:].sum(dim=-1)
        gate_in = torch.cat([h_target, path_density], dim=-1)
        logits = self.weight_net(gate_in) / max(self.temperature, 1e-4)
        weights = F.softmax(logits.float(), dim=-1).to(h_target.dtype)
        w_meta = torch.einsum("bm,bmij->bij", weights, mp_adjs)
        return w_meta, weights


# ============================================================================
# PHASE 3 MODULE: COMPACT DUAL-BRANCH TYPE-MODULATED SUBGRAPH TRANSFORMER LAYER
# ============================================================================
class HeteroMetaGraphTransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_node_types: int = 3,
        dropout: float = 0.35,
        layer_scale_init: float = 0.5,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_node_types = num_node_types

        # Lean shared projections (reusing v for both Attention & Meta-Path Propagation)
        self.W_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.gamma_q = nn.Parameter(torch.ones(num_node_types, hidden_dim))
        self.delta_q = nn.Parameter(torch.zeros(num_node_types, hidden_dim))
        self.gamma_k = nn.Parameter(torch.ones(num_node_types, hidden_dim))
        self.delta_k = nn.Parameter(torch.zeros(num_node_types, hidden_dim))
        self.gamma_v = nn.Parameter(torch.ones(num_node_types, hidden_dim))
        self.delta_v = nn.Parameter(torch.zeros(num_node_types, hidden_dim))

        self.relation_attn = nn.Parameter(torch.ones(num_node_types * num_node_types, num_heads))
        self.beta = nn.Parameter(torch.full((1, num_heads, 1, 1), 1.5))
        self.ppr_bias = nn.Parameter(torch.full((1, num_heads, 1, 1), 1.0))
        self.branch_gate = nn.Parameter(torch.zeros(hidden_dim))

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        self.ls1 = nn.Parameter(torch.full((hidden_dim,), layer_scale_init))
        self.ls2 = nn.Parameter(torch.full((hidden_dim,), layer_scale_init))

    def forward(
        self,
        h: torch.Tensor,
        tok_types: torch.Tensor,
        pair_type_idx: torch.Tensor,
        w_meta: Optional[torch.Tensor],
        ppr_log: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        h_norm = self.norm1(h)

        gq = F.embedding(tok_types, self.gamma_q)
        dq = F.embedding(tok_types, self.delta_q)
        gk = F.embedding(tok_types, self.gamma_k)
        dk = F.embedding(tok_types, self.delta_k)
        gv = F.embedding(tok_types, self.gamma_v)
        dv = F.embedding(tok_types, self.delta_v)

        q = self.W_q(h_norm) * gq + dq
        k = self.W_k(h_norm) * gk + dk
        v = self.W_v(h_norm) * gv + dv

        # Branch A: Type- & Meta-Path-Aware Multi-Head Self-Attention
        q_h = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_h = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_h = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) / math.sqrt(self.head_dim)
        rel_scale = F.embedding(pair_type_idx, self.relation_attn).permute(0, 3, 1, 2)
        scores = scores * rel_scale

        if w_meta is not None:
            w_log = torch.log1p(10.0 * w_meta.clamp(min=0.0))
            scores = scores + self.beta * w_log.unsqueeze(1)

        scores = scores + self.ppr_bias * ppr_log

        key_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)
        scores_fp32 = scores.float().masked_fill(key_mask, -1e9)
        attn = self.attn_dropout(F.softmax(scores_fp32, dim=-1).to(v_h.dtype))
        attn_out = torch.matmul(attn, v_h).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)

        # Branch B: Localized Meta-Path Structural Propagation
        if w_meta is not None:
            w_norm = w_meta / w_meta.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            mp_out = torch.matmul(w_norm, v)
        else:
            mp_out = v

        g = torch.sigmoid(self.branch_gate)
        fused = self.resid_dropout(self.out_proj(g * attn_out + (1.0 - g) * mp_out))

        h = h + self.ls1 * fused
        h = h + self.ls2 * self.resid_dropout(self.ffn(self.norm2(h)))
        h = h * pad_mask.unsqueeze(-1).to(h.dtype)
        return h


# ============================================================================
# PHASE 4 MODULE: CALIBRATED RESIDUAL PPMI LABEL-GNN + DYNAMIC GATING
# ============================================================================
class PPMILabelGNNHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        alpha_ppmi: float = 0.25,
        dropout: float = 0.35,
        prior_bias: Optional[torch.Tensor] = None,
        use_gate: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.alpha_ppmi = alpha_ppmi
        self.use_gate = use_gate

        self.struct_lin = nn.Linear(hidden_dim, num_classes, bias=False)
        if prior_bias is not None:
            self.prior_bias = nn.Parameter(prior_bias.clone())
        else:
            self.prior_bias = nn.Parameter(torch.zeros(num_classes))

        self.X_L = nn.Parameter(torch.empty(num_classes, hidden_dim))
        nn.init.xavier_uniform_(self.X_L)
        self.label_gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.label_gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.label_ln = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.W_n = nn.Linear(hidden_dim, hidden_dim)
        self.W_l = nn.Linear(hidden_dim, hidden_dim)
        self.gate_lin = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, z_t: torch.Tensor, ppmi_adj: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        s_raw = self.struct_lin(z_t)

        if self.alpha_ppmi <= 0.0 or ppmi_adj is None:
            return s_raw + self.prior_bias, None

        m_adj = ppmi_adj.to(z_t.dtype)
        m_row = m_adj / m_adj.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        h_l1 = F.gelu(self.label_gcn1(torch.matmul(m_adj, self.X_L)))
        h_l2 = self.label_gcn2(torch.matmul(m_adj, self.dropout(h_l1)))
        H_L = self.label_ln(self.X_L + h_l2)

        s_proto = torch.matmul(self.W_n(z_t), self.W_l(H_L).T) / math.sqrt(self.hidden_dim)
        s_prop = torch.matmul(s_raw, m_row)
        s_ppmi = 0.5 * s_proto + 0.5 * s_prop

        if self.use_gate:
            gate = torch.sigmoid(self.gate_lin(z_t))
            logits = s_raw + self.alpha_ppmi * (gate * s_ppmi) + self.prior_bias
        else:
            gate = None
            logits = s_raw + self.alpha_ppmi * s_ppmi + self.prior_bias

        return logits, gate


# ============================================================================
# UNIFIED END-TO-END MODEL: S2HGFormer v7 (FINAL)
# ============================================================================
class S2HGFormer(nn.Module):
    def __init__(
        self,
        type_in_dims: List[int],
        num_classes: int,
        num_metapaths: int,
        ctx_token_types: Optional[List[int]] = None,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.35,
        alpha_ppmi: float = 0.25,
        prior_bias: Optional[torch.Tensor] = None,
        use_metapath_bias: bool = True,
        use_adaptive_weight: bool = True,
        use_boundary_ctx: bool = True,
        use_transformer: bool = True,
        use_ppmi: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        self.type_in_dims = type_in_dims
        self.num_node_types = len(type_in_dims)
        self.hidden_dim = hidden_dim
        self.num_metapaths = num_metapaths
        self.ctx_token_types = list(ctx_token_types) if ctx_token_types is not None else []
        self.num_ctx_tokens = len(self.ctx_token_types)
        self.use_metapath_bias = use_metapath_bias
        self.use_adaptive_weight = use_adaptive_weight
        self.use_boundary_ctx = use_boundary_ctx and (self.num_ctx_tokens > 0)
        self.use_transformer = use_transformer
        self.use_ppmi = use_ppmi

        # Phase 1: Shared type-specific feature projections (reused for BOTH subgraph & boundary tokens!)
        self.type_projs = nn.ModuleList([nn.Linear(in_d, hidden_dim) for in_d in type_in_dims])
        self.feat_norm = nn.LayerNorm(hidden_dim)
        self.struct_proj = nn.Linear(3, hidden_dim)
        self.struct_norm = nn.LayerNorm(hidden_dim)
        self.struct_scale = nn.Parameter(torch.tensor(0.2))
        self.type_emb = nn.Embedding(self.num_node_types, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.in_dropout = nn.Dropout(dropout)

        # Phase 2: Adaptive Meta-Path Weighting + Lightweight Type-Pure Boundary Context Conditioning
        self.mp_weighter = AdaptiveMetaPathWeighting(hidden_dim, num_metapaths)
        if self.use_boundary_ctx:
            self.ctx_adapter = nn.Linear(hidden_dim, hidden_dim)
            self.ctx_id_emb = nn.Embedding(self.num_ctx_tokens, hidden_dim)
            self.ctx_norm = nn.LayerNorm(hidden_dim)
            self.ctx_attn_gate = nn.Linear(hidden_dim, self.num_ctx_tokens)
            # Conservative negative init suppresses noisy heterophilic channels unless informative
            self.ctx_ch_gate = nn.Parameter(torch.full((self.num_ctx_tokens,), -0.5))
            self.register_buffer("ctx_types_buf", torch.tensor(self.ctx_token_types, dtype=torch.long))

        # Phase 3: Compact Pre-LN Dual-Branch Subgraph Transformer
        ls_init = 0.5 if num_layers <= 4 else (0.15 if num_layers <= 12 else 0.05)
        if use_transformer:
            self.layers = nn.ModuleList(
                [
                    HeteroMetaGraphTransformerLayer(
                        hidden_dim=hidden_dim,
                        num_heads=num_heads,
                        num_node_types=self.num_node_types,
                        dropout=dropout,
                        layer_scale_init=ls_init,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.readout_fuse = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.fallback_mp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.final_norm = nn.LayerNorm(hidden_dim)

        # Phase 4: Calibrated PPMI Label-GNN + Dynamic Gating
        self.head = PPMILabelGNNHead(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            alpha_ppmi=alpha_ppmi if use_ppmi else 0.0,
            dropout=dropout,
            prior_bias=prior_bias,
            use_gate=use_gate,
        )

    def forward(
        self,
        x_sub: torch.Tensor,
        node_types: torch.Tensor,
        struct_feats: torch.Tensor,
        pad_mask: torch.Tensor,
        mp_adjs: torch.Tensor,
        ctx_tokens: Optional[torch.Tensor] = None,
        ppmi_adj: Optional[torch.Tensor] = None,
        return_extras: bool = False,
    ):
        bsz, seq_len, _ = x_sub.shape
        safe_types = node_types.clamp(0, self.num_node_types - 1)
        type_oh = F.one_hot(safe_types, num_classes=self.num_node_types).to(x_sub.dtype)
        type_oh = type_oh * pad_mask.unsqueeze(-1).to(x_sub.dtype)

        h_feat = torch.zeros((bsz, seq_len, self.hidden_dim), device=x_sub.device, dtype=x_sub.dtype)
        for t, in_d in enumerate(self.type_in_dims):
            h_feat = h_feat + self.type_projs[t](x_sub[:, :, :in_d]) * type_oh[:, :, t : t + 1]

        h_feat = self.feat_norm(h_feat)
        h_struct = self.struct_norm(self.struct_proj(struct_feats))
        h0 = self.in_norm(h_feat + self.struct_scale * h_struct + 0.2 * self.type_emb(safe_types))
        h_sub = self.in_dropout(F.gelu(h0)) * pad_mask.unsqueeze(-1).to(h0.dtype)

        # Phase 2: Adaptive Meta-Path Prior Matrix
        ppr_vals = struct_feats[:, :, 1]
        if self.use_metapath_bias:
            if self.use_adaptive_weight:
                w_meta_sub, mp_weights = self.mp_weighter(h_sub[:, 0, :], mp_adjs)
            else:
                mp_weights = torch.full(
                    (bsz, self.num_metapaths),
                    1.0 / self.num_metapaths,
                    device=h_sub.device,
                    dtype=h_sub.dtype,
                )
                w_meta_sub = mp_adjs.mean(dim=1)
        else:
            w_meta_sub, mp_weights = None, None

        # Append Type-Pure Shared-Projection Boundary Context Tokens
        if self.use_boundary_ctx and (ctx_tokens is not None) and self.use_transformer:
            c_cnt = self.num_ctx_tokens
            ctx_proj_list = []
            for c, t_c in enumerate(self.ctx_token_types):
                d_c = self.type_in_dims[t_c]
                ctx_proj_list.append(self.type_projs[t_c](ctx_tokens[:, c, :d_c]))
            h_ctx = self.ctx_adapter(self.feat_norm(torch.stack(ctx_proj_list, dim=1)))  # [Batch, C_ctx, d]

            c_ids = torch.arange(c_cnt, device=x_sub.device)
            ctx_types_exp = self.ctx_types_buf.unsqueeze(0).expand(bsz, -1)
            ch_gate = torch.sigmoid(self.ctx_ch_gate).view(1, c_cnt, 1).to(h_ctx.dtype)
            h_ctx = self.ctx_norm(
                h_ctx + 0.2 * self.ctx_id_emb(c_ids).unsqueeze(0) + 0.2 * self.type_emb(ctx_types_exp)
            )
            h_ctx = self.in_dropout(F.gelu(h_ctx)) * ch_gate

            if self.use_adaptive_weight:
                ctx_w = F.softmax(self.ctx_attn_gate(h_sub[:, 0, :]).float(), dim=-1).to(h_sub.dtype)
            else:
                ctx_w = torch.full((bsz, c_cnt), 1.0 / c_cnt, device=h_sub.device, dtype=h_sub.dtype)
            ctx_w_gated = ctx_w * ch_gate.squeeze(-1)

            h = torch.cat([h_sub, h_ctx], dim=1)
            tok_types = torch.cat([safe_types, ctx_types_exp], dim=1)
            full_mask = torch.cat(
                [pad_mask, torch.ones((bsz, c_cnt), dtype=torch.bool, device=x_sub.device)], dim=1
            )
            full_ppr = torch.cat([ppr_vals, ctx_w_gated], dim=1)

            if w_meta_sub is not None:
                tot_len = seq_len + c_cnt
                w_meta = torch.zeros((bsz, tot_len, tot_len), device=h.device, dtype=h.dtype)
                w_meta[:, :seq_len, :seq_len] = w_meta_sub
                w_meta[:, 0, seq_len:] = ctx_w_gated
                w_meta[:, seq_len:, 0] = ctx_w_gated
                diag_idx = torch.arange(seq_len, tot_len, device=h.device)
                w_meta[:, diag_idx, diag_idx] = 1.0
            else:
                w_meta = None
        else:
            h = h_sub
            tok_types = safe_types
            full_mask = pad_mask
            full_ppr = ppr_vals
            w_meta = w_meta_sub

        # Phase 3: Deep Dual-Branch Subgraph Transformer
        if self.use_transformer:
            pair_type_idx = tok_types.unsqueeze(2) * self.num_node_types + tok_types.unsqueeze(1)
            ppr_log = torch.log1p(10.0 * full_ppr.clamp(min=0.0)).unsqueeze(1).unsqueeze(2)
            for layer in self.layers:
                h = layer(h, tok_types, pair_type_idx, w_meta, ppr_log, full_mask)

            ppr_w = full_ppr * full_mask.to(h.dtype)
            ppr_w = ppr_w / ppr_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
            h_pool = torch.sum(h * ppr_w.unsqueeze(-1), dim=1)
            z_t = self.final_norm(
                self.readout_fuse(torch.cat([h[:, 0, :], h_pool, h0[:, 0, :]], dim=-1))
            )
        else:
            valid_f = pad_mask.unsqueeze(-1).to(h_sub.dtype)
            mean_sub = (h_sub * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            z_t = self.final_norm(self.fallback_mp(mean_sub))

        # Phase 4: Calibrated Multi-Label PPMI Prediction
        logits, gate = self.head(z_t, ppmi_adj if self.use_ppmi else None)

        if return_extras:
            return logits, z_t, mp_weights, gate
        return logits, z_t


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[+] Running S2HGFormer Final (v7-patched) Self-Test on {device} (amp={amp_dtype})...")

    B_batch, B_sub, M_paths, C_cls = 16, 32, 4, 8
    type_dims = [128, 64, 32]
    ctx_types = [1, 2, 0, 0, 0]
    C_ctx = len(ctx_types)
    x = torch.randn(B_batch, B_sub, max(type_dims), device=device)
    ntypes = torch.randint(0, len(type_dims), (B_batch, B_sub), device=device)
    ntypes[:, 0] = 0
    s_feats = torch.rand(B_batch, B_sub, 3, device=device)
    mask = torch.ones(B_batch, B_sub, dtype=torch.bool, device=device)
    mask[:, -4:] = False
    mp = torch.softmax(torch.rand(B_batch, M_paths, B_sub, B_sub, device=device), dim=-1)
    ctx = torch.randn(B_batch, C_ctx, max(type_dims), device=device)

    y_dummy = (torch.rand(64, C_cls) > 0.7).float().numpy()
    ppmi_adj = compute_ppmi_adjacency(y_dummy).to(device)
    prior_b = compute_prior_bias(y_dummy).to(device)

    for depth in [2, 24]:
        model = S2HGFormer(
            type_in_dims=type_dims,
            num_classes=C_cls,
            num_metapaths=M_paths,
            ctx_token_types=ctx_types,
            hidden_dim=128,
            num_layers=depth,
            num_heads=4,
            alpha_ppmi=0.25,
            prior_bias=prior_b,
        ).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, z_t, mp_w, gate = model(x, ntypes, s_feats, mask, mp, ctx, ppmi_adj, return_extras=True)
            loss = F.binary_cross_entropy_with_logits(
                logits.float(), torch.randint(0, 2, (B_batch, C_cls), device=device).float()
            )
        loss.backward()
        grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
        assert not torch.isnan(logits).any(), f"NaN logits at K={depth}"
        assert grad_norm > 0 and not math.isnan(grad_norm), f"Broken gradient at K={depth}"
        print(
            f"  [✓] Depth K={depth:2d} | params={sum(p.numel() for p in model.parameters()):,} "
            f"| logits={tuple(logits.shape)} | grad_norm={grad_norm:.3f}"
        )

    print("[✓] All S2HGFormer v7 checks passed!")