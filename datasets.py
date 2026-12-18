# datasets.py
"""
Unified Zero-Leakage Dataset Loader & Phase 1/2 Preprocessor for S2HGFormer (Q1 Release)
Supports all 6 benchmark HINs directly from E:\pir\pir1\MELT\article:
  1. Amazon        (Item, User, Brand | I-U-I, I-B-I, I-I)
  2. Douban Movie  (Movie, User, Actor, Director | M-U-M, M-A-M, M-D-M)
  3. IMDB          (Movie, Director, Actor[, Keyword] | M-D-M, M-A-M)
  4. LastFM        (Artist, User | A-U-A, A-A)
  5. Movielens     (Movie, User | M-U-M, M-M)
  6. Yelp          (Business, User | B-U-B, B-U)
"""

import gc
import os
import time
import tracemalloc
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
import torch

from s2hgformer import build_hub_attenuated_transition, extract_ppr_subgraphs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTICLE_ROOT = os.environ.get("S2HGFORMER_DATA_DIR", os.path.join(BASE_DIR, "data"))
CACHE_DIR = os.environ.get("S2HGFORMER_CACHE_DIR", os.path.join(BASE_DIR, "cache"))
ALL_DATASETS = ["Amazon", "Douban Movie", "IMDB", "LastFM", "Movielens", "Yelp"]


# ============================================================================
# HELPER UTILITIES
# ============================================================================
def _split_line(line: str) -> List[str]:
    s = line.strip()
    if not s:
        return []
    if "\t" in s:
        return [t.strip() for t in s.split("\t")]
    if "," in s and " " not in s:
        return [t.strip() for t in s.split(",")]
    return s.split()


def _compute_svd_features(
    num_nodes: int,
    edge_index: np.ndarray,
    dim: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Unsupervised normalized-adjacency SVD features (zero label leakage)."""
    src, dst = edge_index[0], edge_index[1]
    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    adj = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(num_nodes, num_nodes),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    adj_norm = sp.diags(inv_sqrt).dot(adj).dot(sp.diags(inv_sqrt)).tocsr()

    k = min(dim, min(adj_norm.shape) - 2)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(adj_norm.shape)).astype(np.float32)
    u, s, _ = svds(adj_norm, k=k, v0=v0)
    order = np.argsort(-s)
    u = u[:, order]
    s = s[order]
    feats = np.zeros((num_nodes, dim), dtype=np.float32)
    feats[:, :k] = u * np.sqrt(np.maximum(s, 1e-8))[None, :]
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = np.where(norms > 1e-8, feats / np.maximum(norms, 1e-8), 0.0)
    return feats.astype(np.float32)


def _pad_type_features(
    type_feat_dict: Dict[int, np.ndarray],
    node_types: np.ndarray,
    type_local_ids: np.ndarray,
) -> Tuple[np.ndarray, List[int]]:
    """Pack per-type features into a unified [N, max_d] array with type_in_dims."""
    num_types = int(node_types.max()) + 1
    type_in_dims = [type_feat_dict[t].shape[1] for t in range(num_types)]
    max_d = max(type_in_dims)
    x_global = np.zeros((len(node_types), max_d), dtype=np.float32)
    for t in range(num_types):
        mask = node_types == t
        d_t = type_in_dims[t]
        x_global[mask, :d_t] = type_feat_dict[t][type_local_ids[mask]]
    return x_global, type_in_dims


def _finalize_multilabel_matrix(
    raw_label_map: Dict[int, List[int]],
    min_support: int = 20,
    max_classes: Optional[int] = None,
) -> Tuple[List[int], np.ndarray, List[int], int]:
    """
    Filter degenerate classes (< min_support) and optionally keep top-K classes.
    Returns: (sorted_target_raw_ids, Y_multi [N_t, C], kept_class_ids, total_raw_classes)
    """
    counter = Counter()
    for _, cls_list in raw_label_map.items():
        for c in set(cls_list):
            counter[c] += 1

    total_raw_classes = len(counter)
    ranked = [c for c, cnt in counter.most_common() if cnt >= min_support]
    if max_classes is not None:
        ranked = ranked[:max_classes]
    kept_set = set(ranked)
    c2idx = {c: i for i, c in enumerate(ranked)}

    valid_targets = sorted(
        [nid for nid, cls_list in raw_label_map.items() if any(c in kept_set for c in cls_list)]
    )
    y = np.zeros((len(valid_targets), len(ranked)), dtype=np.float32)
    for row_i, nid in enumerate(valid_targets):
        for c in set(raw_label_map[nid]):
            if c in c2idx:
                y[row_i, c2idx[c]] = 1.0
    return valid_targets, y, ranked, total_raw_classes


def _build_global_hin(
    target_ids: List[int],
    aux_type_nodes: Dict[int, List[int]],
    typed_edges: List[Tuple[int, int, int, int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, Dict[int, int]]]:
    """
    Index all nodes cleanly so target nodes ALWAYS occupy global IDs [0 .. N_t - 1].
    typed_edges: list of (src_type, src_raw, dst_type, dst_raw, rel_id)
    Returns:
      node_types_global: [N] int64
      type_local_ids:    [N] int64
      edge_index:        [2, E] int64 (undirected, deduplicated)
      edge_type:         [E] int64
      id_maps:           {node_type: {raw_id: global_id}}
    """
    id_maps: Dict[int, Dict[int, int]] = {0: {}}
    node_types_list: List[int] = []
    local_ids_list: List[int] = []

    for loc_i, raw_id in enumerate(target_ids):
        id_maps[0][raw_id] = loc_i
        node_types_list.append(0)
        local_ids_list.append(loc_i)

    cursor = len(target_ids)
    for t_id in sorted(aux_type_nodes.keys()):
        id_maps[t_id] = {}
        for loc_i, raw_id in enumerate(sorted(set(aux_type_nodes[t_id]))):
            id_maps[t_id][raw_id] = cursor
            node_types_list.append(t_id)
            local_ids_list.append(loc_i)
            cursor += 1

    edge_set = {}
    for st, sr, dt, dr, rid in typed_edges:
        if sr not in id_maps.get(st, {}) or dr not in id_maps.get(dt, {}):
            continue
        u = id_maps[st][sr]
        v = id_maps[dt][dr]
        if u == v:
            continue
        edge_set[(u, v)] = rid
        edge_set[(v, u)] = rid

    if not edge_set:
        raise ValueError("Constructed graph has zero edges!")

    srcs = np.fromiter((k[0] for k in edge_set.keys()), dtype=np.int64)
    dsts = np.fromiter((k[1] for k in edge_set.keys()), dtype=np.int64)
    rids = np.fromiter(edge_set.values(), dtype=np.int64)

    return (
        np.array(node_types_list, dtype=np.int64),
        np.array(local_ids_list, dtype=np.int64),
        np.vstack([srcs, dsts]),
        rids,
        id_maps,
    )


# ============================================================================
# PHASE 2 UTILITY: LOCAL SUBGRAPH & GLOBAL META-PATH ADJACENCIES
# ============================================================================
def build_metapath_matrices(
    num_nodes: int,
    num_targets: int,
    node_types_global: np.ndarray,
    edge_index: np.ndarray,
    sub_nodes: np.ndarray,
    pad_mask: np.ndarray,
    metapath_schemas: List[Tuple[int, ...]],
) -> Tuple[np.ndarray, List[sp.csr_matrix]]:
    """
    Compute:
      1) mp_adjs_sub: [N_t, M, B, B] row-normalized local meta-path bias matrices
      2) global_mp_adjs: list of M sparse [N_t, N_t] target-to-target adjacencies (for HAN)
    Uses hub-attenuated adjacency so high-degree intermediate hubs do not dominate.
    """
    p_trans, _ = build_hub_attenuated_transition(num_nodes, edge_index)
    # Symmetrized hub-attenuated adjacency for local subgraph slicing
    adj_sym = (p_trans + p_trans.T).tocsr()

    n_t, b_sz = sub_nodes.shape
    m_cnt = len(metapath_schemas)
    mp_adjs_sub = np.zeros((n_t, m_cnt, b_sz, b_sz), dtype=np.float32)

    # Pre-slice type-masked global adjacencies for HAN baseline
    global_mp_adjs: List[sp.csr_matrix] = []
    for schema in metapath_schemas:
        if len(schema) == 2:
            t1, t2 = schema
            if t1 == 0 and t2 == 0:
                sub_g = adj_sym[:num_targets, :num_targets].tocsr()
            else:
                # 1-hop heterogeneous schema projected to target self+2hop for HAN compatibility
                m_t2 = np.where(node_types_global == t2)[0]
                b_mat = adj_sym[:num_targets, m_t2]
                sub_g = (b_mat @ b_mat.T).tocsr()
        else:
            t1, t2, _ = schema
            m_t2 = np.where(node_types_global == t2)[0]
            b_mat = adj_sym[:num_targets, m_t2]
            sub_g = (b_mat @ b_mat.T).tocsr()
        sub_g.setdiag(0.0)
        sub_g.eliminate_zeros()
        # Keep top-30 neighbors per target to keep global HAN sparse and fast
        rows_g, cols_g, vals_g = [], [], []
        for i in range(num_targets):
            s_i, e_i = sub_g.indptr[i], sub_g.indptr[i + 1]
            c_idx = sub_g.indices[s_i:e_i]
            c_val = sub_g.data[s_i:e_i]
            if len(c_idx) > 30:
                tk = np.argpartition(-c_val, 30)[:30]
                c_idx, c_val = c_idx[tk], c_val[tk]
            rows_g.append(np.full(len(c_idx), i, dtype=np.int64))
            cols_g.append(c_idx)
            vals_g.append(c_val)
        if rows_g:
            g_sp = sp.csr_matrix(
                (np.concatenate(vals_g), (np.concatenate(rows_g), np.concatenate(cols_g))),
                shape=(num_targets, num_targets),
                dtype=np.float32,
            )
        else:
            g_sp = sp.eye(num_targets, format="csr", dtype=np.float32)
        global_mp_adjs.append(g_sp)

    # Local B x B meta-path matrix construction inside each subgraph
    for i in range(n_t):
        valid_len = int(pad_mask[i].sum())
        nodes = sub_nodes[i, :valid_len]
        types = node_types_global[nodes]
        a_loc = adj_sym[nodes][:, nodes].toarray().astype(np.float32)  # [k, k]

        for m_idx, schema in enumerate(metapath_schemas):
            if len(schema) == 2:
                t1, t2 = schema
                if t1 == t2:
                    mask_m = (types[:, None] == t1) & (types[None, :] == t1)
                else:
                    mask_m = ((types[:, None] == t1) & (types[None, :] == t2)) | (
                        (types[:, None] == t2) & (types[None, :] == t1)
                    )
                mat = a_loc * mask_m.astype(np.float32)
            elif len(schema) == 3:
                t1, t2, t3 = schema
                m1 = ((types[:, None] == t1) & (types[None, :] == t2)).astype(np.float32)
                m2 = ((types[:, None] == t2) & (types[None, :] == t3)).astype(np.float32)
                mat = (a_loc * m1) @ (a_loc * m2)
                np.fill_diagonal(mat, 0.0)
            else:
                mat = np.zeros_like(a_loc)

            # Row-normalize off-diagonal semantic affinities and add self-loop=1.0
            row_sum = mat.sum(axis=1, keepdims=True)
            mat = np.where(row_sum > 1e-8, mat / np.maximum(row_sum, 1e-8), 0.0)
            mat = mat + np.eye(valid_len, dtype=np.float32)
            mat = mat / mat.sum(axis=1, keepdims=True)
            mp_adjs_sub[i, m_idx, :valid_len, :valid_len] = mat

    return mp_adjs_sub, global_mp_adjs


# ============================================================================
# PER-DATASET RAW LOADERS
# ============================================================================
def _load_amazon(root: str):
    d = os.path.join(root, "Amazon")
    raw_labels = defaultdict(list)
    with open(os.path.join(d, "item_category.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                raw_labels[int(toks[0])].append(int(toks[1]))

    target_ids, y, kept_classes, raw_cls = _finalize_multilabel_matrix(raw_labels, min_support=20)
    t_set = set(target_ids)

    users, brands = set(), set()
    typed_edges = []

    with open(os.path.join(d, "user_item.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                u, it = int(toks[0]), int(toks[1])
                if it in t_set:
                    users.add(u)
                    typed_edges.append((0, it, 1, u, 0))

    with open(os.path.join(d, "item_brand.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                it, br = int(toks[0]), int(toks[1])
                if it in t_set:
                    brands.add(br)
                    typed_edges.append((0, it, 2, br, 1))

    with open(os.path.join(d, "item_view.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                i1, i2 = int(toks[0]), int(toks[1])
                if i1 in t_set and i2 in t_set:
                    typed_edges.append((0, i1, 0, i2, 2))

    ntypes, loc_ids, edge_index, edge_type, _ = _build_global_hin(
        target_ids, {1: list(users), 2: list(brands)}, typed_edges
    )
    x_global = _compute_svd_features(len(ntypes), edge_index, dim=128)
    type_in_dims = [128, 128, 128]
    schemas = [(0, 1, 0), (0, 2, 0), (0, 0)]
    mp_names = ["I-U-I", "I-B-I", "I-I"]
    type_names = ["Item", "User", "Brand"]
    return ntypes, edge_index, edge_type, x_global, type_in_dims, y, schemas, mp_names, type_names, kept_classes, raw_cls


def _load_douban(root: str):
    d = os.path.join(root, "Douban Movie")
    raw_labels = defaultdict(list)
    with open(os.path.join(d, "movie_type.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                raw_labels[int(toks[0])].append(int(toks[1]))

    target_ids, y, kept_classes, raw_cls = _finalize_multilabel_matrix(raw_labels, min_support=20)
    t_set = set(target_ids)

    users, actors, directors = set(), set(), set()
    typed_edges = []

    with open(os.path.join(d, "user_movie.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                u, m = int(toks[0]), int(toks[1])
                if m in t_set:
                    users.add(u)
                    typed_edges.append((0, m, 1, u, 0))

    with open(os.path.join(d, "movie_actor.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                m, a = int(toks[0]), int(toks[1])
                if m in t_set:
                    actors.add(a)
                    typed_edges.append((0, m, 2, a, 1))

    with open(os.path.join(d, "movie_director.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                m, dr = int(toks[0]), int(toks[1])
                if m in t_set:
                    directors.add(dr)
                    typed_edges.append((0, m, 3, dr, 2))

    uu_path = os.path.join(d, "user_user.dat")
    if os.path.exists(uu_path):
        with open(uu_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 2:
                    u1, u2 = int(toks[0]), int(toks[1])
                    if u1 in users and u2 in users:
                        typed_edges.append((1, u1, 1, u2, 3))

    ntypes, loc_ids, edge_index, edge_type, _ = _build_global_hin(
        target_ids, {1: list(users), 2: list(actors), 3: list(directors)}, typed_edges
    )
    x_global = _compute_svd_features(len(ntypes), edge_index, dim=128)
    type_in_dims = [128, 128, 128, 128]
    schemas = [(0, 1, 0), (0, 2, 0), (0, 3, 0)]
    mp_names = ["M-U-M", "M-A-M", "M-D-M"]
    type_names = ["Movie", "User", "Actor", "Director"]
    return ntypes, edge_index, edge_type, x_global, type_in_dims, y, schemas, mp_names, type_names, kept_classes, raw_cls


def _load_imdb(root: str):
    d = os.path.join(root, "IMDB")
    raw_labels = defaultdict(list)
    for fname in ["label.dat", "label.dat.test"]:
        fpath = os.path.join(d, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 4:
                    nid = int(toks[0])
                    cls_ids = [int(c) for c in toks[3].split(",") if c.strip()]
                    raw_labels[nid].extend(cls_ids)

    target_ids, y, kept_classes, raw_cls = _finalize_multilabel_matrix(raw_labels, min_support=20)
    t_set = set(target_ids)

    node_raw_type = {}
    node_raw_feat = {}
    with open(os.path.join(d, "node.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 3:
                nid = int(toks[0])
                nt = int(toks[2])
                node_raw_type[nid] = nt
                if len(toks) >= 4 and toks[3]:
                    node_raw_feat[nid] = np.fromstring(toks[3], sep=",", dtype=np.float32)

    # Keep target movies (type 0) + all non-target auxiliary nodes connected to target movies
    aux_by_type = defaultdict(set)
    typed_edges = []
    with open(os.path.join(d, "link.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 3:
                u, v, r = int(toks[0]), int(toks[1]), int(toks[2])
                tu = node_raw_type.get(u, -1)
                tv = node_raw_type.get(v, -1)
                if tu < 0 or tv < 0:
                    continue
                if (u in t_set and tv != 0) or (v in t_set and tu != 0) or (u in t_set and v in t_set):
                    if tu != 0:
                        aux_by_type[tu].add(u)
                    if tv != 0:
                        aux_by_type[tv].add(v)
                    typed_edges.append((tu, u, tv, v, r))

    # Remap auxiliary types to contiguous 1..T-1
    orig_aux_types = sorted(aux_by_type.keys())
    type_remap = {0: 0}
    for new_t, old_t in enumerate(orig_aux_types, start=1):
        type_remap[old_t] = new_t

    aux_remapped = {type_remap[old_t]: list(nids) for old_t, nids in aux_by_type.items()}
    edges_remapped = [(type_remap[st], sr, type_remap[dt], dr, r) for st, sr, dt, dr, r in typed_edges]

    ntypes, loc_ids, edge_index, edge_type, id_maps = _build_global_hin(target_ids, aux_remapped, edges_remapped)

    # Build per-type feature matrices (use real raw features where available; SVD fallback if missing)
    svd_fallback = _compute_svd_features(len(ntypes), edge_index, dim=128)
    type_feat_dict = {}
    inv_remap = {v: k for k, v in type_remap.items()}
    for new_t in range(int(ntypes.max()) + 1):
        # Collect raw ids in local_id order
        g2raw = {gid: rid for rid, gid in id_maps[new_t].items()}
        t_gids = np.where(ntypes == new_t)[0]
        # Check if raw features exist for this type
        sample_dims = [len(node_raw_feat[g2raw[int(g)]]) for g in t_gids[:50] if g2raw[int(g)] in node_raw_feat]
        if sample_dims and max(sample_dims) > 0:
            d_t = Counter(sample_dims).most_common(1)[0][0]
            mat = np.zeros((len(t_gids), d_t), dtype=np.float32)
            for idx_loc, g in enumerate(t_gids):
                vec = node_raw_feat.get(g2raw[int(g)], None)
                if vec is not None and len(vec) == d_t:
                    mat[idx_loc] = vec
            # If raw feature dim is very large (e.g., > 512 sparse BoW), keep compact 256-dim SVD
            if d_t > 512:
                k_r = min(256, min(mat.shape) - 2)
                u_r, s_r, _ = svds(sp.csr_matrix(mat), k=k_r)
                mat = (u_r * np.sqrt(np.maximum(s_r, 1e-8))[None, :]).astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = np.where(norms > 1e-8, mat / np.maximum(norms, 1e-8), 0.0)
            type_feat_dict[new_t] = mat
        else:
            type_feat_dict[new_t] = svd_fallback[t_gids]

    x_global, type_in_dims = _pad_type_features(type_feat_dict, ntypes, loc_ids)

    # Canonical HGB IMDB meta-paths: M-D-M, M-A-M (plus M-K-M if type 3 exists)
    hgb_names = {0: "Movie", 1: "Director", 2: "Actor", 3: "Keyword"}
    type_names = [hgb_names.get(inv_remap[t], f"Type{t}") for t in range(len(type_in_dims))]
    schemas = [(0, t, 0) for t in range(1, len(type_in_dims))]
    mp_names = [f"M-{type_names[t][0]}-M" for t in range(1, len(type_in_dims))]
    return ntypes, edge_index, edge_type, x_global, type_in_dims, y, schemas, mp_names, type_names, kept_classes, raw_cls


def _load_lastfm(root: str):
    d = os.path.join(root, "LastFM")
    raw_labels = defaultdict(list)
    with open(os.path.join(d, "artist_tag.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                raw_labels[int(toks[0])].append(int(toks[1]))

    target_ids, y, kept_classes, raw_cls = _finalize_multilabel_matrix(raw_labels, min_support=20, max_classes=8)
    t_set = set(target_ids)

    users = set()
    typed_edges = []
    with open(os.path.join(d, "user_artist.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                u, a = int(toks[0]), int(toks[1])
                if a in t_set:
                    users.add(u)
                    typed_edges.append((0, a, 1, u, 0))

    # Keep top-15 kNN edges per artist so A-A stays informative and non-noisy
    aa_nbrs = defaultdict(list)
    aa_path = os.path.join(d, "artist_artist(knn).dat")
    if os.path.exists(aa_path):
        with open(aa_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 2:
                    a1, a2 = int(toks[0]), int(toks[1])
                    w = float(toks[2]) if len(toks) >= 3 else 1.0
                    if a1 in t_set and a2 in t_set and a1 != a2:
                        aa_nbrs[a1].append((w, a2))
        for a1, nbr_list in aa_nbrs.items():
            nbr_list.sort(reverse=True)
            for _, a2 in nbr_list[:15]:
                typed_edges.append((0, a1, 0, a2, 1))

    uu_path = os.path.join(d, "user_user(original).dat")
    if os.path.exists(uu_path):
        with open(uu_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 2:
                    u1, u2 = int(toks[0]), int(toks[1])
                    if u1 in users and u2 in users:
                        typed_edges.append((1, u1, 1, u2, 2))

    ntypes, loc_ids, edge_index, edge_type, _ = _build_global_hin(target_ids, {1: list(users)}, typed_edges)
    x_global = _compute_svd_features(len(ntypes), edge_index, dim=128)
    type_in_dims = [128, 128]
    schemas = [(0, 1, 0), (0, 0), (0, 1)]
    mp_names = ["A-U-A", "A-A", "A-U"]
    type_names = ["Artist", "User"]
    return ntypes, edge_index, edge_type, x_global, type_in_dims, y, schemas, mp_names, type_names, kept_classes, raw_cls


def _load_movielens(root: str):
    d = os.path.join(root, "Movielens")
    raw_labels = defaultdict(list)
    with open(os.path.join(d, "movie_genre.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                raw_labels[int(toks[0])].append(int(toks[1]))

    target_ids, y, kept_classes, raw_cls = _finalize_multilabel_matrix(raw_labels, min_support=20, max_classes=8)
    t_set = set(target_ids)

    users = set()
    typed_edges = []
    with open(os.path.join(d, "user_movie.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = _split_line(line)
            if len(toks) >= 2:
                u, m = int(toks[0]), int(toks[1])
                if m in t_set:
                    users.add(u)
                    typed_edges.append((0, m, 1, u, 0))

    mm_nbrs = defaultdict(list)
    mm_path = os.path.join(d, "movie_movie(knn).dat")
    if os.path.exists(mm_path):
        with open(mm_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 2:
                    m1, m2 = int(toks[0]), int(toks[1])
                    w = float(toks[2]) if len(toks) >= 3 else 1.0
                    if m1 in t_set and m2 in t_set and m1 != m2:
                        mm_nbrs[m1].append((w, m2))
        for m1, nbr_list in mm_nbrs.items():
            nbr_list.sort(reverse=True)
            for _, m2 in nbr_list[:15]:
                typed_edges.append((0, m1, 0, m2, 1))

    uu_path = os.path.join(d, "user_user(knn).dat")
    if os.path.exists(uu_path):
        uu_nbrs = defaultdict(list)
        with open(uu_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 2:
                    u1, u2 = int(toks[0]), int(toks[1])
                    w = float(toks[2]) if len(toks) >= 3 else 1.0
                    if u1 in users and u2 in users and u1 != u2:
                        uu_nbrs[u1].append((w, u2))
        for u1, nbr_list in uu_nbrs.items():
            nbr_list.sort(reverse=True)
            for _, u2 in nbr_list[:15]:
                typed_edges.append((1, u1, 1, u2, 2))

    ntypes, loc_ids, edge_index, edge_type, _ = _build_global_hin(target_ids, {1: list(users)}, typed_edges)
    x_global = _compute_svd_features(len(ntypes), edge_index, dim=128)
    type_in_dims = [128, 128]
    schemas = [(0, 1, 0), (0, 0), (0, 1)]
    mp_names = ["M-U-M", "M-M", "M-U"]
    type_names = ["Movie", "User"]
    return ntypes, edge_index, edge_type, x_global, type_in_dims, y, schemas, mp_names, type_names, kept_classes, raw_cls


def _load_yelp(root: str):
    d = os.path.join(root, "Yelp")
    raw_labels = defaultdict(list)
    for fname in ["label.dat", "label.dat.test"]:
        fpath = os.path.join(d, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 4:
                    nid = int(toks[0])
                    cls_ids = [int(c) for c in toks[3].split(",") if c.strip()]
                    raw_labels[nid].extend(cls_ids)

    target_ids, y, kept_classes, raw_cls = _finalize_multilabel_matrix(raw_labels, min_support=20, max_classes=8)
    t_set = set(target_ids)

    # Read node.dat to identify non-target node types (zero label leakage)
    node_raw_type = {}
    node_dat_path = os.path.join(d, "node.dat")
    if os.path.exists(node_dat_path):
        with open(node_dat_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                toks = _split_line(line)
                if len(toks) >= 3:
                    node_raw_type[int(toks[0])] = int(toks[2])

    # Stream link.dat (418 MB) keeping only edges touching target businesses
    aux_to_biz = defaultdict(set)
    with open(os.path.join(d, "link.dat"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            toks = line.split()
            if len(toks) >= 2:
                u, v = int(toks[0]), int(toks[1])
                if u in t_set and v not in t_set:
                    aux_to_biz[v].add(u)
                elif v in t_set and u not in t_set:
                    aux_to_biz[u].add(v)

    # Keep bridging users (2 <= deg <= 80) to eliminate degree-1 leaves and extreme cliques
    valid_users = sorted([u for u, bs in aux_to_biz.items() if 2 <= len(bs) <= 80])
    valid_u_set = set(valid_users)
    typed_edges = []
    for u in valid_users:
        for b in aux_to_biz[u]:
            typed_edges.append((0, b, 1, u, 0))

    # Ensure no target business is completely isolated by adding its lowest-degree neighbor if needed
    connected_biz = {b for _, b, _, _, _ in typed_edges}
    extra_users = set()
    for b in target_ids:
        if b not in connected_biz:
            # Find any neighbor from aux_to_biz
            for u, bs in aux_to_biz.items():
                if b in bs:
                    extra_users.add(u)
                    typed_edges.append((0, b, 1, u, 0))
                    break
    all_users = sorted(valid_u_set | extra_users)

    ntypes, loc_ids, edge_index, edge_type, id_maps = _build_global_hin(target_ids, {1: all_users}, typed_edges)

    # Load 300-dim Word2Vec raw features for businesses from processed/data.pt
    pt_path = os.path.join(d, "processed", "data.pt")
    loaded = torch.load(pt_path, map_location="cpu", weights_only=False)
    raw_pt = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
    x_raw = raw_pt["x"].numpy()
    raw_dim = x_raw.shape[1]

    biz_feats = np.zeros((len(target_ids), raw_dim), dtype=np.float32)
    for loc_i, b_id in enumerate(target_ids):
        if b_id < len(x_raw):
            biz_feats[loc_i] = x_raw[b_id]
        else:
            biz_feats[loc_i] = x_raw[loc_i]
    norms = np.linalg.norm(biz_feats, axis=1, keepdims=True)
    biz_feats = np.where(norms > 1e-8, biz_feats / np.maximum(norms, 1e-8), 0.0)
    del loaded, raw_pt, x_raw
    gc.collect()

    # Compute unsupervised 128-dim SVD features for Users
    svd_all = _compute_svd_features(len(ntypes), edge_index, dim=128)
    user_feats = svd_all[ntypes == 1]

    x_global, type_in_dims = _pad_type_features({0: biz_feats, 1: user_feats}, ntypes, loc_ids)
    schemas = [(0, 1, 0), (0, 1)]
    mp_names = ["B-U-B", "B-U"]
    type_names = ["Business", "User"]
    return ntypes, edge_index, edge_type, x_global, type_in_dims, y, schemas, mp_names, type_names, kept_classes, raw_cls


# ============================================================================
# UNIFIED LOADER WITH CACHING & REPRODUCIBLE 5-SEED SPLITS
# ============================================================================
def generate_multilabel_splits(
    y: np.ndarray,
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Deterministic 70/15/15 splits across 5 independent random seeds."""
    n = y.shape[0]
    n_tr = int(train_ratio * n)
    n_va = int(val_ratio * n)
    splits = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        splits[seed] = {
            "train": perm[:n_tr],
            "val": perm[n_tr : n_tr + n_va],
            "test": perm[n_tr + n_va :],
        }
    return splits


def load_dataset_bundle(
    name: str,
    budget_b: int = 32,
    sampling_mode: str = "ppr",
    root: str = ARTICLE_ROOT,
    cache_dir: str = CACHE_DIR,
    force_rebuild: bool = False,
) -> Dict:
    os.makedirs(cache_dir, exist_ok=True)
    safe_name = name.lower().replace(" ", "_")
    cache_path = os.path.join(cache_dir, f"{safe_name}_B{budget_b}_{sampling_mode}.pt")

    if os.path.exists(cache_path) and not force_rebuild:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    loaders = {
        "Amazon": _load_amazon,
        "Douban Movie": _load_douban,
        "IMDB": _load_imdb,
        "LastFM": _load_lastfm,
        "Movielens": _load_movielens,
        "Yelp": _load_yelp,
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(loaders.keys())}")

    print(f"\n[+] Building clean dataset bundle: {name} (B={budget_b}, mode={sampling_mode})...")
    (
        ntypes,
        edge_index,
        edge_type,
        x_global,
        type_in_dims,
        y,
        schemas,
        mp_names,
        type_names,
        kept_classes,
        raw_cls,
    ) = loaders[name](root)

    num_nodes = len(ntypes)
    num_targets = y.shape[0]
    target_global_ids = np.arange(num_targets, dtype=np.int64)

    # Phase 1: Real measured time & peak RAM for PPR subgraph extraction
    tracemalloc.start()
    t0 = time.perf_counter()
    sub_nodes, pad_mask, ppr_vals, log_degs = extract_ppr_subgraphs(
        num_nodes=num_nodes,
        edge_index=edge_index,
        target_global_ids=target_global_ids,
        budget_b=budget_b,
        damping=0.85,
        num_steps=5,
        sampling_mode=sampling_mode,
    )
    stage1_time = time.perf_counter() - t0
    _, stage1_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Phase 2: Real measured time & peak RAM for local + global meta-path matrices
    tracemalloc.start()
    t1 = time.perf_counter()
    mp_adjs_sub, global_mp_adjs = build_metapath_matrices(
        num_nodes=num_nodes,
        num_targets=num_targets,
        node_types_global=ntypes,
        edge_index=edge_index,
        sub_nodes=sub_nodes,
        pad_mask=pad_mask,
        metapath_schemas=schemas,
    )
    stage2_time = time.perf_counter() - t1
    _, stage2_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    labels_per_node = y.sum(axis=1)
    type_counts = {type_names[t]: int((ntypes == t).sum()) for t in range(len(type_names))}
    splits = generate_multilabel_splits(y)

    bundle = {
        "name": name,
        "num_nodes": num_nodes,
        "num_edges": int(edge_index.shape[1]),
        "num_targets": num_targets,
        "num_classes": int(y.shape[1]),
        "raw_num_classes": int(raw_cls),
        "kept_classes": kept_classes,
        "type_names": type_names,
        "type_counts": type_counts,
        "type_in_dims": type_in_dims,
        "metapath_names": mp_names,
        "metapath_schemas": schemas,
        "multi_label_ratio": float((labels_per_node > 1).mean() * 100.0),
        "avg_labels_per_node": float(labels_per_node.mean()),
        "avg_subgraph_nodes": float(pad_mask.sum(axis=1).mean()),
        "class_support_min": int(y.sum(axis=0).min()),
        "class_support_max": int(y.sum(axis=0).max()),
        "node_types_global": ntypes,
        "edge_index_global": edge_index,
        "edge_type_global": edge_type,
        "x_global": x_global,
        "y": y,
        "sub_nodes": sub_nodes,
        "pad_mask": pad_mask,
        "ppr_vals": ppr_vals,
        "log_degs": log_degs,
        "mp_adjs_sub": mp_adjs_sub,
        "global_mp_adjs": global_mp_adjs,
        "splits": splits,
        "profiling": {
            "stage1_time_sec": round(stage1_time, 3),
            "stage1_peak_ram_mb": round(stage1_peak_bytes / (1024 * 1024), 2),
            "stage2_time_sec": round(stage2_time, 3),
            "stage2_peak_ram_mb": round(stage2_peak_bytes / (1024 * 1024), 2),
        },
    }

    torch.save(bundle, cache_path)
    print(f"  [✓] Cached to {cache_path}")
    return bundle


if __name__ == "__main__":
    print("=" * 105)
    print("UNIFIED 6-DATASET AUDIT & CACHE GENERATION (GROUND-TRUTH TABLE 2 VERIFICATION)")
    print("=" * 105)
    header = (
        f"{'Dataset':<13} | {'Targets':>7} | {'Total V':>7} | {'Edges':>9} | "
        f"{'Classes':>9} | {'ML%':>6} | {'AvgL':>5} | {'Min/Max C':>11} | {'S1(s)':>6} | {'S2(s)':>6}"
    )
    print(header)
    print("-" * 105)

    for ds in ALL_DATASETS:
        b = load_dataset_bundle(ds, budget_b=32, sampling_mode="ppr", force_rebuild=True)
        cls_str = f"{b['num_classes']}/{b['raw_num_classes']}"
        mm_str = f"{b['class_support_min']}/{b['class_support_max']}"
        print(
            f"{ds:<13} | {b['num_targets']:>7,d} | {b['num_nodes']:>7,d} | {b['num_edges']:>9,d} | "
            f"{cls_str:>9} | {b['multi_label_ratio']:>5.1f}% | {b['avg_labels_per_node']:>5.2f} | "
            f"{mm_str:>11} | {b['profiling']['stage1_time_sec']:>6.2f} | {b['profiling']['stage2_time_sec']:>6.2f}"
        )
        print(
            f"   Types: {b['type_counts']} | Dims: {b['type_in_dims']} | "
            f"Meta-Paths: {b['metapath_names']} | AvgSubNodes: {b['avg_subgraph_nodes']:.1f}"
        )
    print("=" * 105)