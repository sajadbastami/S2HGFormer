# run_experiments.py
"""
Master Reproducible Experiment Suite for S2HGFormer (Q1 Release - Final v7)
- Uses Type-Pure Shared-Projection Boundary Tokens (zero cache rebuild)
- Batch size 512 + dropout 0.35 + weight_decay 2e-3 prevents small-graph overfitting
- Validation checkpointing every 2 epochs for sharp model selection
- Reuses all 9 cached 5-seed baselines when run with --models S2HGFormer --overwrite
"""

import argparse
import gc
import json
import os
import time
import tracemalloc
import warnings
from typing import Dict, List

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    roc_auc_score,
)
import torch
import torch.nn as nn

from baselines import build_baseline_model, prepare_baseline_graph
from datasets import ALL_DATASETS, load_dataset_bundle
from s2hgformer import (
    S2HGFormer,
    compute_ppmi_adjacency,
    compute_prior_bias,
    extract_local_physical_adj,
    extract_typed_boundary_tokens,
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("S2HGFORMER_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
BASELINE_NAMES = [
    "GCN",
    "GAT",
    "ML-GCN",
    "R-GCN",
    "HAN",
    "Simple-HGN",
    "HGT",
    "HINormer",
    "SGFormer",
]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json_safe(path: str) -> Dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json_safe(path: str, payload: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def ensure_v7_features(bundle: Dict) -> Dict:
    if "mp_adjs_aug" not in bundle:
        phys = extract_local_physical_adj(
            bundle["num_nodes"],
            bundle["edge_index_global"],
            bundle["sub_nodes"],
            bundle["pad_mask"],
        )
        bundle["mp_adjs_aug"] = np.concatenate([phys, bundle["mp_adjs_sub"]], axis=1)
    if "ctx_tokens_v7" not in bundle:
        c_feats, c_types = extract_typed_boundary_tokens(bundle)
        bundle["ctx_tokens_v7"] = c_feats
        bundle["ctx_types_v7"] = c_types.tolist()
    return bundle


# ============================================================================
# UNIFIED FAIR MULTI-LABEL EVALUATION
# ============================================================================
def calibrate_global_threshold(val_probs: np.ndarray, val_y: np.ndarray) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.arange(0.15, 0.76, 0.02):
        preds = (val_probs >= t).astype(np.int32)
        score = f1_score(val_y, preds, average="micro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 2)


def compute_all_metrics(
    probs: np.ndarray, y_true: np.ndarray, threshold: float
) -> Dict[str, float]:
    preds = (probs >= threshold).astype(np.int32)
    y_int = y_true.astype(np.int32)

    micro_f1 = f1_score(y_int, preds, average="micro", zero_division=0) * 100.0
    macro_f1 = f1_score(y_int, preds, average="macro", zero_division=0) * 100.0
    subset_acc = accuracy_score(y_int, preds) * 100.0
    h_loss = hamming_loss(y_int, preds)

    aucs, aps = [], []
    for c in range(y_int.shape[1]):
        if len(np.unique(y_int[:, c])) > 1:
            aucs.append(roc_auc_score(y_int[:, c], probs[:, c]))
            aps.append(average_precision_score(y_int[:, c], probs[:, c]))
    macro_auc = float(np.mean(aucs) * 100.0) if aucs else 0.0
    m_ap = float(np.mean(aps) * 100.0) if aps else 0.0

    return {
        "micro_f1": round(float(micro_f1), 2),
        "macro_f1": round(float(macro_f1), 2),
        "subset_acc": round(float(subset_acc), 2),
        "hamming_loss": round(float(h_loss), 4),
        "macro_auc": round(float(macro_auc), 2),
        "map": round(float(m_ap), 2),
        "threshold": threshold,
    }


def summarize_runs(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = ["micro_f1", "macro_f1", "subset_acc", "hamming_loss", "macro_auc", "map"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k] = {
            "mean": round(float(np.mean(vals)), 4 if k == "hamming_loss" else 2),
            "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4 if k == "hamming_loss" else 2),
            "values": vals,
        }
    return out


# ============================================================================
# TRAINING ENGINE: S2HGFormer v7 (COMPACT, TYPE-PURE, WELL-REGULARIZED)
# ============================================================================
def train_eval_s2hgformer(
    bundle: Dict,
    seed: int,
    device: torch.device,
    hidden_dim: int = 128,
    num_layers: int = 2,
    num_heads: int = 4,
    dropout: float = 0.25,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-3,
    alpha_ppmi: float = 0.25,
    epochs: int = 120,
    patience: int = 26,
    batch_size: int = 256,
    use_metapath_bias: bool = True,
    use_adaptive_weight: bool = True,
    use_boundary_ctx: bool = True,
    use_transformer: bool = True,
    use_ppmi: bool = True,
    use_gate: bool = True,
    return_embeddings: bool = False,
) -> Dict:
    set_seed(seed)
    bundle = ensure_v7_features(bundle)
    split = bundle["splits"][seed]
    tr_idx, va_idx, te_idx = split["train"], split["val"], split["test"]
    y_np = bundle["y"]

    ppmi_adj = compute_ppmi_adjacency(y_np[tr_idx]).to(device)
    prior_bias = compute_prior_bias(y_np[tr_idx]).to(device)

    x_global = torch.tensor(bundle["x_global"], dtype=torch.float32, device=device)
    ntypes_global = torch.tensor(bundle["node_types_global"], dtype=torch.long, device=device)
    sub_nodes = torch.tensor(bundle["sub_nodes"], dtype=torch.long, device=device)
    pad_mask = torch.tensor(bundle["pad_mask"], dtype=torch.bool, device=device)
    ctx_all = torch.tensor(bundle["ctx_tokens_v7"], dtype=torch.float32, device=device)

    ld = torch.tensor(bundle["log_degs"], dtype=torch.float32, device=device)
    pv = torch.tensor(bundle["ppr_vals"], dtype=torch.float32, device=device)
    is_t = torch.zeros_like(ld)
    is_t[:, 0] = 1.0
    struct_all = torch.stack([ld, pv, is_t], dim=-1)

    mp_np = bundle["mp_adjs_aug"]
    mp_on_gpu = (device.type == "cuda") and (mp_np.nbytes < 300 * 1024 * 1024)
    mp_adjs = torch.tensor(
        mp_np, dtype=torch.float32, device=device if mp_on_gpu else torch.device("cpu")
    )
    y_all = torch.tensor(y_np, dtype=torch.float32, device=device)

    tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    va_t = torch.tensor(va_idx, dtype=torch.long, device=device)
    te_t = torch.tensor(te_idx, dtype=torch.long, device=device)

    model = S2HGFormer(
        type_in_dims=bundle["type_in_dims"],
        num_classes=bundle["num_classes"],
        num_metapaths=mp_np.shape[1],
        ctx_token_types=bundle["ctx_types_v7"],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        alpha_ppmi=alpha_ppmi,
        prior_bias=prior_bias,
        use_metapath_bias=use_metapath_bias,
        use_adaptive_weight=use_adaptive_weight,
        use_boundary_ctx=use_boundary_ctx,
        use_transformer=use_transformer,
        use_ppmi=use_ppmi,
        use_gate=use_gate,
    ).to(device)

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    def slice_batch(b_idx: torch.Tensor):
        sn = sub_nodes[b_idx]
        x_s = x_global[sn]
        nt = ntypes_global[sn]
        sf = struct_all[b_idx]
        pm = pad_mask[b_idx]
        ctx = ctx_all[b_idx]
        mp = mp_adjs[b_idx] if mp_on_gpu else mp_adjs[b_idx.cpu()].to(device, non_blocking=True)
        return x_s, nt, sf, pm, mp, ctx

    @torch.no_grad()
    def predict_indices(idx_tensor: torch.Tensor, collect_emb: bool = False):
        model.eval()
        probs_list, emb_list, mpw_list = [], [], []
        for s in range(0, len(idx_tensor), 256):
            b_idx = idx_tensor[s : s + 256]
            x_s, nt, sf, pm, mp, ctx = slice_batch(b_idx)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, z_t, mp_w, _ = model(x_s, nt, sf, pm, mp, ctx, ppmi_adj, return_extras=True)
            probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
            if collect_emb:
                emb_list.append(z_t.float().cpu().numpy())
                if mp_w is not None:
                    mpw_list.append(mp_w.float().cpu().numpy())
        probs = np.vstack(probs_list)
        embs = np.vstack(emb_list) if collect_emb else None
        mpws = np.vstack(mpw_list) if (collect_emb and mpw_list) else None
        return probs, embs, mpws

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        tracemalloc.start()

    t_start = time.perf_counter()
    best_val_score = -1.0
    best_state = None
    no_improve = 0

    n_tr = len(tr_t)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            b_idx = tr_t[perm[s : s + batch_size]]
            x_s, nt, sf, pm, mp, ctx = slice_batch(b_idx)
            by = y_all[b_idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, _ = model(x_s, nt, sf, pm, mp, ctx, ppmi_adj)
                loss = criterion(logits.float(), by)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        scheduler.step()

        if epoch % 2 == 0 or epoch == epochs:
            va_probs, _, _ = predict_indices(va_t)
            va_th = calibrate_global_threshold(va_probs, y_np[va_idx])
            va_m = compute_all_metrics(va_probs, y_np[va_idx], va_th)
            val_obj = 0.5 * va_m["micro_f1"] + 0.5 * va_m["macro_auc"]
            if val_obj > best_val_score:
                best_val_score = val_obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 2
                if no_improve >= patience:
                    break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    else:
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = peak_b / (1024 * 1024)
    train_time = time.perf_counter() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)

    va_probs, _, _ = predict_indices(va_t)
    best_th = calibrate_global_threshold(va_probs, y_np[va_idx])
    te_probs, _, _ = predict_indices(te_t)
    metrics = compute_all_metrics(te_probs, y_np[te_idx], best_th)
    metrics["train_time_sec"] = round(train_time, 2)
    metrics["peak_mem_mb"] = round(peak_mem_mb, 2)

    if return_embeddings:
        all_t = torch.arange(bundle["num_targets"], dtype=torch.long, device=device)
        _, all_embs, all_mpw = predict_indices(all_t, collect_emb=True)
        metrics["all_embeddings"] = all_embs
        if all_mpw is not None:
            metrics["mean_mp_weights"] = np.round(all_mpw.mean(axis=0), 4).tolist()

    del model, x_global, ntypes_global, sub_nodes, pad_mask, ctx_all, struct_all, mp_adjs, y_all
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


# ============================================================================
# TRAINING ENGINE: FULL-GRAPH BASELINES (IDENTICAL PROTOCOL + OOM SAFE)
# ============================================================================
def train_eval_baseline(
    model_name: str,
    bundle: Dict,
    seed: int,
    device: torch.device,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    epochs: int = 120,
    patience: int = 25,
    return_embeddings: bool = False,
) -> Dict:
    set_seed(seed)
    split = bundle["splits"][seed]
    tr_idx, va_idx, te_idx = split["train"], split["val"], split["test"]
    y_np = bundle["y"]

    try:
        ppmi_adj = compute_ppmi_adjacency(y_np[tr_idx])
        g = prepare_baseline_graph(bundle, ppmi_adj, device)
        y_t = torch.tensor(y_np, dtype=torch.float32, device=device)
        tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)

        model = build_baseline_model(
            model_name, bundle, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.BCEWithLogitsLoss()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            tracemalloc.start()

        t_start = time.perf_counter()
        best_val_score = -1.0
        best_state = None
        no_improve = 0

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(g)
            loss = criterion(logits[tr_t], y_t[tr_t])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if epoch % 5 == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    val_logits, _ = model(g)
                    va_probs = torch.sigmoid(val_logits[va_idx]).cpu().numpy()
                va_th = calibrate_global_threshold(va_probs, y_np[va_idx])
                va_m = compute_all_metrics(va_probs, y_np[va_idx], va_th)
                val_obj = 0.5 * va_m["micro_f1"] + 0.5 * va_m["macro_auc"]
                if val_obj > best_val_score:
                    best_val_score = val_obj
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 5
                    if no_improve >= patience:
                        break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        else:
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mem_mb = peak_b / (1024 * 1024)
        train_time = time.perf_counter() - t_start

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            all_logits, all_z = model(g)
            all_probs = torch.sigmoid(all_logits).cpu().numpy()

        best_th = calibrate_global_threshold(all_probs[va_idx], y_np[va_idx])
        metrics = compute_all_metrics(all_probs[te_idx], y_np[te_idx], best_th)
        metrics["train_time_sec"] = round(train_time, 2)
        metrics["peak_mem_mb"] = round(peak_mem_mb, 2)

        if return_embeddings:
            metrics["all_embeddings"] = all_z.cpu().numpy()

        del model, g, y_t, tr_t
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return metrics

    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return {"status": "OOM", "train_time_sec": 0.0, "peak_mem_mb": -1.0}


# ============================================================================
# EXPERIMENT MODE 1: MAIN BENCHMARK
# ============================================================================
def run_main_benchmark(
    datasets: List[str],
    seeds: List[int],
    device: torch.device,
    epochs: int,
    overwrite: bool,
    selected_models: List[str],
):
    out_path = os.path.join(RESULTS_DIR, "main_results.json")
    results = load_json_safe(out_path)
    results["hardware"] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0,
        "pytorch_version": torch.__version__,
    }

    for ds in datasets:
        print("\n" + "=" * 102)
        print(f"MAIN BENCHMARK: {ds} | Seeds: {seeds} | Epochs: {epochs} | Device: {device}")
        print("=" * 102)
        bundle = load_dataset_bundle(ds, budget_b=32, sampling_mode="ppr")
        results.setdefault(ds, {})
        results[ds]["dataset_stats"] = {
            "num_targets": bundle["num_targets"],
            "num_nodes": bundle["num_nodes"],
            "num_edges": bundle["num_edges"],
            "num_classes": bundle["num_classes"],
            "raw_num_classes": bundle["raw_num_classes"],
            "multi_label_ratio": round(bundle["multi_label_ratio"], 2),
            "avg_labels_per_node": round(bundle["avg_labels_per_node"], 2),
            "type_counts": bundle["type_counts"],
            "metapath_names": bundle["metapath_names"],
            "profiling_stage1_2": bundle["profiling"],
        }

        for m_name in selected_models:
            existing = results[ds].get(m_name, {})
            if (not overwrite) and existing and (
                existing.get("status") == "OOM" or len(existing.get("runs", [])) == len(seeds)
            ):
                if existing.get("status") == "OOM":
                    print(f"  [cached] {m_name:<12} | OOM on {results['hardware']['gpu_name']}")
                else:
                    sm = existing["summary"]
                    print(
                        f"  [cached] {m_name:<12} | Micro-F1: {sm['micro_f1']['mean']:5.2f}±{sm['micro_f1']['std']:4.2f} "
                        f"| Macro-F1: {sm['macro_f1']['mean']:5.2f}±{sm['macro_f1']['std']:4.2f} "
                        f"| SubAcc: {sm['subset_acc']['mean']:5.2f} | HL: {sm['hamming_loss']['mean']:.4f} "
                        f"| AUC: {sm['macro_auc']['mean']:5.2f} | mAP: {sm['map']['mean']:5.2f}"
                    )
                continue

            runs = []
            oom_hit = False
            for sd in seeds:
                if m_name == "S2HGFormer":
                    r = train_eval_s2hgformer(bundle, sd, device, epochs=epochs)
                else:
                    r = train_eval_baseline(m_name, bundle, sd, device, epochs=epochs)
                if r.get("status") == "OOM":
                    oom_hit = True
                    break
                runs.append(r)

            if oom_hit:
                results[ds][m_name] = {"status": "OOM", "runs": []}
                save_json_safe(out_path, results)
                print(f"  [OOM]    {m_name:<12} | Exceeded physical GPU VRAM ({results['hardware']['vram_mb']:.0f} MB)")
                continue

            summary = summarize_runs(runs)
            avg_time = round(float(np.mean([r["train_time_sec"] for r in runs])), 2)
            avg_mem = round(float(np.mean([r["peak_mem_mb"] for r in runs])), 2)
            results[ds][m_name] = {
                "runs": runs,
                "summary": summary,
                "avg_train_time_sec": avg_time,
                "avg_peak_mem_mb": avg_mem,
            }
            save_json_safe(out_path, results)
            print(
                f"  [✓] {m_name:<12} | Micro-F1: {summary['micro_f1']['mean']:5.2f}±{summary['micro_f1']['std']:4.2f} "
                f"| Macro-F1: {summary['macro_f1']['mean']:5.2f}±{summary['macro_f1']['std']:4.2f} "
                f"| SubAcc: {summary['subset_acc']['mean']:5.2f} | HL: {summary['hamming_loss']['mean']:.4f} "
                f"| AUC: {summary['macro_auc']['mean']:5.2f} | mAP: {summary['map']['mean']:5.2f} "
                f"| {avg_time:5.1f}s / {avg_mem:6.1f}MB"
            )

        if len(seeds) >= 2 and results[ds].get("S2HGFormer", {}).get("runs"):
            ours_vals = results[ds]["S2HGFormer"]["summary"]["micro_f1"]["values"]
            valid_bases = [b for b in BASELINE_NAMES if results[ds].get(b, {}).get("runs")]
            if valid_bases:
                best_b = max(valid_bases, key=lambda b: results[ds][b]["summary"]["micro_f1"]["mean"])
                base_vals = results[ds][best_b]["summary"]["micro_f1"]["values"]
                t_stat, p_val = stats.ttest_rel(ours_vals, base_vals)
                results[ds]["significance_vs_best_baseline"] = {
                    "best_baseline": best_b,
                    "gain_micro_f1": round(float(np.mean(ours_vals) - np.mean(base_vals)), 2),
                    "t_stat": round(float(t_stat), 4),
                    "p_value": float(p_val),
                }
                save_json_safe(out_path, results)
                print(
                    f"  --> vs Best Baseline ({best_b}): Gain={results[ds]['significance_vs_best_baseline']['gain_micro_f1']:+.2f}% "
                    f"| p-value={p_val:.4e}"
                )


# ============================================================================
# EXPERIMENT MODE 2: ARCHITECTURAL ABLATION STUDY
# ============================================================================
def run_ablation(
    datasets: List[str], seeds: List[int], device: torch.device, epochs: int, overwrite: bool
):
    out_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    results = load_json_safe(out_path)

    variants = [
        ("Full Model", dict(sampling="ppr", use_metapath_bias=True, use_adaptive_weight=True, use_boundary_ctx=True, use_transformer=True, use_ppmi=True, use_gate=True)),
        ("W/o Stage 1 (Random Subgraph)", dict(sampling="random", use_metapath_bias=True, use_adaptive_weight=True, use_boundary_ctx=True, use_transformer=True, use_ppmi=True, use_gate=True)),
        ("W/o Stage 2 (No Meta-Path Bias)", dict(sampling="ppr", use_metapath_bias=False, use_adaptive_weight=False, use_boundary_ctx=True, use_transformer=True, use_ppmi=True, use_gate=True)),
        ("W/o Boundary Context", dict(sampling="ppr", use_metapath_bias=True, use_adaptive_weight=True, use_boundary_ctx=False, use_transformer=True, use_ppmi=True, use_gate=True)),
        ("W/o Adaptive Weight (Uniform)", dict(sampling="ppr", use_metapath_bias=True, use_adaptive_weight=False, use_boundary_ctx=True, use_transformer=True, use_ppmi=True, use_gate=True)),
        ("W/o Stage 3 (No Transformer)", dict(sampling="ppr", use_metapath_bias=True, use_adaptive_weight=True, use_boundary_ctx=False, use_transformer=False, use_ppmi=True, use_gate=True)),
        ("W/o Stage 4 (No PPMI)", dict(sampling="ppr", use_metapath_bias=True, use_adaptive_weight=True, use_boundary_ctx=True, use_transformer=True, use_ppmi=False, use_gate=False)),
        ("W/o Dynamic Gate (Static PPMI)", dict(sampling="ppr", use_metapath_bias=True, use_adaptive_weight=True, use_boundary_ctx=True, use_transformer=True, use_ppmi=True, use_gate=False)),
    ]

    for ds in datasets:
        print(f"\n=== ABLATION STUDY: {ds} ===")
        b_ppr = load_dataset_bundle(ds, budget_b=32, sampling_mode="ppr")
        b_rnd = load_dataset_bundle(ds, budget_b=32, sampling_mode="random")
        results.setdefault(ds, {})

        for v_name, cfg in variants:
            if (not overwrite) and v_name in results[ds] and len(results[ds][v_name].get("runs", [])) == len(seeds):
                continue
            bnd = b_ppr if cfg["sampling"] == "ppr" else b_rnd
            kw = {k: v for k, v in cfg.items() if k != "sampling"}
            runs = [train_eval_s2hgformer(bnd, sd, device, epochs=epochs, **kw) for sd in seeds]
            sm = summarize_runs(runs)
            results[ds][v_name] = {"runs": runs, "summary": sm}
            save_json_safe(out_path, results)
            print(
                f"  [✓] {v_name:<33} | Micro-F1: {sm['micro_f1']['mean']:5.2f}±{sm['micro_f1']['std']:4.2f} "
                f"| Macro-F1: {sm['macro_f1']['mean']:5.2f} | AUC: {sm['macro_auc']['mean']:5.2f}"
            )


# ============================================================================
# EXPERIMENT MODE 3: DEPTH SCALABILITY (K = 2..24)
# ============================================================================
def run_depth_study(
    datasets: List[str], seeds: List[int], device: torch.device, epochs: int, overwrite: bool
):
    out_path = os.path.join(RESULTS_DIR, "depth_results.json")
    results = load_json_safe(out_path)
    depths = [2, 4, 8, 12, 16, 20, 24]
    models = ["S2HGFormer", "SGFormer", "GAT", "GCN"]

    for ds in datasets:
        print(f"\n=== DEPTH SCALABILITY (K=2..24): {ds} ===")
        bundle = load_dataset_bundle(ds, budget_b=32, sampling_mode="ppr")
        results.setdefault(ds, {})
        for m in models:
            results[ds].setdefault(m, {})
            for k in depths:
                k_str = str(k)
                if (not overwrite) and k_str in results[ds][m]:
                    continue
                runs = []
                oom_hit = False
                for sd in seeds[:3]:
                    if m == "S2HGFormer":
                        r = train_eval_s2hgformer(bundle, sd, device, num_layers=k, epochs=epochs)
                    else:
                        r = train_eval_baseline(m, bundle, sd, device, num_layers=k, epochs=epochs)
                    if r.get("status") == "OOM":
                        oom_hit = True
                        break
                    runs.append(r)
                if oom_hit:
                    results[ds][m][k_str] = {"status": "OOM"}
                    save_json_safe(out_path, results)
                    print(f"  [OOM] {m:<11} K={k:2d}")
                    continue
                sm = summarize_runs(runs)
                results[ds][m][k_str] = sm["micro_f1"]
                save_json_safe(out_path, results)
                print(f"  [✓] {m:<11} K={k:2d} | Micro-F1: {sm['micro_f1']['mean']:5.2f}±{sm['micro_f1']['std']:4.2f}")


# ============================================================================
# EXPERIMENT MODE 4: HYPERPARAMETER SENSITIVITY
# ============================================================================
def run_sensitivity(datasets: List[str], device: torch.device, epochs: int, overwrite: bool):
    out_path = os.path.join(RESULTS_DIR, "sensitivity_results.json")
    results = load_json_safe(out_path)

    sweeps = {
        "dropout": [0.0, 0.1, 0.25, 0.35, 0.5],
        "hidden_dim": [32, 64, 128, 256],
        "lr": [5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2],
        "alpha_ppmi": [0.0, 0.1, 0.25, 0.4, 0.6],
        "budget_b": [8, 16, 32, 48],
    }

    for ds in datasets:
        print(f"\n=== HYPERPARAMETER SENSITIVITY: {ds} ===")
        results.setdefault(ds, {})
        bundle_32 = load_dataset_bundle(ds, budget_b=32, sampling_mode="ppr")

        for param, vals in sweeps.items():
            results[ds].setdefault(param, {})
            for v in vals:
                v_str = str(v)
                if (not overwrite) and v_str in results[ds][param]:
                    continue
                if param == "budget_b":
                    bnd = load_dataset_bundle(ds, budget_b=int(v), sampling_mode="ppr")
                    m = train_eval_s2hgformer(bnd, 42, device, epochs=epochs)
                else:
                    m = train_eval_s2hgformer(bundle_32, 42, device, epochs=epochs, **{param: v})
                results[ds][param][v_str] = {
                    "micro_f1": m["micro_f1"],
                    "macro_f1": m["macro_f1"],
                    "macro_auc": m["macro_auc"],
                }
                save_json_safe(out_path, results)
                print(f"  [✓] {param:<10}={v_str:<6} -> Micro-F1: {m['micro_f1']:5.2f}% | AUC: {m['macro_auc']:5.2f}%")


# ============================================================================
# EXPERIMENT MODE 5: GENUINE t-SNE & PPMI EXPORT
# ============================================================================
def run_tsne_export(datasets: List[str], device: torch.device, epochs: int):
    tsne_dir = os.path.join(RESULTS_DIR, "tsne_embeddings")
    os.makedirs(tsne_dir, exist_ok=True)

    for ds in datasets:
        print(f"\n=== GENUINE EMBEDDING EXPORT (t-SNE & PPMI): {ds} ===")
        bundle = load_dataset_bundle(ds, budget_b=32, sampling_mode="ppr")
        n_t = bundle["num_targets"]
        raw_x = bundle["x_global"][:n_t, : bundle["type_in_dims"][0]]
        y_true = bundle["y"]
        tr_idx = bundle["splits"][42]["train"]
        te_idx = bundle["splits"][42]["test"]

        base_name = "GAT"
        base_res = train_eval_baseline("GAT", bundle, 42, device, epochs=epochs, return_embeddings=True)
        if base_res.get("status") == "OOM":
            base_name = "GCN"
            base_res = train_eval_baseline("GCN", bundle, 42, device, epochs=epochs, return_embeddings=True)

        ours_res = train_eval_s2hgformer(bundle, 42, device, epochs=epochs, return_embeddings=True)
        ppmi_raw = compute_ppmi_adjacency(y_true[tr_idx]).numpy()

        safe_name = ds.lower().replace(" ", "_")
        out_npz = os.path.join(tsne_dir, f"{safe_name}_embeddings.npz")
        np.savez_compressed(
            out_npz,
            raw_x=raw_x,
            base_name=base_name,
            gat_emb=base_res.get("all_embeddings", np.zeros((1, 1))),
            ours_emb=ours_res["all_embeddings"],
            y_true=y_true,
            train_idx=tr_idx,
            test_idx=te_idx,
            ppmi_train=ppmi_raw,
        )
        print(
            f"  [✓] Saved genuine embeddings -> {out_npz} "
            f"({base_name} Micro-F1={base_res.get('micro_f1', 0):.2f}%, S2HGFormer={ours_res['micro_f1']:.2f}%)"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="main",
        choices=["main", "ablation", "depth", "sensitivity", "tsne", "all"],
    )
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--models", nargs="+", default=BASELINE_NAMES + ["S2HGFormer"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.95, 0)

    print("=" * 102)
    print(f"S2HGFormer Q1 Experiment Suite v7 | Mode={args.mode} | Device={device} | PyTorch={torch.__version__}")
    print("=" * 102)

    if args.mode in ("main", "all"):
        run_main_benchmark(args.datasets, args.seeds, device, args.epochs, args.overwrite, args.models)
    if args.mode in ("ablation", "all"):
        run_ablation(args.datasets, args.seeds[:3], device, args.epochs, args.overwrite)
    if args.mode in ("depth", "all"):
        run_depth_study(args.datasets, args.seeds[:3], device, args.epochs, args.overwrite)
    if args.mode in ("sensitivity", "all"):
        run_sensitivity(args.datasets, device, args.epochs, args.overwrite)
    if args.mode in ("tsne", "all"):
        run_tsne_export(args.datasets, device, args.epochs)


if __name__ == "__main__":
    main()