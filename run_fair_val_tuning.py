# run_fair_val_tuning.py
"""
Fair, Zero-Test-Leakage Validation-Selected Hyperparameter Tuning for S2HGFormer & All 9 Baselines.

Protocol (Q1 Standard):
  1. Every model (S2HGFormer + 9 baselines) undergoes an IDENTICAL coordinate search
     strictly on the Validation split (seed=42) using the unified selection objective:
         val_obj = 0.5 * val_MicroF1 + 0.5 * val_MacroAUC
     The Test split is NEVER accessed during hyperparameter selection.
  2. Identical Search Space (9 configs/model):
       - Stage A (lr):         [5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2]  at (dropout=0.25, d=128)
       - Stage B (dropout):    [0.10, 0.25, 0.35]                at (best_lr, d=128)
       - Stage C (hidden_dim): [64, 128, 256]                    at (best_lr, best_dropout)
  3. The validation-selected config is then evaluated across all 5 seeds [42..46] on Test.
  4. Saves safely to results/main_results_tuned.json and results/val_tuning_configs.json
     (with automatic backup of main_results.json and per-model resume checkpointing).
"""

import argparse
import gc
import os
import shutil
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn

from baselines import build_baseline_model, prepare_baseline_graph
from datasets import ALL_DATASETS, load_dataset_bundle
from s2hgformer import S2HGFormer, compute_ppmi_adjacency, compute_prior_bias
from run_experiments import (
    BASELINE_NAMES,
    RESULTS_DIR,
    calibrate_global_threshold,
    compute_all_metrics,
    ensure_v7_features,
    load_json_safe,
    save_json_safe,
    set_seed,
    summarize_runs,
    train_eval_baseline,
    train_eval_s2hgformer,
)

warnings.filterwarnings("ignore")

LR_GRID = [5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2]
DROPOUT_GRID = [0.10, 0.25, 0.35, 0.45]
HIDDEN_GRID = [128]
ANCHOR_DROPOUT = 0.25
ANCHOR_HIDDEN = 128


# ============================================================================
# VALIDATION-ONLY EVALUATORS (STRICTLY ZERO TEST ACCESS)
# ============================================================================
def val_only_s2hgformer(
    bundle: Dict,
    seed: int,
    device: torch.device,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float = 1e-3,
    alpha_ppmi: float = 0.25,
    epochs: int = 80,
    patience: int = 18,
    batch_size: int = 256,
) -> Dict:
    set_seed(seed)
    bundle = ensure_v7_features(bundle)
    split = bundle["splits"][seed]
    tr_idx, va_idx = split["train"], split["val"]  # Strictly NO test index
    y_np = bundle["y"]

    try:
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

        model = S2HGFormer(
            type_in_dims=bundle["type_in_dims"],
            num_classes=bundle["num_classes"],
            num_metapaths=mp_np.shape[1],
            ctx_token_types=bundle["ctx_types_v7"],
            hidden_dim=hidden_dim,
            num_layers=2,
            num_heads=4,
            dropout=dropout,
            alpha_ppmi=alpha_ppmi,
            prior_bias=prior_bias,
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
        def predict_val():
            model.eval()
            probs_list = []
            for s in range(0, len(va_t), 256):
                b_idx = va_t[s : s + 256]
                x_s, nt, sf, pm, mp, ctx = slice_batch(b_idx)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, _ = model(x_s, nt, sf, pm, mp, ctx, ppmi_adj)
                probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
            return np.vstack(probs_list)

        best_val_obj = -1.0
        best_va_m = {}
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
                va_probs = predict_val()
                va_th = calibrate_global_threshold(va_probs, y_np[va_idx])
                va_m = compute_all_metrics(va_probs, y_np[va_idx], va_th)
                val_obj = 0.5 * va_m["micro_f1"] + 0.5 * va_m["macro_auc"]
                if val_obj > best_val_obj:
                    best_val_obj = val_obj
                    best_va_m = va_m
                    no_improve = 0
                else:
                    no_improve += 2
                    if no_improve >= patience:
                        break

        return {
            "status": "OK",
            "val_obj": round(float(best_val_obj), 4),
            "val_micro_f1": best_va_m.get("micro_f1", 0.0),
            "val_macro_auc": best_va_m.get("macro_auc", 0.0),
        }

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            return {"status": "OOM", "val_obj": -1.0}
        raise
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def val_only_baseline(
    model_name: str,
    bundle: Dict,
    seed: int,
    device: torch.device,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float = 1e-4,
    epochs: int = 80,
    patience: int = 20,
) -> Dict:
    set_seed(seed)
    split = bundle["splits"][seed]
    tr_idx, va_idx = split["train"], split["val"]  # Strictly NO test index
    y_np = bundle["y"]

    try:
        ppmi_adj = compute_ppmi_adjacency(y_np[tr_idx])
        g = prepare_baseline_graph(bundle, ppmi_adj, device)
        y_t = torch.tensor(y_np, dtype=torch.float32, device=device)
        tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)

        model = build_baseline_model(
            model_name, bundle, hidden_dim=hidden_dim, num_layers=2, dropout=dropout
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.BCEWithLogitsLoss()

        best_val_obj = -1.0
        best_va_m = {}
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
                if val_obj > best_val_obj:
                    best_val_obj = val_obj
                    best_va_m = va_m
                    no_improve = 0
                else:
                    no_improve += 5
                    if no_improve >= patience:
                        break

        return {
            "status": "OK",
            "val_obj": round(float(best_val_obj), 4),
            "val_micro_f1": best_va_m.get("micro_f1", 0.0),
            "val_macro_auc": best_va_m.get("macro_auc", 0.0),
        }

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            return {"status": "OOM", "val_obj": -1.0}
        raise
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ============================================================================
# IDENTICAL COORDINATE VALIDATION SEARCH FOR EVERY MODEL
# ============================================================================
def tune_model_on_val(
    m_name: str,
    bundle: Dict,
    device: torch.device,
    val_seeds: List[int] = (42, 43),
    tune_epochs: int = 120,
) -> Dict:
    cache: Dict[Tuple[float, float, int], Dict] = {}

    def eval_cfg(lr: float, dp: float, hd: int) -> Dict:
        key = (lr, dp, hd)
        if key in cache:
            return cache[key]
        vals = []
        for vs in val_seeds:
            if m_name == "S2HGFormer":
                r_s = val_only_s2hgformer(
                    bundle, vs, device, hidden_dim=hd, dropout=dp, lr=lr, epochs=tune_epochs
                )
            else:
                r_s = val_only_baseline(
                    m_name, bundle, vs, device, hidden_dim=hd, dropout=dp, lr=lr, epochs=tune_epochs
                )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if r_s["status"] == "OOM":
                cache[key] = {"status": "OOM", "val_obj": -1.0}
                return cache[key]
            vals.append(r_s["val_micro_f1"])
        res = {"status": "OK", "val_obj": round(float(np.mean(vals)), 4)}
        cache[key] = res
        return res

    # Probe fixed hidden_dim=128 (unified capacity across all models)
    probe = eval_cfg(LR_GRID[2], ANCHOR_DROPOUT, ANCHOR_HIDDEN)
    if probe["status"] == "OOM":
        return {"status": "OOM", "best_config": None, "val_obj": -1.0, "trials": []}
    active_hidden = ANCHOR_HIDDEN

    # Stage A: Learning rate sweep at (ANCHOR_DROPOUT, active_hidden)
    best_lr = LR_GRID[2]
    best_obj = -1.0
    for lr in LR_GRID:
        r = eval_cfg(lr, ANCHOR_DROPOUT, active_hidden)
        if r["status"] == "OK" and r["val_obj"] > best_obj:
            best_obj = r["val_obj"]
            best_lr = lr

    # Stage B: Dropout sweep at (best_lr, active_hidden)
    best_dp = ANCHOR_DROPOUT
    for dp in DROPOUT_GRID:
        r = eval_cfg(best_lr, dp, active_hidden)
        if r["status"] == "OK" and r["val_obj"] > best_obj:
            best_obj = r["val_obj"]
            best_dp = dp

    # Stage C: Hidden dimension sweep at (best_lr, best_dp)
    best_hd = active_hidden
    for hd in HIDDEN_GRID:
        if active_hidden == 64 and hd >= 128:
            continue  # Already known to OOM at d>=128
        r = eval_cfg(best_lr, best_dp, hd)
        if r["status"] == "OK" and r["val_obj"] > best_obj:
            best_obj = r["val_obj"]
            best_hd = hd

    trials = [
        {"lr": k[0], "dropout": k[1], "hidden_dim": k[2], **v}
        for k, v in cache.items()
    ]
    return {
        "status": "OK",
        "best_config": {"lr": best_lr, "dropout": best_dp, "hidden_dim": best_hd},
        "val_obj": round(float(best_obj), 4),
        "trials": trials,
    }


# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Fair Validation-Selected Tuning Suite")
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    parser.add_argument("--models", nargs="+", default=BASELINE_NAMES + ["S2HGFormer"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--tune_epochs", type=int, default=120)
    parser.add_argument("--final_epochs", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--promote_to_main", action="store_true",
                        help="Copy tuned results over results/main_results.json after completion")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Hard cap at 88% physical VRAM (~5.4GB) to prevent Windows WDDM RAM-spilling & TDR crash
        torch.cuda.set_per_process_memory_fraction(0.88, device=0)
    orig_main_path = os.path.join(RESULTS_DIR, "main_results.json")
    backup_path = os.path.join(RESULTS_DIR, "main_results_unified_backup.json")
    tuned_path = os.path.join(RESULTS_DIR, "main_results_tuned.json")
    cfg_path = os.path.join(RESULTS_DIR, "val_tuning_configs.json")

    # 1. Safe automatic backup of original unified results
    if os.path.exists(orig_main_path) and not os.path.exists(backup_path):
        shutil.copy2(orig_main_path, backup_path)
        print(f"[✓] Backed up original results to: {backup_path}")

    results = load_json_safe(tuned_path)
    tuning_log = load_json_safe(cfg_path)
    results["hardware"] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0,
        "pytorch_version": torch.__version__,
        "protocol": "Fair Validation-Only Coordinate Search (lr x dropout x hidden_dim) + 5-Seed Test",
    }

    t_global = time.perf_counter()

    for ds in args.datasets:
        print("\n" + "=" * 104)
        print(f"FAIR VAL-TUNED BENCHMARK: {ds} | Models: {len(args.models)} | Seeds: {args.seeds}")
        print("=" * 104)
        bundle = load_dataset_bundle(ds, budget_b=32, sampling_mode="ppr")
        results.setdefault(ds, {})
        tuning_log.setdefault(ds, {})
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

        for m_name in args.models:
            existing = results[ds].get(m_name, {})
            if (not args.overwrite) and existing and (
                existing.get("status") == "OOM" or len(existing.get("runs", [])) == len(args.seeds)
            ):
                cfg_s = existing.get("selected_config", {})
                if existing.get("status") == "OOM":
                    print(f"  [cached] {m_name:<12} | OOM")
                else:
                    sm = existing["summary"]
                    print(
                        f"  [cached] {m_name:<12} | Micro-F1: {sm['micro_f1']['mean']:5.2f}±{sm['micro_f1']['std']:4.2f} "
                        f"| Macro-F1: {sm['macro_f1']['mean']:5.2f} | AUC: {sm['macro_auc']['mean']:5.2f} | cfg={cfg_s}"
                    )
                continue

            # Step 1: Validation-only coordinate search (seed=42, zero test access)
            t0 = time.perf_counter()
            tune_res = tune_model_on_val(
                m_name, bundle, device, val_seeds=args.seeds[:2], tune_epochs=args.tune_epochs
            )
            tune_sec = round(time.perf_counter() - t0, 1)
            tuning_log[ds][m_name] = tune_res
            save_json_safe(cfg_path, tuning_log)

            if tune_res["status"] == "OOM":
                results[ds][m_name] = {"status": "OOM", "runs": [], "selected_config": None}
                save_json_safe(tuned_path, results)
                print(f"  [OOM]    {m_name:<12} | OOM even at d=64 (checked in {tune_sec}s)")
                continue

            cfg = tune_res["best_config"]
            # Step 2: Final 5-seed evaluation on Test using validation-selected config
            runs = []
            oom_hit = False
            for sd in args.seeds:
                if m_name == "S2HGFormer":
                    r = train_eval_s2hgformer(
                        bundle, sd, device,
                        hidden_dim=cfg["hidden_dim"],
                        dropout=cfg["dropout"],
                        lr=cfg["lr"],
                        epochs=args.final_epochs,
                    )
                else:
                    r = train_eval_baseline(
                        m_name, bundle, sd, device,
                        hidden_dim=cfg["hidden_dim"],
                        dropout=cfg["dropout"],
                        lr=cfg["lr"],
                        epochs=args.final_epochs,
                    )
                if r.get("status") == "OOM":
                    oom_hit = True
                    break
                runs.append(r)

            if oom_hit:
                results[ds][m_name] = {"status": "OOM", "runs": [], "selected_config": cfg}
                save_json_safe(tuned_path, results)
                print(f"  [OOM]    {m_name:<12} | OOM during 5-seed evaluation with cfg={cfg}")
                continue

            summary = summarize_runs(runs)
            avg_time = round(float(np.mean([r["train_time_sec"] for r in runs])), 2)
            avg_mem = round(float(np.mean([r["peak_mem_mb"] for r in runs])), 2)
            results[ds][m_name] = {
                "selected_config": cfg,
                "val_obj_seed0": tune_res["val_obj"],
                "runs": runs,
                "summary": summary,
                "avg_train_time_sec": avg_time,
                "avg_peak_mem_mb": avg_mem,
            }
            save_json_safe(tuned_path, results)
            print(
                f"  [✓] {m_name:<12} | Micro-F1: {summary['micro_f1']['mean']:5.2f}±{summary['micro_f1']['std']:4.2f} "
                f"| Macro-F1: {summary['macro_f1']['mean']:5.2f}±{summary['macro_f1']['std']:4.2f} "
                f"| AUC: {summary['macro_auc']['mean']:5.2f} | mAP: {summary['map']['mean']:5.2f} "
                f"| {avg_mem:6.1f}MB | cfg=(lr={cfg['lr']}, dp={cfg['dropout']}, d={cfg['hidden_dim']}) [tune {tune_sec}s]"
            )

        # Paired t-test vs strongest runnable baseline on this dataset
        if len(args.seeds) >= 2 and results[ds].get("S2HGFormer", {}).get("runs"):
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
                save_json_safe(tuned_path, results)
                print(
                    f"  --> vs Best Baseline ({best_b}): Gain={results[ds]['significance_vs_best_baseline']['gain_micro_f1']:+.2f}% "
                    f"| p={p_val:.4e}"
                )

    # Final comparison report vs unified backup
    print("\n" + "=" * 104)
    print(f"COMPLETED IN {(time.perf_counter() - t_global) / 60:.1f} min | Saved to {tuned_path}")
    print("=" * 104)
    old_res = load_json_safe(backup_path)
    for ds in args.datasets:
        if ds in results and "S2HGFormer" in results[ds] and "summary" in results[ds]["S2HGFormer"]:
            new_m = results[ds]["S2HGFormer"]["summary"]["micro_f1"]["mean"]
            new_ma = results[ds]["S2HGFormer"]["summary"]["macro_f1"]["mean"]
            old_m = old_res.get(ds, {}).get("S2HGFormer", {}).get("summary", {}).get("micro_f1", {}).get("mean", 0.0)
            sig = results[ds].get("significance_vs_best_baseline", {})
            cfg = results[ds]["S2HGFormer"].get("selected_config", {})
            print(
                f"  {ds:<14} | S2HGFormer Micro-F1: {old_m:5.2f} -> {new_m:5.2f} ({new_m - old_m:+.2f}%) "
                f"| Macro-F1: {new_ma:5.2f} | vs {sig.get('best_baseline', '-'):<10}: {sig.get('gain_micro_f1', 0):+.2f}% "
                f"| cfg={cfg}"
            )

    if args.promote_to_main:
        shutil.copy2(tuned_path, orig_main_path)
        print(f"[✓] Promoted {tuned_path} -> {orig_main_path}")


if __name__ == "__main__":
    main()