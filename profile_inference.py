# profile_inference.py
import gc
import os
import time
import numpy as np
import torch

from baselines import build_baseline_model
from datasets import ALL_DATASETS, load_dataset_bundle
from run_experiments import RESULTS_DIR, ensure_v7_features, save_json_safe
from s2hgformer import S2HGFormer, compute_ppmi_adjacency, compute_prior_bias


def profile_single_dataset(
    ds_name: str,
    device: torch.device,
    batch_size: int = 256,
    warmup_runs: int = 5,
    measure_runs: int = 20,
):
    bundle = load_dataset_bundle(ds_name, budget_b=32, sampling_mode="ppr")
    bundle = ensure_v7_features(bundle)

    split = bundle["splits"][42]
    tr_idx, te_idx = split["train"], split["test"]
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
    te_t = torch.tensor(te_idx, dtype=torch.long, device=device)

    model = S2HGFormer(
        type_in_dims=bundle["type_in_dims"],
        num_classes=bundle["num_classes"],
        num_metapaths=mp_np.shape[1],
        ctx_token_types=bundle["ctx_types_v7"],
        hidden_dim=128,
        num_layers=2,
        num_heads=4,
        dropout=0.25,
        alpha_ppmi=0.25,
        prior_bias=prior_bias,
    ).to(device)
    model.eval()

    s2_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Count HGT params on CPU (OOM-free) for reference comparison
    hgt_cpu = build_baseline_model("HGT", bundle, hidden_dim=128, dropout=0.2)
    hgt_params = sum(p.numel() for p in hgt_cpu.parameters() if p.requires_grad)
    del hgt_cpu

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    def run_pass():
        for s in range(0, len(te_t), batch_size):
            b_idx = te_t[s : s + batch_size]
            sn = sub_nodes[b_idx]
            x_s = x_global[sn]
            nt = ntypes_global[sn]
            sf = struct_all[b_idx]
            pm = pad_mask[b_idx]
            ctx = ctx_all[b_idx]
            mp = mp_adjs[b_idx] if mp_on_gpu else mp_adjs[b_idx.cpu()].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _ = model(x_s, nt, sf, pm, mp, ctx, ppmi_adj)

    with torch.no_grad():
        for _ in range(warmup_runs):
            run_pass()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        times_ms = []
        for _ in range(measure_runs):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            run_pass()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        inf_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else 0.0
        )

    mean_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms, ddof=1))
    n_test = len(te_idx)
    ms_per_1k = (mean_ms / max(n_test, 1)) * 1000.0

    del model, x_global, ntypes_global, sub_nodes, pad_mask, ctx_all, struct_all, mp_adjs, te_t, ppmi_adj, prior_bias
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "num_test_nodes": n_test,
        "s2hgformer_params": s2_params,
        "s2hgformer_params_m": round(s2_params / 1e6, 3),
        "hgt_params": hgt_params,
        "hgt_params_m": round(hgt_params / 1e6, 3),
        "test_inf_ms_mean": round(mean_ms, 2),
        "test_inf_ms_std": round(std_ms, 2),
        "latency_ms_per_1k_nodes": round(ms_per_1k, 2),
        "inf_peak_vram_mb": round(inf_vram_mb, 1),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 102)
    print(f"S2HGFormer Parameter Count & Inference Latency Profiling | Device={device}")
    print("=" * 102)
    print(
        f"{'Dataset':<13} | {'Test N':>6} | {'#Params (Ours)':>14} | {'#Params (HGT)':>13} | "
        f"{'Test Inf (ms)':>15} | {'ms / 1K':>8} | {'Inf VRAM':>9}"
    )
    print("-" * 102)

    all_res = {}
    for ds in ALL_DATASETS:
        r = profile_single_dataset(ds, device)
        all_res[ds] = r
        print(
            f"{ds:<13} | {r['num_test_nodes']:>6,d} | "
            f"{r['s2hgformer_params']:>8,d} ({r['s2hgformer_params_m']:.2f}M) | "
            f"{r['hgt_params_m']:>10.2f}M   | "
            f"{r['test_inf_ms_mean']:>7.2f} ± {r['test_inf_ms_std']:<5.2f} | "
            f"{r['latency_ms_per_1k_nodes']:>8.2f} | {r['inf_peak_vram_mb']:>6.1f} MB"
        )

    out_path = os.path.join(RESULTS_DIR, "inference_profiling.json")
    save_json_safe(out_path, all_res)
    print("=" * 102)
    print(f"[✓] Saved profiling results to: {out_path}")


if __name__ == "__main__":
    main()