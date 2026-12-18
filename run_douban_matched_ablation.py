# run_douban_matched_ablation.py
import os
import torch

from datasets import load_dataset_bundle
from run_experiments import (
    RESULTS_DIR,
    save_json_safe,
    summarize_runs,
    train_eval_s2hgformer,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.95, 0)

    bundle = load_dataset_bundle("Douban Movie", budget_b=32, sampling_mode="ppr")
    seeds = [42, 43, 44]

    variants = [
        (
            "Full Model (lr=5e-4, p=0.35)",
            dict(use_boundary_ctx=True, use_transformer=True, use_ppmi=True, use_gate=True),
        ),
        (
            "W/o Stage 3 (No Transformer)",
            dict(use_boundary_ctx=False, use_transformer=False, use_ppmi=True, use_gate=True),
        ),
        (
            "W/o Stage 4 (No PPMI)",
            dict(use_boundary_ctx=True, use_transformer=True, use_ppmi=False, use_gate=False),
        ),
    ]

    print("=" * 98)
    print("DOUBAN MOVIE MATCHED-HYPERPARAMETER ABLATION (lr=5e-4, dropout=0.35, seeds=42..44)")
    print("=" * 98)

    results = {}
    for name, kw in variants:
        runs = [
            train_eval_s2hgformer(
                bundle,
                sd,
                device,
                hidden_dim=128,
                num_layers=2,
                num_heads=4,
                dropout=0.35,
                lr=5e-4,
                weight_decay=1e-3,
                alpha_ppmi=0.25,
                epochs=120,
                patience=26,
                batch_size=256,
                **kw,
            )
            for sd in seeds
        ]
        sm = summarize_runs(runs)
        results[name] = {"runs": runs, "summary": sm}
        print(
            f"  [✓] {name:<30} | Micro-F1: {sm['micro_f1']['mean']:5.2f}±{sm['micro_f1']['std']:4.2f} "
            f"| Macro-F1: {sm['macro_f1']['mean']:5.2f}±{sm['macro_f1']['std']:4.2f} "
            f"| AUC: {sm['macro_auc']['mean']:5.2f}±{sm['macro_auc']['std']:4.2f} "
            f"| mAP: {sm['map']['mean']:5.2f} | SubAcc: {sm['subset_acc']['mean']:5.2f}"
        )

    out_path = os.path.join(RESULTS_DIR, "douban_matched_ablation.json")
    save_json_safe(out_path, results)
    print("=" * 98)
    print(f"[✓] Saved to: {out_path}")


if __name__ == "__main__":
    main()