# S2HGFormer: Semantic Subgraph Transformer for Scalable Multi-Label Node Classification on Heterogeneous Graphs

Official PyTorch implementation of **S2HGFormer**, a unified four-stage Semantic Subgraph Transformer designed for scalable multi-label node classification on Heterogeneous Information Networks (HINs) under commodity GPU memory constraints (6 GB VRAM).

---

## Overview

S2HGFormer addresses four coupled bottlenecks in multi-label heterogeneous graph learning—quadratic/edge-proportional VRAM overhead, subgraph truncation loss, deep over-smoothing, and label-independence assumptions—through four stages:

1. **Stage 1 — Hub-Attenuated PPR Subgraph Extraction:** Extracts target-centric bounded subgraphs ($B = 32$) via logarithmic degree-damped Personalized PageRank, decoupling online GPU memory from global graph size.
2. **Stage 2 — Target-Adaptive Meta-Path Weighting & Type-Pure Boundary Context:** Fuses physical 1-hop connectivity and canonical meta-path channels adaptively per target node while appending offline, zero-leakage, type-pure boundary tokens.
3. **Stage 3 — Pre-LN Dual-Branch Type-Modulated Graph Transformer:** Combines FiLM-modulated multi-head self-attention with localized meta-path propagation under LayerScale stabilization, scaling cleanly up to $K = 24$ layers without over-smoothing.
4. **Stage 4 — Calibrated Residual PPMI Label-GNN:** Models inter-label co-occurrence strictly from training splits via a two-layer residual Label-GCN with regularized dynamic gating and log-odds prior calibration.

---

## Key Results Summary (6 Benchmarks, 5 Seeds, 6 GB RTX 3050)

| Model | 6-DS Micro-F1 (%) | 6-DS Macro-F1 (%) | 6-DS Macro-AUC (%) | 6-DS mAP (%) | Avg. Rank (Micro / Macro) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GCN | 64.45 | 44.44 | 75.41 | 51.40 | 5.75 / 6.33 | 67–516 MB |
| ML-GCN | 63.76 | 43.51 | 73.18 | 49.50 | 7.75 / 8.33 | 69–543 MB |
| HAN | 65.22 | 45.92 | 75.67 | 53.00 | 4.58 / 3.92 | 120–1,211 MB |
| R-GCN | 65.89 | 47.04 | 77.99 | 54.27 | 3.67 / 4.08 | 69–567 MB |
| HINormer | 65.40 | 46.82 | 75.96 | 53.82 | 5.33 / 5.33 | 67–476 MB |
| SGFormer | 65.34 | 46.75 | 77.79 | 53.84 | 5.83 / 4.33 | 78–596 MB |
| **S2HGFormer (Ours)** | **66.93** | **51.30** | **81.12** | **56.84** | **2.75 / 2.17** | **379–633 MB** |

*Full-graph edge-attention baselines (`GAT`, `Simple-HGN`, `HGT`) incur OOM (>6,144 MB) on million-edge `Douban Movie` (2.23M edges) and `Yelp` (1.41M edges). On `Douban Movie`, S2HGFormer achieves **52.98% Micro-F1** (+4.82% over HINormer, $p = 2.50 \times 10^{-4}$), **28.82% Macro-F1** (2.13× HINormer), and **81.47% Macro-AUC**.*

---

## Environment Setup

Tested on Windows / Linux with **Python 3.11.9**, **PyTorch 2.11.0 (CUDA 12.8)**, **PyTorch Geometric 2.8.1**, and a single **NVIDIA GeForce RTX 3050 (6 GB VRAM)**.

```bash
git clone https://github.com/sajadbastami/S2HGFormer.git
cd S2HGFormer

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt