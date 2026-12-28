# AST-Guided Slicing and Verifier Cascades for Smart Contract Alert Triage

**Authors:** Deguang Wang, Xinyan Ma\* (`max1nyan@163.com`)  
**Affiliation:** School of Software, Dalian Jiaotong University, Dalian, 116028, Liaoning, China  
**Target Venue:** *Empirical Software Engineering* (EMSE, Springer Nature — Traditional Subscription / Non-OA)

## Overview

This repository hosts the revised Springer Nature (`sn-jnl`) LaTeX manuscript, modernized bibliography, reproducible publication-quality figure pipeline, and Tier 1 + Tier 2 empirical verification artifacts for our large-scale empirical study (**125,719 logged LLM verdicts**: 123,131 primary + 2,588 targeted ablations across 7 models, 6 model families, 1,793 real-world Ethereum Solidity contracts, and 6,142 deduplicated static-analysis alerts from Slither, Conkas, and SmartCheck).

### Key Empirical Findings
- **AST-Guided Semantic Slicing:** Compresses Solidity contracts by **93.3% LOC** (`331.0 → 22.2 LOC`) and prompt tokens by **78.3%–80.6%**, yielding statistically significant high-CC $F_1$ gains on **5 of 7 models** (contract-clustered Holm-$p < 0.0014$, $B=5{,}000$), confirmed on 668 strictly untruncated contracts (clustered $p \le 0.0064$; multi-model truncation regression $\beta=-0.0238, p=0.407$).
- **6×6 False-Positive Error Correlation & Cost–Latency–FPR Pareto Cascading:** Same-model resampling exhibits strong error coupling ($\hat{\rho}_{\mathrm{FP}} \in [0.68, 0.95]$), whereas cross-family pairing (`Llama-4-Scout + Mistral-5-Nano`, $\hat{\rho}_{\mathrm{FP}} = 0.341$, reproduced identically when selected strictly on zero-overlap $D_{\mathrm{cal}}^{\mathrm{cg}}$) statistically ties `Mistral-5-Nano ×2` in $F_1$ (`0.6196` vs. `0.6222`, clustered $p=0.736$; `0.6278` vs. `0.6344` on $D_{\mathrm{test}}^{\mathrm{cg}}$, $p=0.405$) while cutting **FPR by 8.19 pp**, **tokens by 42.2%**, **wall-clock latency by 29.9%** (`3.30 s` vs. `4.71 s`), and **USD cost by 57.4%** (`$0.169` vs. `$0.396` per 1k alerts), with tight 3-seed stability (`±0.33 pp`) and **+2.51 pp higher $F_1$** under lower-base-rate label-free deduplication ($\pi=13.38\%$).
- **Supervised AWI vs. Zero-Shot LLMs & Hybrid Synergy:** Supervised RF-200 collapses on unseen vulnerability categories (Clean LOCO Macro-$F_1 = 0.0512$ vs. `0.4578` for zero-shot sliced LLMs), while fusing RF metadata with sliced LLM verdicts reaches $F_1 = \mathbf{0.7450}$ on $D_{\mathrm{test}}$ and $\mathbf{0.7215}$–$\mathbf{0.7459}$ on strict zero-overlap $D_{\mathrm{test}}^{\mathrm{cg}}$ ($+6.86$ pp, clustered $p < 0.0002$; selective RF-confidence routing reaches `0.7193` using only `44.1%` LLM calls and `$0.073`/1k alerts).
- **Quantitative Boundary & Ablation Audits:** Rules out AST parsing failure on `time_manipulation` (`0.97%` fallback vs. `91.0%` cross-function state writes), shows model-specific sensitivity (`Llama-4` `+17.61 pp`, `Mistral-5` `+5.20 pp` vs. `DeepSeek-V3` `-24.24 pp`), demonstrates that naive full-body state-mutator dumping hurts `Qwen-Plus` (`-20.08 pp`) and `DeepSeek-V3` (`-13.70 pp`) while partially helping `GPT-OSS-20B` (`+3.64 pp`), verifies $T=0.0$ vs. 3-seed $T=0.7$ stability, and probes Solidity `0.7.x`–`0.8.x` compiler compatibility.

## Repository Contents

- `main.tex` — Complete Springer Nature `sn-jnl` (`sn-mathphys-ay`) manuscript with EMSE structured abstract and mandatory declarations.
- `references.bib` — 25 verified references (64% from 2024–2026 + seminal foundations and evaluated tools).
- `generate_figures.py` — Standalone Python (`matplotlib` + `numpy`) script regenerating all 6 vector PDF + 300 DPI PNG figures.
- `fig1_pipeline.pdf` – `fig6_per_category.pdf` (and `.png` previews) — All 6 publication figures in flat-root layout for Springer Editorial Manager.
- `SUBMISSION_GUIDE_EMSE.md` — EMSE submission checklist and revision changelog.

## Reproducing the Figures

```bash
pip install matplotlib numpy
python generate_figures.py
```

## Compiling the LaTeX Manuscript

1. Open the official **Springer Nature LaTeX Template** on Overleaf (providing `sn-jnl.cls` and `sn-mathphys-ay.bst`).
2. Upload `main.tex`, `references.bib`, and `fig1_pipeline.pdf`–`fig6_per_category.pdf` to the project root (or link this GitHub repository directly).
3. Select **pdfLaTeX** with main document `main.tex` and compile.

## License & Data Availability

Underlying benchmark contracts derive from Salzano et al. (*Empirical Software Engineering*, 2026). Full slicing scripts and the 123,131 raw JSONL LLM verdict logs are prepared for archival replication release.
