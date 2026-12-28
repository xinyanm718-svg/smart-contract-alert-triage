# AST-Guided Slicing and Verifier Cascades for Smart Contract Alert Triage

**Authors:** Deguang Wang, Xinyan Ma\* (`max1nyan@163.com`)  
**Affiliation:** School of Software, Dalian Jiaotong University, Dalian, 116028, Liaoning, China  
**Target Venue:** *Empirical Software Engineering* (EMSE, Springer Nature — Traditional Subscription / Non-OA)

## Overview

This repository hosts the revised Springer Nature (`sn-jnl`) LaTeX manuscript, modernized bibliography, reproducible publication-quality figure pipeline, and submission documentation for our large-scale empirical study (**123,131 logged LLM verdicts** across 7 models, 6 model families, 1,793 real-world Ethereum Solidity contracts, and 6,142 deduplicated static-analysis alerts from Slither, Conkas, and SmartCheck).

### Key Empirical Findings
- **AST-Guided Semantic Slicing:** Compresses Solidity contracts by **93.3% LOC** (`331.0 → 22.2 LOC`) and prompt tokens by **78.3%–80.6%**, yielding statistically significant high-CC $F_1$ gains on **5 of 7 models** (contract-clustered Holm-$p < 0.0014$, $B=5{,}000$), confirmed on 668 strictly untruncated contracts.
- **6×6 False-Positive Error Correlation & Cost–FPR Pareto Cascading:** Same-model resampling exhibits strong error coupling ($\hat{\rho}_{\mathrm{FP}} \in [0.68, 0.95]$), whereas cross-family pairing (`Llama-4-Scout + Mistral-5-Nano`, $\hat{\rho}_{\mathrm{FP}} = 0.341$) statistically ties `Mistral-5-Nano ×2` in $F_1$ (`0.6196` vs. `0.6222`, $p=0.765$; `0.6278` vs. `0.6344` on strict zero-overlap $D_{\mathrm{test}}^{\mathrm{cg}}$, clustered $p=0.405$) while cutting **FPR by 8.19 pp** and **tokens by 42.2%**.
- **Supervised AWI vs. Zero-Shot LLMs & Hybrid Synergy:** Supervised RF-200 collapses on unseen vulnerability categories (Clean LOCO Macro-$F_1 = 0.0512$ vs. `0.4578` for zero-shot sliced LLMs), while fusing RF metadata with sliced LLM verdicts reaches $F_1 = \mathbf{0.7450}$ on $D_{\mathrm{test}}$ and $\mathbf{0.7215}$–$\mathbf{0.7459}$ on strict zero-overlap $D_{\mathrm{test}}^{\mathrm{cg}}$ ($+6.86$ pp, clustered $p < 0.0002$; selective RF-confidence routing reaches `0.7193` using only `44.1%` LLM calls).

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
