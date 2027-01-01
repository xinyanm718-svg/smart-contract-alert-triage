# AST-Guided Slicing and Verifier Cascades for Smart Contract Alert Triage

**Authors:** Deguang Wang, Xinyan Ma\* (`max1nyan@163.com`)  
**Affiliation:** Dalian Jiaotong University, Dalian, 116028, China  
**Target Venue:** *Journal of Systems and Software* (JSS, Elsevier)

## Overview

This replication package hosts the evaluation scripts, statistical audit outputs, figure-generation pipeline, and targeted empirical verification artifacts accompanying our study on LLM-assisted static alert triage for Ethereum smart contracts (**128,098 logged LLM verdicts**: 123,131 primary runs + 4,967 targeted follow-up ablations and audits across 7 models, 6 model families, 1,793 real-world Solidity contracts, and 6,142 deduplicated static alerts from Slither, Conkas, and SmartCheck).

> **Note on Manuscript Source:** The full manuscript LaTeX source is withheld from this public repository during peer review; all verification artifacts, audit logs, and analysis scripts required to reproduce the reported empirical results and figures are provided below.

### Key Empirical Findings

- **AST-Guided Semantic Slicing:** Compresses Solidity contracts by **93.3% LOC** (`331.0 → 22.2 LOC`) and prompt tokens by **78.3%–80.6%**, yielding statistically significant high-CC $F_1$ gains on **5 of 7 models** (contract-clustered monotonic Holm-$p < 0.0014$, $B=5{,}000$), confirmed on 668 strictly untruncated alerts (clustered $p \le 0.0064$; hierarchical truncation regression $\beta=-0.0238, p=0.407$ with full VIF diagnostics and a complete 7-model $2\times 2$ $\mathrm{LOC}\times\mathrm{CC}$ quadrant audit).
- **6×6 Error Correlation, Closed-Form Crossover $\pi^*$, & Cost–Latency–FPR Pareto Cascading:** Same-model resampling exhibits tight error coupling ($\hat{\rho}_{\mathrm{FP}} \in [0.68, 0.95]$), whereas cross-family pairing (`Llama-4-Scout + Mistral-5-Nano`, $\hat{\rho}_{\mathrm{FP}} = 0.341$, selected strictly on zero-overlap $D_{\mathrm{cal}}^{\mathrm{cg}}$) yields a closed-form base-rate crossover ($\pi^* = 20.36\%$ on $D_{\mathrm{test}}$, $18.92\%$ on $D_{\mathrm{test}}^{\mathrm{cg}}$). On strict zero-overlap $D_{\mathrm{test}}^{\mathrm{cg}}$, it matches `Mistral-5-Nano ×2` within $\pm 2$ pp TOST (`0.6278` vs. `0.6344`, 90% CI `[-1.98, +0.64]` pp, $p_{\mathrm{TOST}} < 0.05$) while cutting **FPR by 8.41 pp**, **tokens by 41.3%**, **wall-clock latency by 29.0%**, and **USD cost by 56.7%** (`$0.169`/1k alerts), beats both Full-Contract and Sliced-Input GPTLens (`+21.64` to `+29.66` pp, $p \le 0.0002$), maintains tight 3-seed stability (`±0.33 pp`), and gains **+4.42 pp** under raw-stream multiplicity reweighting ($\pi=14.79\%$).
- **Supervised AWI vs. Zero-Shot LLMs & Hybrid Synergy:** Supervised RF-200 collapses on unseen vulnerability categories (Clean LOCO Macro-$F_1 = 0.0512$, PR-AUC `0.1850`, oracle `0.2261` vs. `0.4578` for zero-shot sliced LLMs). On strict zero-overlap $D_{\mathrm{test}}^{\mathrm{cg}}$ under strict OOB threshold calibration, fusing sliced LLM verdicts with RF lifts micro-$F_1$ to **0.7477** (`L4+Mistral`) and **0.7481** (`GLM+Mistral`; early-reject **0.7510**; **0.7516** micro-$F_1$ and **0.5695** Macro-$F_1$ with per-category OOB calibration, $p \le 0.0002$), while selective RF-confidence routing reaches `0.7176` micro-$F_1$, `0.5478` Macro-$F_1$, and `0.7962` $F_2$ at `43.8%` LLM calls (`503` tok, `1.54 s`, `$0.082`/1k alerts).
- **Boundary, Endpoint-Drift, Reasoning-Token, & Anti-Memorization Audits:** Includes a 900-call 6-category raw-text cross-endpoint `DeepSeek-V3` audit (`100%` valid JSON), 896-call Sliced-Input GPTLens controls with per-call `latency_ms`, stratified `n=25`/model live `reasoning_tokens` telemetry (`83.9%` on `Mistral-5-Nano`, `89.7%` on `GPT-OSS-20B`, `0.0%` on `DeepSeek-V3`), a 200-call (`n=100`) identifier-obfuscation anti-memorization probe (`91.0%` cascade agreement, $\Delta F_1 = -3.31$ pp, $p=0.5776$), and a synthetic Solidity `0.7.x`–`0.8.x` compatibility probe.

## Repository Contents

- `generate_figures.py` — Standalone Python (`matplotlib` + `numpy`) script regenerating all 6 vector PDF + 300 DPI PNG figures (`fig1_pipeline` – `fig6_per_category`).
- `run_tier1_offline_audit.py`, `run_tier2_experiments.py`, `run_tier2a_ds_control.py`, `run_round2_offline_audit.py`, `run_round2_api_checks.py`, `run_round3_final_polish.py`, `prep_tier2_offline.py`, `analyze_tier2_results.py` — Offline statistical audit, bootstrap/TOST, calibration, and targeted follow-up experiment scripts.
- `run_planB_api.py`, `analyze_planB_all.py`, `run_planC_obf100.py`, `run_major_review_fixes.py` — Complete Dec. 30 execution and analysis scripts (sanitized; set API keys via environment variables) for the 6-category raw-text DeepSeek-V3 cross-endpoint audit, Sliced-Input GPTLens controls, `n=25`/model `reasoning_tokens` telemetry probes, `n=100` identifier-obfuscation anti-memorization audit, and strict OOB / 5-fold GroupKFold threshold calibration.
- `tier1_audit_results.json`, `tier2_audit_results.json`, `round2_ds_or_3way.json`, `round2_precision_audit.json`, `round3_final_polish.json`, `planB_complete_audit.json` — Structured JSON audit summaries.
- `tier2_data/` — Stratified subsets, state-mutator enhanced slices, and synthetic Solidity `0.7.x`–`0.8.x` probes.
- `tier2_results/` — Structured JSONL verdict logs for all 4,967 targeted follow-up ablations and audits, including full raw completion text for the 2,071 Dec. 30 audit runs:
  - `planB_ds_direct_300.jsonl` & `planB_ds_or_slice_300.jsonl` (900-call 6-category raw-text DeepSeek-V3 cross-endpoint audit)
  - `planB_gptlens_sliced_ds301.jsonl` & `planB_gptlens_sliced_l4_595.jsonl` (896-call Sliced-Input GPTLens controls with `latency_ms`)
  - `planB_reasoning_spot25.jsonl` (75-call `n=25`/model live `reasoning_tokens` telemetry probes)
  - `planC_obf_100.jsonl` (200-call `n=100` identifier-obfuscation anti-memorization audit)
  - `tier2a_deepseek_or_baseslice.jsonl`, `tier2a_deepseek_or_full.jsonl`, `tier2a_tm_repair_verdicts.jsonl`, `tier2b_temp_seed_verdicts.jsonl`, `tier2c_modern_verdicts.jsonl` (3-way OpenRouter control, state-mutator ablation, $T=0.0$ / 3-seed $T=0.7$ stability, and modern Solidity probe logs).

## Reproducing the Figures

```bash
pip install matplotlib numpy
python generate_figures.py
```

## Data Availability & Archival Plan

The underlying Ethereum Solidity contracts and ground-truth labels originate from the publicly available on-chain benchmark of Salzano et al. (*Empirical Software Engineering*, 2026) and contain no personal data or proprietary private protocols. Structured JSONL verdict logs (recording parsed verdicts, token counts, and per-call latencies; with full raw completion text archived for the 2,071 Dec. 30 audit runs while primary Dec. 24–25 logs omit raw completion strings in the compact schema) and all evaluation scripts will be mirrored to a permanent read-only Zenodo archive with a persistent DOI upon acceptance.
