# AST-Guided Slicing and Verifier Cascades for Smart Contract Alert Triage

Replication package for *"AST-Guided Slicing and Verifier Cascades for Smart Contract Alert Triage: Error Correlation, Cost--FPR Trade-offs, and Hybrid Integration"* (submitted to *Journal of Systems and Software*).

## Repository Contents

- `data/primary_verdicts_123131.tar.gz` — All **123,131** primary LLM verdict logs across 7 models (6 families), Full-Contract GPTLens baselines, external `D_ext` runs, and 1,852 API retry/error logs (`errors_*.jsonl`).
- `data/alerts_metadata_6142.jsonl.gz` — All **6,142** deduplicated real-world Ethereum alerts (1,793 contracts) with split assignments (`cal`/`test`), static-tool flags, complexity metrics (`cc`, `loc`, `slice_loc`), ground-truth labels, and Slither AST slices.
- `tier2_results/` — All **4,967** targeted follow-up ablations and raw-text audits (state-mutator and 3-way OpenRouter controls, `T=0.0` and 3-seed stability, synthetic `0.7.x`--`0.8.x` probes, 6-category raw-text DeepSeek cross-endpoint audits, Sliced-Input GPTLens controls, `reasoning_tokens` telemetry probes, and `n=100` identifier-obfuscation anti-memorization runs). Total logged verdicts: **128,098**.
- `scripts/extract_slices_ast.py` — Slither AST semantic slicer (`pragma`, referenced state variables, attached `modifier`s, and enclosing target function with `±20`-line fallback).
- `run_major_review_fixes.py` — Strict OOB (RF) and 5-fold contract-grouped CV (LR/GBDT) threshold calibration reproducing Table 3 and per-category Table S4 on zero-overlap `D_test^cg`.
- `run_planB_api.py`, `analyze_planB_all.py`, `run_planC_obf100.py` — Execution and analysis scripts for Dec. 30 raw-text endpoint audits, Sliced-Input GPTLens, `reasoning_tokens` telemetry, and identifier-obfuscation probes (API keys loaded strictly via environment variables).
- `fig1_pipeline.pdf` – `fig6_per_category.pdf` — Vector figures matching the submitted manuscript.

## Quick Start (Offline Reproduction)

```bash
# 1. Extract primary verdict logs and alert metadata into repository root
tar -xzf data/primary_verdicts_123131.tar.gz
gunzip -kc data/alerts_metadata_6142.jsonl.gz > data/slices_full.jsonl

# 2. Reproduce strict zero-overlap OOB/GroupCV Table 3 & Table S4 metrics
python run_major_review_fixes.py

# 3. Reproduce Dec. 30 raw-text audits, Sliced-Input GPTLens, telemetry & obfuscation stats
python analyze_planB_all.py
```

## Key Strict Zero-Overlap Results (`D_test^cg`, `n = 4,276`, 1,256 Unseen Contracts)

| Method | Precision | Recall | FPR | `D_test^cg` F1 | F2 | Tokens | Latency | $/1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3-Tool Static Union | 0.2187 | 1.0000 | 1.0000 | 0.3589 | 0.5832 | 0 | 0.00 s | $0.000 |
| Logistic Regression (5-fold CV) | 0.3713 | 0.7358 | 0.3487 | 0.4935 | 0.6151 | 0 | 0.00 s | $0.000 |
| RF-200 w/ `slice_loc` (strict OOB) | 0.6188 | 0.7048 | 0.1215 | 0.6590 | 0.6857 | 0 | 0.00 s | $0.000 |
| Cross-2 Pareto: Llama-4 + Mistral-5 | 0.5166 | 0.8000 | 0.2095 | 0.6278 | 0.7209 | 1,006 | 3.28 s | $0.169 |
| Selective RF-Conf -> LLM (43.8%) | 0.6163 | 0.8588 | 0.1497 | 0.7176 | 0.7962 | 503 | 1.54 s | $0.082 |
| Hybrid RF + L4+Mistral (strict OOB) | 0.7052 | 0.7957 | 0.0931 | 0.7477 | 0.7758 | 1,559 | 4.78 s | $0.295 |
| Hybrid RF + GLM+Mistral (strict OOB) | 0.6838 | 0.8257 | 0.1069 | 0.7481 | 0.7928 | 1,562 | 4.90 s | $0.255 |
| Early-Reject Hybrid GLM+Mistral | 0.6758 | 0.8449 | 0.1134 | 0.7510 | 0.8046 | 1,290 | 4.19 s | $0.194 |
