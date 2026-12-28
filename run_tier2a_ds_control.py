#!/usr/bin/env python3
"""Controlled same-endpoint comparison: run OpenRouter deepseek/deepseek-chat on BaseSlice
for the exact same 308 D_cal time_manipulation alerts so StateMutSlice vs BaseSlice is 100% apples-to-apples."""

import os, json, asyncio
from pathlib import Path
import numpy as np
import run_tier2_experiments as rt2
from analyze_tier2_results import calc_metrics, clustered_bs

MVP_ROOT = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK_DIR = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
OUT_PATH = WORK_DIR / "tier2_results" / "tier2a_deepseek_or_baseslice.jsonl"

slices_full = {r["id"]: r for r in (json.loads(l) for l in open(MVP_ROOT / "data" / "slices_full.jsonl", encoding="utf-8") if l.strip())}
tm_items = [json.loads(l) for l in open(WORK_DIR / "tier2_data" / "tier2a_tm_enhanced_slices.jsonl", encoding="utf-8") if l.strip()]

async def main():
    jobs = [(it, "base_slice_or", slices_full[it["id"]]["slice_code"], 0.7, 0) for it in tm_items]
    await rt2.run_batch("Tier2A_DS_OR_Control", "deepseek", jobs, OUT_PATH)

    # Compare OpenRouter BaseSlice vs OpenRouter StateMutSlice on exact same 308 items!
    base_or = {r["id"]: int(r["verdict"]) for r in (json.loads(l) for l in open(OUT_PATH, encoding="utf-8") if l.strip())}
    mut_or = {}
    with open(WORK_DIR / "tier2_results" / "tier2a_tm_repair_verdicts.jsonl", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if r["model_key"] == "deepseek":
                    mut_or[r["id"]] = int(r["verdict"])
    tm_map = {it["id"]: it for it in tm_items}
    sub = sorted(i for i in tm_map if i in base_or and i in mut_or)
    yt = [tm_map[i]["is_true_vuln"] for i in sub]
    m_base = calc_metrics(yt, [base_or[i] for i in sub])
    m_mut = calc_metrics(yt, [mut_or[i] for i in sub])
    bs = clustered_bs(sub, tm_map, mut_or, base_or)
    print(f"\n[Controlled Same-Endpoint OpenRouter DeepSeek-V3, n={len(sub)}]")
    print(f"  BaseSlice (OR)    : {m_base}")
    print(f"  StateMutSlice (OR): {m_mut}")
    print(f"  Clustered BS (StateMut vs BaseSlice, same endpoint): {bs}")

asyncio.run(main())
