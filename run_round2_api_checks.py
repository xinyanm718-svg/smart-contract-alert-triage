#!/usr/bin/env python3
"""
Step 2 Targeted Verification:
  1. Compute exact GPTLens USD cost from total_prompt_tokens / total_completion_tokens.
  2. Inspect 1 live API response each from Mistral-5-Nano and GPT-OSS-20B (usage.completion_tokens_details
     / reasoning_tokens / actual text length) to verify why completion tokens average 702.8 / 431.4!
  3. Run OpenRouter deepseek/deepseek-chat on FULL CONTRACT mode for the exact 308 D_cal
     time_manipulation alerts so Table 4 has a complete 3-way same-endpoint comparison
     (Full vs. Base AST-Slice vs. State-Mutator Slice), plus inspect model/system_fingerprint metadata.
"""

import os, json, asyncio
from pathlib import Path
import numpy as np
from openai import AsyncOpenAI
import run_tier2_experiments as rt2
from analyze_tier2_results import calc_metrics, clustered_bs

MVP_ROOT = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK_DIR = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
RES_DIR = MVP_ROOT / "results" / "six_models"
OUT_FULL = WORK_DIR / "tier2_results" / "tier2a_deepseek_or_full.jsonl"

PRICING = {"deepseek": (0.27, 1.10), "llama4": (0.08, 0.30)}

# 1. Exact GPTLens USD from total_prompt_tokens / total_completion_tokens
print("=== 1. Exact GPTLens Token Split & USD ===")
for tag, fn, m in [
    ("GPTLens_DS_301", "baseline_gptlens_test600.jsonl", "deepseek"),
    ("GPTLens_L4_595", "baseline_gptlens_llama_test600.jsonl", "llama4"),
]:
    recs = [json.loads(l) for l in open(RES_DIR / fn, encoding="utf-8") if l.strip()]
    pts = [int(r.get("total_prompt_tokens", 0) or 0) for r in recs]
    cts = [int(r.get("total_completion_tokens", 0) or 0) for r in recs]
    pin, pout = PRICING[m]
    usd = float(np.mean([p * pin + c * pout for p, c in zip(pts, cts)]) / 1000.0)
    print(f"  {tag} (n={len(recs)}): mean_pt={np.mean(pts):.1f}, mean_ct={np.mean(cts):.1f}, tot={np.mean(pts)+np.mean(cts):.1f} | ${usd:.3f}/1k alerts")

# Load items
slices_full = {r["id"]: r for r in (json.loads(l) for l in open(MVP_ROOT / "data" / "slices_full.jsonl", encoding="utf-8") if l.strip())}
tm_items = [json.loads(l) for l in open(WORK_DIR / "tier2_data" / "tier2a_tm_enhanced_slices.jsonl", encoding="utf-8") if l.strip()]

async def main():
    # 2. Live 1-call inspection of Mistral-5-Nano, GPT-OSS-20B, and OpenRouter DeepSeek-V3 metadata
    print("\n=== 2. Live Reasoning-Token & Fingerprint Probe (1 sample alert) ===")
    sample_it = slices_full[tm_items[0]["id"]]
    prompt = rt2.PROMPT_TEMPLATE.format(
        target_line=sample_it["target_line"],
        vuln_type=sample_it["vuln_type"],
        criterion=rt2.DASP_CRITERIA[sample_it["vuln_type"]],
        code=sample_it["slice_code"][:12000],
    )
    or_key = os.getenv("FOREIGN_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")
    client = AsyncOpenAI(api_key=or_key, base_url=os.getenv("FOREIGN_BASE_URL", "https://openrouter.ai/api/v1"), timeout=45.0)
    for mslug in ("mistralai/mistral-5-nano", "openai/gpt-oss-20b", "deepseek/deepseek-chat"):
        try:
            resp = await client.chat.completions.create(
                model=mslug, temperature=0.7, messages=[{"role": "user", "content": prompt}]
            )
            msg = resp.choices[0].message
            txt = (msg.content or "").strip()
            raw_d = resp.model_dump()
            usage = raw_d.get("usage", {})
            msg_extra = {k: (str(v)[:120] if v is not None else None) for k, v in raw_d["choices"][0]["message"].items() if k != "content"}
            print(f"  [{mslug}] resp_model={raw_d.get('model')} | fp={raw_d.get('system_fingerprint')} | "
                  f"pt={usage.get('prompt_tokens')}, ct={usage.get('completion_tokens')}, "
                  f"ct_details={usage.get('completion_tokens_details')} | content_len={len(txt)} chars | extra_keys={msg_extra}")
            print(f"    content_preview: {txt[:160]!r}")
        except Exception as e:
            print(f"  [{mslug}] ERR: {e}")
    await client.close()

    # 3. Same-endpoint OpenRouter DeepSeek-V3 FULL CONTRACT control on all 308 time_manipulation alerts
    print("\n=== 3. OpenRouter DeepSeek-V3 FULL CONTRACT Control (n=308 time_manipulation) ===")
    rt2.MODEL_CFG["deepseek"]["conc"] = 8
    jobs = [(it, "full_or", slices_full[it["id"]]["full_code"], 0.7, 0) for it in tm_items]
    await rt2.run_batch("Tier2A_DS_OR_Full", "deepseek", jobs, OUT_FULL)

    # Evaluate full 3-way same-endpoint comparison (Full vs BaseSlice vs StateMutSlice on OpenRouter DeepSeek-V3)
    full_or = {r["id"]: int(r["verdict"]) for r in (json.loads(l) for l in open(OUT_FULL, encoding="utf-8") if l.strip())}
    base_or = {r["id"]: int(r["verdict"]) for r in (json.loads(l) for l in open(WORK_DIR / "tier2_results" / "tier2a_deepseek_or_baseslice.jsonl", encoding="utf-8") if l.strip())}
    mut_or = {}
    with open(WORK_DIR / "tier2_results" / "tier2a_tm_repair_verdicts.jsonl", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if r["model_key"] == "deepseek":
                    mut_or[r["id"]] = int(r["verdict"])

    tm_map = {it["id"]: it for it in tm_items}
    sub = sorted(i for i in tm_map if i in full_or and i in base_or and i in mut_or)
    yt = [tm_map[i]["is_true_vuln"] for i in sub]
    mf = calc_metrics(yt, [full_or[i] for i in sub])
    mb = calc_metrics(yt, [base_or[i] for i in sub])
    mm = calc_metrics(yt, [mut_or[i] for i in sub])
    bs_bf = clustered_bs(sub, tm_map, base_or, full_or)
    bs_mb = clustered_bs(sub, tm_map, mut_or, base_or)
    bs_mf = clustered_bs(sub, tm_map, mut_or, full_or)
    tp_to_fn = sum(1 for i in sub if tm_map[i]["is_true_vuln"] == 1 and full_or[i] == 1 and base_or[i] == 0)
    fp_to_tn = sum(1 for i in sub if tm_map[i]["is_true_vuln"] == 0 and full_or[i] == 1 and base_or[i] == 0)
    print(f"\n[3-Way Same-Endpoint OpenRouter DeepSeek-V3 on time_manipulation, n={len(sub)}]")
    print(f"  Full (OR)         : {mf}")
    print(f"  BaseSlice (OR)    : {mb} | vs Full: {bs_bf}")
    print(f"  StateMutSlice (OR): {mm} | vs Base: {bs_mb} | vs Full: {bs_mf}")
    print(f"  Flips (Full -> BaseSlice on OR): TP->FN={tp_to_fn}, FP->TN={fp_to_tn}")

    summary = {
        "n": len(sub), "full_or": mf, "base_or": mb, "mut_or": mm,
        "bs_base_vs_full": bs_bf, "bs_mut_vs_base": bs_mb, "bs_mut_vs_full": bs_mf,
        "flips_full_to_base": {"tp_to_fn": tp_to_fn, "fp_to_tn": fp_to_tn},
    }
    with open(WORK_DIR / "round2_ds_or_3way.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

asyncio.run(main())
