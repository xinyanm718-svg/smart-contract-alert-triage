#!/usr/bin/env python3
"""
Analyze all Tier 2 API experiment results alongside existing baseline logs:
  - Tier 2A: Cross-Function State-Mutator Slicing Repair on D_cal time_manipulation (n=308)
             comparing Full vs. Base AST-Slice vs. State-Mutator Slice on DeepSeek-V3, Qwen-Plus, GPT-OSS-20B.
  - Tier 2B: Deterministic T=0.0 vs. Stochastic T=0.7 (3-Seed mean +- SD) on stratified D_test (n=300)
             for Llama-4-Scout, Mistral-5-Nano, Mistral-5 x2, and Llama-4 + Mistral-5.
  - Tier 2C: Modern Solidity (0.7.x--0.8.x, n=26 compilable contracts) Full vs. AST-Slice evaluation
             for Llama-4-Scout, Mistral-5-Nano, and Qwen-Plus.
"""

import json
from pathlib import Path
from collections import defaultdict
import numpy as np

MVP_ROOT = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK_DIR = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
T2_DIR = WORK_DIR / "tier2_data"
T2_OUT = WORK_DIR / "tier2_results"
RES_DIR = MVP_ROOT / "results" / "six_models"


def calc_metrics(yt, yp):
    yt, yp = np.asarray(yt, int), np.asarray(yp, int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {"n": len(yt), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "FPR": round(fpr, 4)}


def clustered_bs(id_list, item_map, pa_map, pb_map, B=5000, seed=42):
    by_c = defaultdict(list)
    for i in id_list:
        by_c[item_map[i]["contract"]].append(i)
    ckeys = sorted(by_c.keys())
    nc = len(ckeys)
    stats = np.zeros((nc, 6), dtype=np.int32)
    for idx, c in enumerate(ckeys):
        for i in by_c[c]:
            y = item_map[i]["is_true_vuln"]
            a, b = pa_map[i], pb_map[i]
            if y == 1 and a == 1: stats[idx, 0] += 1
            elif y == 0 and a == 1: stats[idx, 1] += 1
            elif y == 1 and a == 0: stats[idx, 2] += 1
            if y == 1 and b == 1: stats[idx, 3] += 1
            elif y == 0 and b == 1: stats[idx, 4] += 1
            elif y == 1 and b == 0: stats[idx, 5] += 1
    tot = stats.sum(axis=0)
    f1a0 = 2 * tot[0] / (2 * tot[0] + tot[1] + tot[2]) if (2 * tot[0] + tot[1] + tot[2]) > 0 else 0.0
    f1b0 = 2 * tot[3] / (2 * tot[3] + tot[4] + tot[5]) if (2 * tot[3] + tot[4] + tot[5]) > 0 else 0.0
    obs = f1a0 - f1b0
    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=float)
    for bi in range(B):
        s = stats[rng.integers(0, nc, size=nc)].sum(axis=0)
        fa = 2 * s[0] / (2 * s[0] + s[1] + s[2]) if (2 * s[0] + s[1] + s[2]) > 0 else 0.0
        fb = 2 * s[3] / (2 * s[3] + s[4] + s[5]) if (2 * s[3] + s[4] + s[5]) > 0 else 0.0
        diffs[bi] = fa - fb
    pv = min(1.0, max(float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))), 1.0 / (B + 1)))
    return {"diff_pp": round(obs * 100, 2), "ci_lo_pp": round(float(np.percentile(diffs, 2.5)) * 100, 2),
            "ci_hi_pp": round(float(np.percentile(diffs, 97.5)) * 100, 2), "p": round(pv, 4)}


# Load existing verdicts for baseline comparisons
base_files = {
    "deepseek": "verdicts_deepseek_full.jsonl",
    "qwen": "verdicts_qwen_full.jsonl",
    "gptoss": "verdicts_gpt_full.jsonl",
    "llama4": "verdicts_llama_full.jsonl",
    "mistral": "verdicts_mistral_full.jsonl",
}
base_v = {}
for m, fn in base_files.items():
    base_v[m] = defaultdict(lambda: defaultdict(dict))
    with open(RES_DIR / fn, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            v = 1 if r.get("verdict") in (1, True, "1", "true", "True") else 0
            pt = int(r.get("prompt_tokens", 0) or 0)
            ct = int(r.get("completion_tokens", 0) or 0)
            base_v[m][r["mode"]][int(r["run_id"])][r["id"]] = (v, pt, ct)

out = {}

# =========================================================================
# TIER 2A: time_manipulation State-Mutator Slicing Repair (n=308)
# =========================================================================
print("=== TIER 2A: Cross-Function State-Mutator Slicing Repair (time_manipulation, D_cal) ===")
tm_items = {r["id"]: r for r in (json.loads(l) for l in open(T2_DIR / "tier2a_tm_enhanced_slices.jsonl", encoding="utf-8") if l.strip())}
t2a_map = defaultdict(dict)
t2a_tok = defaultdict(list)
with open(T2_OUT / "tier2a_tm_repair_verdicts.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        r = json.loads(line)
        t2a_map[r["model_key"]][r["id"]] = int(r["verdict"])
        t2a_tok[r["model_key"]].append(int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0)))

res_2a = {}
for m in ("deepseek", "qwen", "gptoss"):
    sub = sorted(i for i in tm_items if i in t2a_map[m] and i in base_v[m]["full"][0] and i in base_v[m]["slice"][0])
    yt = [tm_items[i]["is_true_vuln"] for i in sub]
    pf = {i: base_v[m]["full"][0][i][0] for i in sub}
    ps = {i: base_v[m]["slice"][0][i][0] for i in sub}
    pe = {i: t2a_map[m][i] for i in sub}
    mf = calc_metrics(yt, [pf[i] for i in sub])
    ms = calc_metrics(yt, [ps[i] for i in sub])
    me = calc_metrics(yt, [pe[i] for i in sub])
    bs_enh_vs_base = clustered_bs(sub, tm_items, pe, ps)
    bs_enh_vs_full = clustered_bs(sub, tm_items, pe, pf)
    # Token means
    tok_full = np.mean([base_v[m]["full"][0][i][1] + base_v[m]["full"][0][i][2] for i in sub])
    tok_base = np.mean([base_v[m]["slice"][0][i][1] + base_v[m]["slice"][0][i][2] for i in sub])
    tok_enh = np.mean(t2a_tok[m])
    # Count recovered TP->FN flips!
    lost_tp_ids = [i for i in sub if tm_items[i]["is_true_vuln"] == 1 and pf[i] == 1 and ps[i] == 0]
    recovered_tp = sum(1 for i in lost_tp_ids if pe[i] == 1)
    res_2a[m] = {
        "n": len(sub), "full": mf, "base_slice": ms, "state_mutator_slice": me,
        "gain_vs_base_slice": bs_enh_vs_base,
        "diff_vs_full": bs_enh_vs_full,
        "recovered_tp_flips": f"{recovered_tp}/{len(lost_tp_ids)}",
        "tok_full": round(float(tok_full), 1),
        "tok_base_slice": round(float(tok_base), 1),
        "tok_mutator_slice": round(float(tok_enh), 1),
        "tok_saved_vs_full_pct": round(100 * (1 - tok_enh / tok_full), 1),
    }
    print(f"  {m:8s} (n={len(sub)}): Full={mf['F1']:.4f} (TP={mf['tp']}) | BaseSlice={ms['F1']:.4f} (TP={ms['tp']}) | "
          f"StateMutSlice={me['F1']:.4f} (TP={me['tp']}, P={me['P']:.4f}, R={me['R']:.4f}) | "
          f"vs BaseSlice={bs_enh_vs_base['diff_pp']:+.2f} pp (p={bs_enh_vs_base['p']}) | "
          f"vs Full={bs_enh_vs_full['diff_pp']:+.2f} pp (p={bs_enh_vs_full['p']}) | "
          f"Recovered TP flips={recovered_tp}/{len(lost_tp_ids)} | Tok={tok_full:.0f}->{tok_enh:.0f} (-{res_2a[m]['tok_saved_vs_full_pct']:.1f}%)")
out["tier2a_tm_repair"] = res_2a

# =========================================================================
# TIER 2B: Deterministic T=0.0 vs. Stochastic T=0.7 (3-Seed Mean +- SD)
# =========================================================================
print("\n=== TIER 2B: Deterministic T=0.0 vs. 3-Seed T=0.7 Variance (D_test stratified, n=300) ===")
t300_items = {r["id"]: r for r in (json.loads(l) for l in open(T2_DIR / "tier2c_test300.jsonl", encoding="utf-8") if l.strip())}
t300_ids = sorted(t300_items.keys())
yt300 = [t300_items[i]["is_true_vuln"] for i in t300_ids]

t2b_v = defaultdict(lambda: defaultdict(dict))  # (m, temp_tag) -> id -> verdict
with open(T2_OUT / "tier2b_temp_seed_verdicts.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        r = json.loads(line)
        key = "t0" if float(r["temperature"]) == 0.0 else f"t07_r{int(r['run_id'])}"
        t2b_v[r["model_key"]][key][r["id"]] = int(r["verdict"])

# Add existing run_id=0 and run_id=1 at T=0.7
for m in ("llama4", "mistral"):
    for rid in (0, 1):
        for i in t300_ids:
            t2b_v[m][f"t07_r{rid}"][i] = base_v[m]["slice"][rid][i][0]

def phi_fp(yt, a, b):
    yt, a, b = np.asarray(yt), np.asarray(a), np.asarray(b)
    mask = (yt == 0)
    a0, b0 = a[mask], b[mask]
    pa, pb = np.mean(a0), np.mean(b0)
    denom = np.sqrt(pa * (1 - pa) * pb * (1 - pb))
    return round(float((np.mean((a0 == 1) & (b0 == 1)) - pa * pb) / denom), 4) if denom > 0 else 0.0

res_2b = {}
# Single models across 3 seeds at T=0.7 vs T=0.0
for m in ("llama4", "mistral"):
    f1s_07 = []
    fprs_07 = []
    for rid in (0, 1, 2):
        mc = calc_metrics(yt300, [t2b_v[m][f"t07_r{rid}"][i] for i in t300_ids])
        f1s_07.append(mc["F1"])
        fprs_07.append(mc["FPR"])
    m_t0 = calc_metrics(yt300, [t2b_v[m]["t0"][i] for i in t300_ids])
    agree_t0_r0 = np.mean([t2b_v[m]["t0"][i] == t2b_v[m]["t07_r0"][i] for i in t300_ids])
    agree_r0_r1 = np.mean([t2b_v[m]["t07_r0"][i] == t2b_v[m]["t07_r1"][i] for i in t300_ids])
    res_2b[f"single_{m}"] = {
        "t07_3seeds_F1": f1s_07,
        "t07_mean_F1": round(float(np.mean(f1s_07)), 4),
        "t07_sd_F1": round(float(np.std(f1s_07, ddof=1)), 4),
        "t07_mean_FPR": round(float(np.mean(fprs_07)), 4),
        "t07_sd_FPR": round(float(np.std(fprs_07, ddof=1)), 4),
        "t0_metrics": m_t0,
        "agree_t0_vs_r0_pct": round(float(agree_t0_r0) * 100, 1),
        "agree_r0_vs_r1_pct": round(float(agree_r0_r1) * 100, 1),
    }
    print(f"  Single {m:8s}: T=0.7 3-seed F1={np.mean(f1s_07):.4f} +- {np.std(f1s_07, ddof=1):.4f} (seeds={f1s_07}), FPR={np.mean(fprs_07):.4f} | "
          f"T=0.0 F1={m_t0['F1']:.4f}, FPR={m_t0['FPR']:.4f} | agree(T0,r0)={agree_t0_r0*100:.1f}%")

# Cross-family cascade (Llama-4 + Mistral-5): 3 seeds at T=0.7 vs T=0.0
casc_f1s, casc_fprs, casc_rhos = [], [], []
for rid in (0, 1, 2):
    a = [t2b_v["llama4"][f"t07_r{rid}"][i] for i in t300_ids]
    b = [t2b_v["mistral"][f"t07_r{rid}"][i] for i in t300_ids]
    mc = calc_metrics(yt300, [int(x == 1 and y == 1) for x, y in zip(a, b)])
    casc_f1s.append(mc["F1"])
    casc_fprs.append(mc["FPR"])
    casc_rhos.append(phi_fp(yt300, a, b))

a0 = [t2b_v["llama4"]["t0"][i] for i in t300_ids]
b0 = [t2b_v["mistral"]["t0"][i] for i in t300_ids]
mc_t0 = calc_metrics(yt300, [int(x == 1 and y == 1) for x, y in zip(a0, b0)])
rho_t0 = phi_fp(yt300, a0, b0)

# Same-model Mistral x2 across 3 pairwise combinations of 3 seeds
m2_f1s, m2_fprs = [], []
for r1, r2 in [(0, 1), (0, 2), (1, 2)]:
    mc = calc_metrics(yt300, [int(t2b_v["mistral"][f"t07_r{r1}"][i] == 1 and t2b_v["mistral"][f"t07_r{r2}"][i] == 1) for i in t300_ids])
    m2_f1s.append(mc["F1"])
    m2_fprs.append(mc["FPR"])

res_2b["cascade_L4_Mistral"] = {
    "t07_3seeds_F1": casc_f1s,
    "t07_mean_F1": round(float(np.mean(casc_f1s)), 4),
    "t07_sd_F1": round(float(np.std(casc_f1s, ddof=1)), 4),
    "t07_mean_FPR": round(float(np.mean(casc_fprs)), 4),
    "t07_sd_FPR": round(float(np.std(casc_fprs, ddof=1)), 4),
    "t07_rhos": casc_rhos,
    "t0_metrics": mc_t0,
    "t0_rho_fp": rho_t0,
}
res_2b["same_Mistral_x2"] = {
    "t07_3pairs_F1": m2_f1s,
    "t07_mean_F1": round(float(np.mean(m2_f1s)), 4),
    "t07_sd_F1": round(float(np.std(m2_f1s, ddof=1)), 4),
    "t07_mean_FPR": round(float(np.mean(m2_fprs)), 4),
}
print(f"  L4+Mistral (Ours): T=0.7 3-seed F1={np.mean(casc_f1s):.4f} +- {np.std(casc_f1s, ddof=1):.4f}, FPR={np.mean(casc_fprs):.4f} +- {np.std(casc_fprs, ddof=1):.4f}, rho={casc_rhos}")
print(f"  L4+Mistral (T=0.0): F1={mc_t0['F1']:.4f}, P={mc_t0['P']:.4f}, R={mc_t0['R']:.4f}, FPR={mc_t0['FPR']:.4f}, rho_FP={rho_t0}")
print(f"  Mistral x2 (3 pairs): F1={np.mean(m2_f1s):.4f} +- {np.std(m2_f1s, ddof=1):.4f}, FPR={np.mean(m2_fprs):.4f}")
out["tier2b_temp_and_seeds"] = res_2b

# =========================================================================
# TIER 2C: Modern Solidity (0.7.x--0.8.x, n=26 compilable contracts)
# =========================================================================
print("\n=== TIER 2C: Modern Solidity (0.7.x--0.8.x) Compilable Split (n=26: 16 x 0.8.x + 10 x 0.7.x) ===")
mod_items = {r["id"]: r for r in (json.loads(l) for l in open(T2_DIR / "tier2b_modern_compilable.jsonl", encoding="utf-8") if l.strip())}
t2c_v = defaultdict(lambda: defaultdict(dict))
t2c_tok = defaultdict(lambda: defaultdict(list))
with open(T2_OUT / "tier2c_modern_verdicts.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        r = json.loads(line)
        t2c_v[r["model_key"]][r["mode"]][r["id"]] = int(r["verdict"])
        t2c_tok[r["model_key"]][r["mode"]].append(int(r.get("prompt_tokens", 0)))

res_2c = {}
for subset_name, ver_filter in [("all_modern_26", {"0.7.x", "0.8.x"}), ("sol08_only_16", {"0.8.x"}), ("sol07_only_10", {"0.7.x"})]:
    sids = sorted(i for i, r in mod_items.items() if r["sol_version"] in ver_filter)
    res_2c[subset_name] = {"n": len(sids)}
    print(f"  [{subset_name}, n={len(sids)}]")
    for m in ("llama4", "mistral", "qwen"):
        pf = [t2c_v[m]["full"][i] for i in sids]
        ps = [t2c_v[m]["slice"][i] for i in sids]
        # Note: all 26 are vulnerable (TP-only recall/detection check, plus check arithmetic 0.8.x specifically!)
        rec_f = sum(pf) / len(sids)
        rec_s = sum(ps) / len(sids)
        res_2c[subset_name][m] = {
            "full_tp": sum(pf), "full_recall": round(rec_f, 4),
            "slice_tp": sum(ps), "slice_recall": round(rec_s, 4),
            "delta_recall_pp": round((rec_s - rec_f) * 100, 1),
        }
        print(f"    {m:8s}: Full={sum(pf):2d}/{len(sids)} ({rec_f*100:5.1f}%) -> AST-Slice={sum(ps):2d}/{len(sids)} ({rec_s*100:5.1f}%) | dRecall={(rec_s-rec_f)*100:+5.1f} pp")

# Check specifically Solidity 0.8.x arithmetic contracts (where built-in overflow checks apply!)
arith08 = [i for i, r in mod_items.items() if r["sol_version"] == "0.8.x" and r["vuln_type"] == "arithmetic"]
print(f"  [Solidity 0.8.x arithmetic contracts: n={len(arith08)}]")
for i in arith08:
    print(f"    {mod_items[i]['contract']}: llama4 F/S={t2c_v['llama4']['full'][i]}/{t2c_v['llama4']['slice'][i]}, "
          f"mistral F/S={t2c_v['mistral']['full'][i]}/{t2c_v['mistral']['slice'][i]}, "
          f"qwen F/S={t2c_v['qwen']['full'][i]}/{t2c_v['qwen']['slice'][i]}")

out["tier2c_modern_solidity"] = res_2c

out_json = WORK_DIR / "tier2_audit_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"\nSaved complete Tier 2 analysis JSON -> {out_json}")
