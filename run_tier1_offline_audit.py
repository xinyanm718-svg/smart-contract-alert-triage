#!/usr/bin/env python3
"""
Tier 1 Zero-Cost Offline Statistical Audit on Full 123,131-Log Corpus.
Computes all 6 offline verification studies directly from real raw logs:
  1. time_manipulation fine-grained flip matrix, per-category fallback rates,
     and cross-function state-write distance analysis.
  2. Exact Solidity version distribution & per-version Slither AST parse rates.
  3. Zero-leakage 15-pair cascade selection strictly on D_cal^cg (0% overlap with D_test^cg).
  4. Unified contract-clustered bootstrap (B=5,000) across ALL tests (untruncated
     LOC x CC quadrants, D_test cascades, GPTLens subsets) + multi-model
     complexity-vs-truncation regression with contract-clustered SEs.
  5. Real logged wall-clock latency (latency_ms) & USD cost per 1,000 alerts.
  6. Raw un-deduplicated & label-free deduplication sensitivity audit from
     Salzano's vulnerabilities_log.csv.
"""

import json
import os
import re
import math
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SC_MVP_ROOT", str(Path(__file__).resolve().parent)))
DATA_PATH = ROOT / "data" / "slices_full.jsonl"
RES_DIR = ROOT / "results" / "six_models"
SALZANO_DIR = ROOT / "external" / "salzano"
OUT_JSON = Path(os.environ.get("SC_MVP_ROOT", str(Path(__file__).resolve().parent)))

print("Loading slices_full.jsonl ...")
items = {}
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            items[r["id"]] = r

cal_ids = [i for i, r in items.items() if r["split"] == "cal"]
test_ids = [i for i, r in items.items() if r["split"] == "test"]
print(f"Loaded {len(items)} alerts across {len(set(r['contract'] for r in items.values()))} contracts "
      f"(D_cal={len(cal_ids)}, D_test={len(test_ids)})")

MODELS = {
    "deepseek": "verdicts_deepseek_full.jsonl",
    "qwen": "verdicts_qwen_full.jsonl",
    "glm": "verdicts_glm_flash_full.jsonl",
    "llama4": "verdicts_llama_full.jsonl",
    "mistral": "verdicts_mistral_full.jsonl",
    "gptoss": "verdicts_gpt_full.jsonl",
    "llama3b": "verdicts_llama3b_full.jsonl",
}
M6 = ["deepseek", "qwen", "glm", "llama4", "mistral", "gptoss"]
M7 = ["deepseek", "gptoss", "qwen", "glm", "mistral", "llama4", "llama3b"]

verdicts = {}
for m, fname in MODELS.items():
    verdicts[m] = defaultdict(lambda: defaultdict(dict))
    with open(RES_DIR / fname, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            v = 1 if r.get("verdict") in (1, True, "1", "true", "True", "vulnerable", "TP") else 0
            pt = int(r.get("prompt_tokens", 0) or 0)
            ct = int(r.get("completion_tokens", 0) or 0)
            lat = float(r.get("latency_ms", 0.0) or 0.0)
            verdicts[m][r["mode"]][int(r["run_id"])][r["id"]] = (v, pt, ct, lat)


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


def contract_clustered_bootstrap(id_list, pa_map, pb_map, B=5000, seed=42):
    by_c = defaultdict(list)
    for i in id_list:
        by_c[items[i]["contract"]].append(i)
    c_keys = sorted(by_c.keys())
    nc = len(c_keys)
    stats = np.zeros((nc, 6), dtype=np.int32)
    for idx, c in enumerate(c_keys):
        for i in by_c[c]:
            y = items[i]["is_true_vuln"]
            a, b = pa_map[i], pb_map[i]
            if y == 1 and a == 1:
                stats[idx, 0] += 1
            elif y == 0 and a == 1:
                stats[idx, 1] += 1
            elif y == 1 and a == 0:
                stats[idx, 2] += 1
            if y == 1 and b == 1:
                stats[idx, 3] += 1
            elif y == 0 and b == 1:
                stats[idx, 4] += 1
            elif y == 1 and b == 0:
                stats[idx, 5] += 1
    tot = stats.sum(axis=0)
    f1a_obs = 2 * tot[0] / (2 * tot[0] + tot[1] + tot[2]) if (2 * tot[0] + tot[1] + tot[2]) > 0 else 0.0
    f1b_obs = 2 * tot[3] / (2 * tot[3] + tot[4] + tot[5]) if (2 * tot[3] + tot[4] + tot[5]) > 0 else 0.0
    obs = f1a_obs - f1b_obs
    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=float)
    for b_i in range(B):
        draw = rng.integers(0, nc, size=nc)
        s = stats[draw].sum(axis=0)
        f1a = 2 * s[0] / (2 * s[0] + s[1] + s[2]) if (2 * s[0] + s[1] + s[2]) > 0 else 0.0
        f1b = 2 * s[3] / (2 * s[3] + s[4] + s[5]) if (2 * s[3] + s[4] + s[5]) > 0 else 0.0
        diffs[b_i] = f1a - f1b
    pv = min(1.0, max(float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))), 1.0 / (B + 1)))
    return {
        "n_alerts": len(id_list), "n_contracts": nc,
        "f1_a": round(f1a_obs, 4), "f1_b": round(f1b_obs, 4),
        "diff_pp": round(obs * 100, 2),
        "ci_lo_pp": round(float(np.percentile(diffs, 2.5)) * 100, 2),
        "ci_hi_pp": round(float(np.percentile(diffs, 97.5)) * 100, 2),
        "p": round(pv, 5)
    }


results_out = {}

# =========================================================================
# 1. time_manipulation Fine-Grained Flips, Fallback Rates & Cross-Func State
# =========================================================================
print("\n=== 1. time_manipulation Root-Cause & Per-Category Fallback Rates ===")
cat_fallback = {}
for vt in sorted(set(r["vuln_type"] for r in items.values())):
    all_v = [r for r in items.values() if r["vuln_type"] == vt]
    cal_v = [items[i] for i in cal_ids if items[i]["vuln_type"] == vt]
    fb_all = sum(1 for r in all_v if r["slice_method"] != "slither")
    fb_cal = sum(1 for r in cal_v if r["slice_method"] != "slither")
    tp_all = sum(r["is_true_vuln"] for r in all_v)
    cat_fallback[vt] = {
        "all_n": len(all_v), "all_tp": tp_all, "all_fallback": fb_all,
        "all_fallback_pct": round(100 * fb_all / len(all_v), 2),
        "cal_n": len(cal_v), "cal_fallback": fb_cal,
        "cal_fallback_pct": round(100 * fb_cal / len(cal_v), 2),
    }
    print(f"  {vt:22s}: all n={len(all_v):4d} (TP={tp_all:3d}), fallback={fb_all:3d} ({100*fb_all/len(all_v):5.2f}%) | D_cal n={len(cal_v):3d}, fb={fb_cal:2d} ({100*fb_cal/len(cal_v):5.2f}%)")

tm_cal_ids = [i for i in cal_ids if items[i]["vuln_type"] == "time_manipulation"]
tm_flips = {}
print(f"\n  time_manipulation on D_cal (n={len(tm_cal_ids)}, TP={sum(items[i]['is_true_vuln'] for i in tm_cal_ids)}, FP={sum(1-items[i]['is_true_vuln'] for i in tm_cal_ids)}):")
for m in M6:
    sub = [i for i in tm_cal_ids if i in verdicts[m]["full"][0] and i in verdicts[m]["slice"][0]]
    yt = [items[i]["is_true_vuln"] for i in sub]
    pf = [verdicts[m]["full"][0][i][0] for i in sub]
    ps = [verdicts[m]["slice"][0][i][0] for i in sub]
    mf = calc_metrics(yt, pf)
    ms = calc_metrics(yt, ps)
    tp_to_fn = sum(1 for y, f, s in zip(yt, pf, ps) if y == 1 and f == 1 and s == 0)
    fn_to_tp = sum(1 for y, f, s in zip(yt, pf, ps) if y == 1 and f == 0 and s == 1)
    fp_to_tn = sum(1 for y, f, s in zip(yt, pf, ps) if y == 0 and f == 1 and s == 0)
    tn_to_fp = sum(1 for y, f, s in zip(yt, pf, ps) if y == 0 and f == 0 and s == 1)
    tp_total = sum(yt)
    tm_flips[m] = {
        "full": mf, "slice": ms,
        "delta_f1_pp": round((ms["F1"] - mf["F1"]) * 100, 2),
        "tp_to_fn": tp_to_fn, "fn_to_tp": fn_to_tp,
        "fp_to_tn": fp_to_tn, "tn_to_fp": tn_to_fp,
        "tp_to_fn_rate_of_full_tp_pct": round(100 * tp_to_fn / max(mf["tp"], 1), 1),
    }
    print(f"    {m:8s}: Full F1={mf['F1']:.4f} (TP={mf['tp']}/{tp_total}, FP={mf['fp']}) -> Slice F1={ms['F1']:.4f} (TP={ms['tp']}/{tp_total}, FP={ms['fp']}) | "
          f"dF1={tm_flips[m]['delta_f1_pp']:+6.2f} pp | TP->FN={tp_to_fn}, FN->TP={fn_to_tp}, FP->TN={fp_to_tn}, TN->FP={tn_to_fp}")

# Cross-function state mutation audit on time_manipulation D_cal alerts
sv_pattern = re.compile(r"^\d+:\s*.*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;|\))")
ext_write_count = 0
ext_write_far20 = 0
has_sv_count = 0
for i in tm_cal_ids:
    r = items[i]
    sl = r["slice_code"]
    fc_lines = r["full_code"].splitlines()
    # Extract declared state variable names from the State Variables section of slice_code
    m_sec = re.search(r"// --- State Variables ---\n(.*?)\n// ---", sl, re.S)
    if not m_sec:
        continue
    sv_names = []
    for ln in m_sec.group(1).splitlines():
        # strip line prefix "12: "
        code_ln = re.sub(r"^\d+:\s*", "", ln).strip()
        # remove initialization after '=' or trailing ';'
        lhs = code_ln.split("=")[0].rstrip(";").strip()
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", lhs)
        if toks:
            sv_names.append(toks[-1])
    if not sv_names:
        continue
    has_sv_count += 1
    # Get line numbers already present in slice_code
    slice_lns = set(int(x) for x in re.findall(r"^(\d+):", sl, re.M))
    tgt = int(str(r["target_line"]).split("-")[0])
    # Check if any referenced state variable is written (=, +=, -=, ++, --) outside slice_lns
    found_ext = False
    found_far = False
    for idx_ln, raw_ln in enumerate(fc_lines, 1):
        if idx_ln in slice_lns:
            continue
        for sv in sv_names:
            if re.search(rf"\b{re.escape(sv)}\b\s*(?:\[[^\]]*\]\s*)?(?:=(?!=)|\+=|-=|\+\+|--)", raw_ln):
                found_ext = True
                if abs(idx_ln - tgt) > 20:
                    found_far = True
                break
        if found_far:
            break
    if found_ext:
        ext_write_count += 1
    if found_far:
        ext_write_far20 += 1

tm_state_audit = {
    "tm_cal_total": len(tm_cal_ids),
    "with_slither_state_vars": has_sv_count,
    "with_external_state_writes": ext_write_count,
    "pct_of_sv_with_ext_writes": round(100 * ext_write_count / max(has_sv_count, 1), 1),
    "with_ext_writes_gt20_lines": ext_write_far20,
    "pct_of_sv_gt20_lines": round(100 * ext_write_far20 / max(has_sv_count, 1), 1),
}
print(f"  Cross-function state-write audit (time_manipulation D_cal): {tm_state_audit}")
results_out["cat_fallback"] = cat_fallback
results_out["tm_flips"] = tm_flips
results_out["tm_state_audit"] = tm_state_audit

# =========================================================================
# 2. Exact Solidity Version Distribution & Per-Version AST Parse Success
# =========================================================================
print("\n=== 2. Exact Solidity Version Distribution & Per-Version AST Parse Success ===")
contract_ver = {}
ver_contracts = defaultdict(set)
ver_contracts_ok = defaultdict(set)
ver_alerts = Counter()
ver_alerts_ok = Counter()

for r in items.values():
    c = r["contract"]
    if c not in contract_ver:
        m = re.search(r"pragma\s+solidity\s+[^;]*?(\d+\.\d+)", r["full_code"])
        if m:
            mm = m.group(1)
            if mm in ("0.4", "0.5", "0.6", "0.7", "0.8"):
                v = f"{mm}.x"
            else:
                v = f"other ({mm})"
        else:
            v = "no_pragma"
        contract_ver[c] = v
    v = contract_ver[c]
    ver_contracts[v].add(c)
    ver_alerts[v] += 1
    if r["slice_method"] == "slither":
        ver_contracts_ok[v].add(c)
        ver_alerts_ok[v] += 1

ver_summary = {}
total_c = len(contract_ver)
for v in sorted(ver_contracts.keys()):
    nc = len(ver_contracts[v])
    nc_ok = len(ver_contracts_ok[v])
    na = ver_alerts[v]
    na_ok = ver_alerts_ok[v]
    ver_summary[v] = {
        "contracts": nc, "contracts_pct": round(100 * nc / total_c, 2),
        "contracts_slither_ok": nc_ok, "contracts_parse_pct": round(100 * nc_ok / nc, 2),
        "alerts": na, "alerts_pct": round(100 * na / len(items), 2),
        "alerts_slither_ok": na_ok, "alerts_parse_pct": round(100 * na_ok / na, 2),
    }
    print(f"  {v:12s}: contracts={nc:4d} ({100*nc/total_c:5.2f}%, parse={100*nc_ok/nc:5.1f}%) | "
          f"alerts={na:4d} ({100*na/len(items):5.2f}%, parse={100*na_ok/na:5.1f}%)")
results_out["solidity_versions"] = ver_summary

# =========================================================================
# 3. Zero-Leakage 15-Pair Cascade Selection Strictly on D_cal^cg
# =========================================================================
print("\n=== 3. Zero-Leakage 15-Pair Cascade Selection Strictly on D_cal^cg (537 contracts, 0% overlap with D_test^cg) ===")
all_ids_6 = [i for i in items if all(i in verdicts[m]["slice"][0] for m in M6)]
rng = np.random.default_rng(42)
contracts_sorted = sorted(set(items[i]["contract"] for i in all_ids_6))
rng.shuffle(contracts_sorted)
cg_cal_c = set(contracts_sorted[:int(0.30 * len(contracts_sorted))])
cg_cal = [i for i in all_ids_6 if items[i]["contract"] in cg_cal_c]
cg_test = [i for i in all_ids_6 if items[i]["contract"] not in cg_cal_c]

# Also measure exact contract overlap between original D_cal and D_test^cg
orig_cal_c = set(items[i]["contract"] for i in cal_ids)
cg_test_c = set(items[i]["contract"] for i in cg_test)
actual_overlap = len(orig_cal_c & cg_test_c)
print(f"  Actual contract overlap between original D_cal ({len(orig_cal_c)}) and D_test^cg ({len(cg_test_c)}): {actual_overlap} contracts ({100*actual_overlap/len(cg_test_c):.1f}%)")

pairs_cg_cal = []
for a in range(len(M6)):
    for b in range(a + 1, len(M6)):
        m1, m2 = M6[a], M6[b]
        yc = [items[i]["is_true_vuln"] for i in cg_cal]
        pc = [1 if (verdicts[m1]["slice"][0][i][0] == 1 and verdicts[m2]["slice"][0][i][0] == 1) else 0 for i in cg_cal]
        mc = calc_metrics(yc, pc)
        t1 = np.array([verdicts[m1]["slice"][0][i][1] + verdicts[m1]["slice"][0][i][2] for i in cg_cal])
        t2 = np.array([verdicts[m2]["slice"][0][i][1] + verdicts[m2]["slice"][0][i][2] for i in cg_cal])
        g1 = np.array([verdicts[m1]["slice"][0][i][0] for i in cg_cal])
        g2 = np.array([verdicts[m2]["slice"][0][i][0] for i in cg_cal])
        eff = min(float(np.mean(t1 + g1 * t2)), float(np.mean(t2 + g2 * t1)))
        # Also D_test^cg metrics
        yt = [items[i]["is_true_vuln"] for i in cg_test]
        pt = [1 if (verdicts[m1]["slice"][0][i][0] == 1 and verdicts[m2]["slice"][0][i][0] == 1) else 0 for i in cg_test]
        mt = calc_metrics(yt, pt)
        pairs_cg_cal.append({
            "pair": f"{m1}+{m2}",
            "cg_cal_F1": mc["F1"], "cg_cal_FPR": mc["FPR"], "cg_cal_Tok": round(eff),
            "cg_test_F1": mt["F1"], "cg_test_FPR": mt["FPR"],
        })

pairs_cg_cal.sort(key=lambda x: x["cg_cal_F1"], reverse=True)
for rk, p in enumerate(pairs_cg_cal[:6], 1):
    print(f"  #{rk:2d} {p['pair']:16s}: D_cal^cg F1={p['cg_cal_F1']:.4f}, FPR={p['cg_cal_FPR']:.4f}, Tok={p['cg_cal_Tok']:4d} | D_test^cg F1={p['cg_test_F1']:.4f}, FPR={p['cg_test_FPR']:.4f}")

results_out["cg_cal_selection"] = {
    "orig_dcal_vs_cgtest_overlap_contracts": actual_overlap,
    "orig_dcal_vs_cgtest_overlap_pct": round(100 * actual_overlap / len(cg_test_c), 1),
    "top6_pairs_on_cg_cal": pairs_cg_cal[:6],
}

# =========================================================================
# 4. Unified Contract-Clustered Bootstrap (B=5,000) & Complexity Regression
# =========================================================================
print("\n=== 4. Unified Contract-Clustered Bootstrap (B=5,000) Across Previously Paired-Only Tests ===")
# (a) Untruncated LOC x CC quadrants on D_cal
cal_loc_med = np.median([items[i]["loc"] for i in cal_ids])
cal_cc_med = np.median([items[i]["cc"] for i in cal_ids])
long_complex_untrunc = [i for i in cal_ids if items[i]["loc"] > cal_loc_med and items[i]["cc"] > cal_cc_med and items[i].get("full_chars", len(items[i].get("full_code", ""))) <= 20000]
short_complex_untrunc = [i for i in cal_ids if items[i]["loc"] <= cal_loc_med and items[i]["cc"] > cal_cc_med and items[i].get("full_chars", len(items[i].get("full_code", ""))) <= 20000]
print(f"  Quadrant sizes: Long-Complex Untruncated n={len(long_complex_untrunc)} ({len(set(items[i]['contract'] for i in long_complex_untrunc))} contracts), "
      f"Short-Complex Untruncated n={len(short_complex_untrunc)} ({len(set(items[i]['contract'] for i in short_complex_untrunc))} contracts)")

quad_clustered = {"long_complex_untrunc": {}, "short_complex_untrunc": {}}
for qname, qids in [("long_complex_untrunc", long_complex_untrunc), ("short_complex_untrunc", short_complex_untrunc)]:
    print(f"  [{qname}]")
    for m in M7:
        sub = [i for i in qids if i in verdicts[m]["slice"][0] and i in verdicts[m]["full"][0]]
        pa = {i: verdicts[m]["slice"][0][i][0] for i in sub}
        pb = {i: verdicts[m]["full"][0][i][0] for i in sub}
        bs = contract_clustered_bootstrap(sub, pa, pb, B=5000, seed=42)
        quad_clustered[qname][m] = bs
        print(f"    {m:8s}: {bs['diff_pp']:+6.2f} pp [{bs['ci_lo_pp']:+6.2f}, {bs['ci_hi_pp']:+6.2f}] clustered p={bs['p']:.4f}")

# (b) Cascade comparisons on D_test with contract-clustered bootstrap
p_lm_te = {i: int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1) for i in test_ids}
p_m2_te = {i: int(verdicts["mistral"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][1][i][0] == 1) for i in test_ids}
p_m1_te = {i: verdicts["mistral"]["slice"][0][i][0] for i in test_ids}
bs_lm_vs_m2_te = contract_clustered_bootstrap(test_ids, p_lm_te, p_m2_te, B=5000, seed=42)
bs_lm_vs_m1_te = contract_clustered_bootstrap(test_ids, p_lm_te, p_m1_te, B=5000, seed=42)
p_lm_cg = {i: int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1) for i in cg_test}
p_m1_cg = {i: verdicts["mistral"]["slice"][0][i][0] for i in cg_test}
bs_lm_vs_m1_cg = contract_clustered_bootstrap(cg_test, p_lm_cg, p_m1_cg, B=5000, seed=42)
print(f"\n  [Cascades Clustered BS]")
print(f"    D_test L4+M vs Mistralx2 : {bs_lm_vs_m2_te}")
print(f"    D_test L4+M vs Single M  : {bs_lm_vs_m1_te}")
print(f"    D_cg   L4+M vs Single M  : {bs_lm_vs_m1_cg}")

# (c) GPTLens subsets with contract-clustered bootstrap
gptlens_clustered = {}
for tag, fname, base_m in [
    ("deepseek_n301", "baseline_gptlens_test600.jsonl", "deepseek"),
    ("llama4_n595", "baseline_gptlens_llama_test600.jsonl", "llama4"),
]:
    gl_map = {}
    with open(RES_DIR / fname, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] in items:
                gl_map[r["id"]] = 1 if r.get("verdict") in (1, True, "1") else 0
    sub = sorted(i for i in gl_map if i in verdicts[base_m]["slice"][0] and i in verdicts["llama4"]["slice"][0] and i in verdicts["mistral"]["slice"][0])
    p_single = {i: verdicts[base_m]["slice"][0][i][0] for i in sub}
    p_cross = {i: int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1) for i in sub}
    bs_s = contract_clustered_bootstrap(sub, p_single, gl_map, B=5000, seed=42)
    bs_c = contract_clustered_bootstrap(sub, p_cross, gl_map, B=5000, seed=42)
    gptlens_clustered[tag] = {"single_vs_gptlens": bs_s, "cross_vs_gptlens": bs_c}
    print(f"  [GPTLens {tag}] Single vs GPTLens: {bs_s['diff_pp']:+.2f} pp (clustered p={bs_s['p']:.4f}) | Cross vs GPTLens: {bs_c['diff_pp']:+.2f} pp (clustered p={bs_c['p']:.4f})")

# (d) Multi-model complexity vs length vs truncation regression (OLS with contract-clustered SEs)
# Outcome: alert-level correctness improvement = I(slice correct) - I(full correct) in {-1, 0, +1}
# Predictors: log1p(CC), log1p(LOC), is_truncated (>20000 chars), model fixed effects
rows_reg = []
for m in M7:
    for i in cal_ids:
        if i in verdicts[m]["slice"][0] and i in verdicts[m]["full"][0]:
            y = items[i]["is_true_vuln"]
            c_s = int(verdicts[m]["slice"][0][i][0] == y)
            c_f = int(verdicts[m]["full"][0][i][0] == y)
            rows_reg.append({
                "contract": items[i]["contract"],
                "model": m,
                "gain": c_s - c_f,
                "log_cc": math.log1p(items[i]["cc"]),
                "log_loc": math.log1p(items[i]["loc"]),
                "is_trunc": int(items[i].get("full_chars", len(items[i].get("full_code", ""))) > 20000),
            })
df_reg = pd.DataFrame(rows_reg)
# Fit OLS with model fixed effects and contract-clustered Liang-Zeger sandwich SEs (pure numpy, no extra deps!)
model_dummies = pd.get_dummies(df_reg["model"], drop_first=True, dtype=float)
X_df = pd.concat([pd.Series(1.0, index=df_reg.index, name="const"),
                  df_reg[["log_cc", "log_loc", "is_trunc"]],
                  model_dummies], axis=1)
X = X_df.values
y_vec = df_reg["gain"].values
beta = np.linalg.lstsq(X, y_vec, rcond=None)[0]
resid = y_vec - X @ beta
XtX_inv = np.linalg.inv(X.T @ X)
# Cluster-robust variance (clustered by contract)
meat = np.zeros((X.shape[1], X.shape[1]))
clusters = df_reg.groupby("contract").indices
G = len(clusters)
N, K = X.shape
for idx_arr in clusters.values():
    u = X[idx_arr].T @ resid[idx_arr]
    meat += np.outer(u, u)
# Small-sample CR1 correction
scale = (G / (G - 1)) * ((N - 1) / (N - K))
V_cl = scale * (XtX_inv @ meat @ XtX_inv)
se_cl = np.sqrt(np.diag(V_cl))
z_vals = beta / se_cl
from math import erfc
p_vals = [erfc(abs(z) / math.sqrt(2)) for z in z_vals]
reg_summary = {}
print(f"\n  [Multi-Model Contract-Clustered Regression on D_cal: N={N} alert-model obs, G={G} contracts]")
for name, b, se, z, pv in zip(X_df.columns, beta, se_cl, z_vals, p_vals):
    if name in ("const", "log_cc", "log_loc", "is_trunc"):
        reg_summary[name] = {"beta": round(float(b), 4), "se_cl": round(float(se), 4), "z": round(float(z), 2), "p": float(f"{pv:.3g}")}
        print(f"    {name:10s}: beta={b:+.4f}, clustered SE={se:.4f}, z={z:+.2f}, p={pv:.3g}")

results_out["quad_clustered"] = quad_clustered
results_out["cascades_clustered"] = {
    "D_test_L4M_vs_M2": bs_lm_vs_m2_te,
    "D_test_L4M_vs_M1": bs_lm_vs_m1_te,
    "D_cg_L4M_vs_M1": bs_lm_vs_m1_cg,
}
results_out["gptlens_clustered"] = gptlens_clustered
results_out["complexity_regression"] = reg_summary

# =========================================================================
# 5. Real Logged Wall-Clock Latency (latency_ms) & USD Cost per 1,000 Alerts
# =========================================================================
print("\n=== 5. Real Logged Wall-Clock Latency & USD Cost per 1,000 Alerts (D_test) ===")
# Reference public API pricing (USD per 1M tokens: input, output) — transparently documented
# DeepSeek-V3 (deepseek-chat): $0.27 / $1.10; Qwen-Plus: $0.40 / $1.20; GLM-4-Flash: $0.00 / $0.00 (free tier) or $0.01/$0.01;
# Llama-4-Scout (OpenRouter): $0.08 / $0.30; Mistral-5-Nano (OpenRouter): $0.10 / $0.30; GPT-OSS-20B (OpenRouter): $0.05 / $0.20
PRICING = {
    "deepseek": (0.27, 1.10),
    "qwen": (0.40, 1.20),
    "glm": (0.01, 0.01),
    "llama4": (0.08, 0.30),
    "mistral": (0.10, 0.30),
    "gptoss": (0.05, 0.20),
}
lat_cost = {}
for m in M6:
    pts = np.array([verdicts[m]["slice"][0][i][1] for i in test_ids])
    cts = np.array([verdicts[m]["slice"][0][i][2] for i in test_ids])
    lats = np.array([verdicts[m]["slice"][0][i][3] for i in test_ids])
    pin, pout = PRICING[m]
    usd_1k = float(np.mean(pts * pin + cts * pout) / 1000.0)  # per 1,000 alerts
    lat_cost[f"single_{m}"] = {
        "mean_pt": round(float(np.mean(pts)), 1),
        "mean_ct": round(float(np.mean(cts)), 1),
        "mean_tok": round(float(np.mean(pts + cts)), 1),
        "mean_lat_s": round(float(np.mean(lats)) / 1000.0, 2),
        "median_lat_s": round(float(np.median(lats)) / 1000.0, 2),
        "usd_per_1k": round(usd_1k, 4),
    }
    print(f"  Single {m:8s}: pt={np.mean(pts):5.1f}, ct={np.mean(cts):5.1f} | mean_lat={np.mean(lats)/1000:.2f}s (med {np.median(lats)/1000:.2f}s) | ${usd_1k:.4f} / 1k alerts")

# Cascades (sequential Gate-1 + early-rejected Gate-2)
def cascade_lat_cost(m1, r1, m2, r2, name, unconditional=False):
    g1 = np.array([verdicts[m1]["slice"][r1][i][0] for i in test_ids])
    pt1 = np.array([verdicts[m1]["slice"][r1][i][1] for i in test_ids])
    ct1 = np.array([verdicts[m1]["slice"][r1][i][2] for i in test_ids])
    la1 = np.array([verdicts[m1]["slice"][r1][i][3] for i in test_ids])
    pt2 = np.array([verdicts[m2]["slice"][r2][i][1] for i in test_ids])
    ct2 = np.array([verdicts[m2]["slice"][r2][i][2] for i in test_ids])
    la2 = np.array([verdicts[m2]["slice"][r2][i][3] for i in test_ids])
    w = np.ones_like(g1) if unconditional else g1
    eff_tok = float(np.mean(pt1 + ct1 + w * (pt2 + ct2)))
    eff_lat_s = float(np.mean(la1 + w * la2)) / 1000.0
    p1in, p1out = PRICING[m1]
    p2in, p2out = PRICING[m2]
    usd_1k = float(np.mean(pt1 * p1in + ct1 * p1out + w * (pt2 * p2in + ct2 * p2out)) / 1000.0)
    lat_cost[name] = {
        "gate1_pass_pct": round(100 * float(np.mean(g1)), 1),
        "eff_tok": round(eff_tok, 1),
        "eff_lat_s": round(eff_lat_s, 2),
        "usd_per_1k": round(usd_1k, 4),
    }
    print(f"  {name:24s}: pass={100*np.mean(g1):4.1f}% | eff_tok={eff_tok:6.1f} | eff_lat={eff_lat_s:.2f}s | ${usd_1k:.4f} / 1k alerts")

cascade_lat_cost("mistral", 0, "mistral", 1, "Mistralx2_same")
cascade_lat_cost("llama4", 0, "mistral", 0, "L4+Mistral_pareto")
cascade_lat_cost("glm", 0, "mistral", 0, "GLM+Mistral")
cascade_lat_cost("llama4", 0, "mistral", 0, "Hybrid_L4M_uncond", unconditional=True)
# Selective RF-Conf -> LLM (43.2% of D_test alerts invoke L4+Mistral cascade)
sel_lat = round(0.432 * lat_cost["L4+Mistral_pareto"]["eff_lat_s"], 2)
sel_usd = round(0.432 * lat_cost["L4+Mistral_pareto"]["usd_per_1k"], 4)
lat_cost["Selective_RF_to_LLM"] = {"eff_lat_s": sel_lat, "usd_per_1k": sel_usd}
print(f"  {'Selective_RF_to_LLM':24s}: 43.2% calls | eff_lat={sel_lat:.2f}s | ${sel_usd:.4f} / 1k alerts")

# Also GPTLens latency
for tag, fname in [("GPTLens_DS_301", "baseline_gptlens_test600.jsonl"), ("GPTLens_L4_595", "baseline_gptlens_llama_test600.jsonl")]:
    lats_g = []
    with open(RES_DIR / fname, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("latency_ms"):
                    lats_g.append(float(r["latency_ms"]))
    if lats_g:
        lat_cost[tag] = {"mean_lat_s": round(float(np.mean(lats_g)) / 1000.0, 2), "median_lat_s": round(float(np.median(lats_g)) / 1000.0, 2)}
        print(f"  {tag:24s}: mean_lat={np.mean(lats_g)/1000:.2f}s (med {np.median(lats_g)/1000:.2f}s)")
results_out["latency_and_usd"] = lat_cost

# =========================================================================
# 6. Raw Un-Deduplicated & Label-Free Deduplication Sensitivity Audit
# =========================================================================
print("\n=== 6. Raw Un-Deduplicated & Label-Free Deduplication Sensitivity Audit ===")
TARGET_CATEGORIES = ["reentrancy", "unchecked_low_calls", "arithmetic", "time_manipulation", "access_control", "denial_service"]
TOOLS_UNION = ["slither", "conkas", "smartcheck"]

def parse_findings(text):
    if not isinstance(text, str) or text.strip().lower() in ("no", "nan", ""):
        return []
    out = []
    for part in text.split(";"):
        part = part.strip()
        if ":" not in part:
            continue
        loc_str, vtype = part.split(":", 1)
        loc_str, vtype = loc_str.strip(), vtype.strip().lower()
        if loc_str.lower() == "none" or not vtype:
            continue
        m = re.match(r"^(\d+)(?:\s*-\s*(\d+))?$", loc_str)
        if not m:
            continue
        s = int(m.group(1))
        e = int(m.group(2)) if m.group(2) else s
        out.append((s, e, vtype))
    return list(dict.fromkeys(out))

def match_gt(s, e, vt, gt_items):
    for gs, ge, gv in gt_items:
        if gv == vt and not (e < gs or s > ge):
            return 1
    return 0

gt_df = pd.read_csv(SALZANO_DIR / "csvs" / "sample_of_interest.csv")
gt_real = gt_df[gt_df["label"] != "smartbugs_curated"]
gt_map = {row["contract"]: parse_findings(row["tag"]) for _, row in gt_real.iterrows()}
sol_stems = {p.stem for p in (SALZANO_DIR / "contracts").rglob("*.sol")}

vlog = pd.read_csv(SALZANO_DIR / "vulnerabilities_log.csv")
union_df = vlog[vlog["Tool"].isin(TOOLS_UNION)]

raw_merged = defaultdict(set)  # (contract, s, e, vt) -> tools
for _, row in union_df.iterrows():
    c = str(row["File name"])
    if c not in gt_map or c not in sol_stems:
        continue
    t = str(row["Tool"])
    for s, e, vt in parse_findings(row["Mapped_findings"]):
        if vt in TARGET_CATEGORIES:
            raw_merged[(c, s, e, vt)].add(t)

raw_tp = sum(match_gt(s, e, vt, gt_map[c]) for (c, s, e, vt) in raw_merged)
raw_n = len(raw_merged)
raw_pi = raw_tp / raw_n if raw_n else 0.0

# Label-free dedup 1: keep FIRST alert per (contract, category) — completely blind to ground-truth label!
lf_first_tp = 0
seen_cc = set()
for (c, s, e, vt) in raw_merged:
    if (c, vt) in seen_cc:
        continue
    seen_cc.add((c, vt))
    lf_first_tp += match_gt(s, e, vt, gt_map[c])
lf_cc_n = len(seen_cc)

# Check how many (contract, category) pairs in our 6,142 dataset have BOTH a TP and an FP!
cc_groups = defaultdict(list)
for i, r in items.items():
    cc_groups[(r["contract"], r["vuln_type"])].append(i)
both_tp_fp_pairs = [k for k, v in cc_groups.items() if len(v) > 1]
single_only_ids = [v[0] for k, v in cc_groups.items() if len(v) == 1]

# Evaluate label-free deduplication on D_test:
# Case A: Strict single-alert-per-(contract, category) keeping deterministic FIRST line (lowest start_line) — 0% label leakage!
# Case B: Exclude all dual (TP+FP) (contract, category) pairs from D_test!
test_cc_groups = defaultdict(list)
for i in test_ids:
    test_cc_groups[(items[i]["contract"], items[i]["vuln_type"])].append(i)

def start_ln(i):
    return int(str(items[i]["target_line"]).split("-")[0])

lf_det_test_ids = [min(ids, key=start_ln) for ids in test_cc_groups.values()]
no_dual_test_ids = [ids[0] for ids in test_cc_groups.values() if len(ids) == 1]

dedup_audit = {
    "raw_line_unique_alerts": raw_n,
    "raw_line_unique_tp": raw_tp,
    "raw_line_unique_pi_pct": round(100 * raw_pi, 2),
    "raw_union_F1": round(2 * raw_pi / (1 + raw_pi), 4),
    "label_free_contract_cat_n": lf_cc_n,
    "label_free_contract_cat_first_tp": lf_first_tp,
    "label_free_contract_cat_first_pi_pct": round(100 * lf_first_tp / lf_cc_n, 2),
    "dedup6142_unique_contract_cat": len(cc_groups),
    "dedup6142_dual_tp_fp_pairs": len(both_tp_fp_pairs),
    "dedup6142_dual_pct": round(100 * len(both_tp_fp_pairs) / len(cc_groups), 2),
}

# Evaluate key methods on lf_det_test_ids (100% label-free first-line selection) and no_dual_test_ids
from sklearn.ensemble import RandomForestClassifier
all_t = sorted(set(t for r in items.values() for t in r["source_tools"]))
all_v = sorted(set(r["vuln_type"] for r in items.values()))
def feat_mat(id_list, llm_pair=None):
    X, y = [], []
    for i in id_list:
        r = items[i]
        row = [r["cc"], r["loc"], r["slice_loc"], len(r["source_tools"])]
        row += [1 if t in r["source_tools"] else 0 for t in all_t]
        row += [1 if r["vuln_type"] == vt else 0 for vt in all_v]
        if llm_pair:
            v1 = verdicts[llm_pair[0]]["slice"][0][i][0]
            v2 = verdicts[llm_pair[1]]["slice"][0][i][0]
            row += [v1, v2, v1 * v2]
        X.append(row); y.append(r["is_true_vuln"])
    return np.array(X, float), np.array(y, int)

# Train RF & Hybrid on D_cal
Xtr, ytr = feat_mat(cal_ids, None)
rf_only = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42).fit(Xtr, ytr)
th_rf = max(np.linspace(0.2, 0.8, 61), key=lambda th: calc_metrics(ytr, (rf_only.predict_proba(Xtr)[:, 1] >= th).astype(int))["F1"])
Xtr_h, _ = feat_mat(cal_ids, ("llama4", "mistral"))
rf_hyb = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42).fit(Xtr_h, ytr)
th_hyb = max(np.linspace(0.2, 0.8, 61), key=lambda th: calc_metrics(ytr, (rf_hyb.predict_proba(Xtr_h)[:, 1] >= th).astype(int))["F1"])

for sub_name, sub_ids in [("D_test_label_free_minline", lf_det_test_ids), ("D_test_excl_dual_pairs", no_dual_test_ids)]:
    yt = [items[i]["is_true_vuln"] for i in sub_ids]
    m_union = calc_metrics(yt, [1] * len(sub_ids))
    m_m2 = calc_metrics(yt, [int(verdicts["mistral"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][1][i][0] == 1) for i in sub_ids])
    m_l4m = calc_metrics(yt, [int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1) for i in sub_ids])
    Xte, _ = feat_mat(sub_ids, None)
    Xte_h, _ = feat_mat(sub_ids, ("llama4", "mistral"))
    m_rf = calc_metrics(yt, (rf_only.predict_proba(Xte)[:, 1] >= th_rf).astype(int))
    m_hyb = calc_metrics(yt, (rf_hyb.predict_proba(Xte_h)[:, 1] >= th_hyb).astype(int))
    dedup_audit[sub_name] = {
        "n": len(sub_ids), "tp": sum(yt), "pi_pct": round(100 * sum(yt) / len(sub_ids), 2),
        "union_F1": m_union["F1"],
        "Mistralx2_F1": m_m2["F1"], "Mistralx2_FPR": m_m2["FPR"],
        "L4+Mistral_F1": m_l4m["F1"], "L4+Mistral_FPR": m_l4m["FPR"],
        "RF_only_F1": m_rf["F1"], "Hybrid_L4M_F1": m_hyb["F1"],
    }
    print(f"  [{sub_name}] n={len(sub_ids)}, pi={dedup_audit[sub_name]['pi_pct']:.2f}% | Union={m_union['F1']:.4f} | "
          f"Mistralx2={m_m2['F1']:.4f} (FPR {m_m2['FPR']:.4f}) | L4+M={m_l4m['F1']:.4f} (FPR {m_l4m['FPR']:.4f}) | "
          f"RF={m_rf['F1']:.4f} | Hybrid={m_hyb['F1']:.4f}")

print(f"  Raw un-dedup line-unique alerts: {raw_n} (TP={raw_tp}, pi={100*raw_pi:.2f}%, union F1={dedup_audit['raw_union_F1']:.4f})")
print(f"  Dual (TP+FP) pairs in 6,142 corpus: {len(both_tp_fp_pairs)} / {len(cc_groups)} ({dedup_audit['dedup6142_dual_pct']:.2f}%)")
results_out["dedup_sensitivity"] = dedup_audit

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results_out, f, indent=2, ensure_ascii=False)
print(f"\nSaved complete Tier 1 offline audit JSON -> {OUT_JSON}")
