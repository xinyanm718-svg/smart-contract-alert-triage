import os
#!/usr/bin/env python3
"""
Complete Plan B Statistical Audit (100% Real Logged Data):
  1. Strict Zero-Overlap D_test^cg FULL Table 3 Metrics (P, R, FPR, F1, F2, Tok, Lat, $/1k)
     + Contract-Clustered 95% CI & 90% TOST CI (B=5,000, seed=42).
  2. Complete 2x2 Untruncated LOC x CC Quadrant Audit across ALL 7 models (incl. n=78 / n=84 long low-CC).
  3. Per-Category OOB Threshold Calibration (theta_c*) & Balanced Weight Ablation on Strict D_test^cg.
  4. DeepSeek-V3 Cross-Endpoint 6-Category Audit (n=300): Direct Dec.24-25 vs Direct Dec.30 (with raw text)
     vs OpenRouter Dec.30 (with raw text), per-category F1/R/TP & raw-text JSON compliance audit!
  5. Sliced-Input GPTLens Exact Matched Evaluation (n=301 DeepSeek-V3 & n=595 Llama-4-Scout):
     Full GPTLens vs Sliced GPTLens vs Same-Backbone Single Slice vs Cross-2 Cascade (with latency_ms, USD, cl. p).
  6. Expanded Live reasoning_tokens Telemetry (n=25 stratified alerts/model across 3 models).
"""
import json, math
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

MVP = Path(os.environ.get("SC_MVP_ROOT", str(Path(__file__).resolve().parent)))
WORK = Path(__file__).resolve().parent
RES = MVP / "results" / "six_models"
T2O = WORK / "tier2_results"

items = {r["id"]: r for r in (json.loads(l) for l in open(MVP / "data" / "slices_full.jsonl", encoding="utf-8") if l.strip())}
cal_ids = [i for i, r in items.items() if r["split"] == "cal"]
test_ids = [i for i, r in items.items() if r["split"] == "test"]

MODELS = {
    "deepseek": "verdicts_deepseek_full.jsonl", "qwen": "verdicts_qwen_full.jsonl",
    "glm": "verdicts_glm_flash_full.jsonl", "llama4": "verdicts_llama_full.jsonl",
    "mistral": "verdicts_mistral_full.jsonl", "gptoss": "verdicts_gpt_full.jsonl",
    "llama3b": "verdicts_llama3b_full.jsonl",
}
M6 = ["deepseek", "qwen", "glm", "llama4", "mistral", "gptoss"]
M7 = ["deepseek", "gptoss", "qwen", "glm", "mistral", "llama4", "llama3b"]
PRICING = {
    "deepseek": (0.27, 1.10), "qwen": (0.40, 1.20), "glm": (0.01, 0.01),
    "llama4": (0.08, 0.30), "mistral": (0.10, 0.30), "gptoss": (0.05, 0.20),
}

verdicts = {}
for m, fn in MODELS.items():
    verdicts[m] = defaultdict(lambda: defaultdict(dict))
    for l in open(RES / fn, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            v = 1 if r.get("verdict") in (1, True, "1", "true", "True") else 0
            pt = int(r.get("prompt_tokens", 0) or 0)
            ct = int(r.get("completion_tokens", 0) or 0)
            lat = float(r.get("latency_ms", 0.0) or 0.0)
            verdicts[m][r["mode"]][int(r["run_id"])][r["id"]] = (v, pt, ct, lat)

def met(yt, yp):
    yt, yp = np.asarray(yt, int), np.asarray(yp, int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    f2 = 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(n=len(yt), tp=tp, fp=fp, fn=fn, tn=tn,
                P=round(p, 4), R=round(r, 4), FPR=round(fpr, 4), F1=round(f1, 4), F2=round(f2, 4))

def clustered_bs(id_list, pa_map, pb_map, B=5000, seed=42):
    by_c = defaultdict(list)
    for i in id_list:
        by_c[items[i]["contract"]].append(i)
    ckeys = sorted(by_c.keys())
    nc = len(ckeys)
    stats = np.zeros((nc, 6), dtype=np.int32)
    for idx, c in enumerate(ckeys):
        for i in by_c[c]:
            y = items[i]["is_true_vuln"]
            a, b = pa_map[i], pb_map[i]
            if y == 1 and a == 1: stats[idx, 0] += 1
            elif y == 0 and a == 1: stats[idx, 1] += 1
            elif y == 1 and a == 0: stats[idx, 2] += 1
            if y == 1 and b == 1: stats[idx, 3] += 1
            elif y == 0 and b == 1: stats[idx, 4] += 1
            elif y == 1 and b == 0: stats[idx, 5] += 1
    tot = stats.sum(axis=0)
    fa0 = 2 * tot[0] / (2 * tot[0] + tot[1] + tot[2]) if (2 * tot[0] + tot[1] + tot[2]) else 0.0
    fb0 = 2 * tot[3] / (2 * tot[3] + tot[4] + tot[5]) if (2 * tot[3] + tot[4] + tot[5]) else 0.0
    obs = fa0 - fb0
    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=float)
    for bi in range(B):
        s = stats[rng.integers(0, nc, size=nc)].sum(axis=0)
        fa = 2 * s[0] / (2 * s[0] + s[1] + s[2]) if (2 * s[0] + s[1] + s[2]) else 0.0
        fb = 2 * s[3] / (2 * s[3] + s[4] + s[5]) if (2 * s[3] + s[4] + s[5]) else 0.0
        diffs[bi] = fa - fb
    pv = min(1.0, max(float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))), 1.0 / (B + 1)))
    return {
        "diff_pp": round(obs * 100, 2),
        "ci95": [round(float(np.percentile(diffs, 2.5)) * 100, 2), round(float(np.percentile(diffs, 97.5)) * 100, 2)],
        "ci90": [round(float(np.percentile(diffs, 5.0)) * 100, 2), round(float(np.percentile(diffs, 95.0)) * 100, 2)],
        "p": round(pv, 4),
    }

def cost_pair(id_list, m1, m2=None, run2=0, early=True):
    toks, lats, usds = [], [], []
    p1i, p1o = PRICING[m1]
    for i in id_list:
        v1, pt1, ct1, l1 = verdicts[m1]["slice"][0][i]
        t, l, u = pt1 + ct1, l1, (pt1 * p1i + ct1 * p1o) / 1000.0
        if m2 is not None and ((not early) or v1 == 1):
            p2i, p2o = PRICING[m2]
            v2, pt2, ct2, l2 = verdicts[m2]["slice"][run2][i]
            t += pt2 + ct2; l += l2; u += (pt2 * p2i + ct2 * p2o) / 1000.0
        toks.append(t); lats.append(l); usds.append(u)
    return dict(tok=round(float(np.mean(toks))), lat_s=round(float(np.mean(lats)) / 1000.0, 2), usd_1k=round(float(np.mean(usds)), 3))

# Strict CG split
all_ids = [i for i in items if all(i in verdicts[m]["slice"][0] for m in M6)]
rng = np.random.default_rng(42)
cs = sorted(set(items[i]["contract"] for i in all_ids))
rng.shuffle(cs)
cgc = set(cs[:int(0.30 * len(cs))])
cg_cal = [i for i in all_ids if items[i]["contract"] in cgc]
cg_test = [i for i in all_ids if items[i]["contract"] not in cgc]

out = {}

# =========================================================================
# 1. Strict Zero-Overlap D_test^cg Complete Table 3 Metrics
# =========================================================================
print("=== 1. STRICT ZERO-OVERLAP D_test^cg COMPLETE TABLE 3 ===")
all_t = sorted(set(t for r in items.values() for t in r["source_tools"]))
all_v = sorted(set(r["vuln_type"] for r in items.values()))
def feat(id_list, pair=None, early_only=False, include_sloc=True):
    X, y = [], []
    for i in id_list:
        r = items[i]
        row = [r["cc"], r["loc"]] + ([r["slice_loc"]] if include_sloc else []) + [len(r["source_tools"])]
        row += [1 if t in r["source_tools"] else 0 for t in all_t]
        row += [1 if r["vuln_type"] == vt else 0 for vt in all_v]
        if pair:
            v1 = verdicts[pair[0]]["slice"][0][i][0]
            v2 = verdicts[pair[1]]["slice"][0][i][0]
            row += ([v1, v1 * v2] if early_only else [v1, v2, v1 * v2])
        X.append(row); y.append(r["is_true_vuln"])
    return np.array(X, float), np.array(y, int)

Xtr_cg, ytr_cg = feat(cg_cal)
Xte_cg, yte_cg = feat(cg_test)

def fit_eval_sup(name, clf, pair=None, early_only=False, include_sloc=True):
    Xtr, _ = feat(cg_cal, pair, early_only, include_sloc)
    Xte, _ = feat(cg_test, pair, early_only, include_sloc)
    clf.fit(Xtr, ytr_cg)
    ptr = clf.predict_proba(Xtr)[:, 1]
    pte = clf.predict_proba(Xte)[:, 1]
    th = max(np.linspace(0.2, 0.8, 61), key=lambda t: met(ytr_cg, (ptr >= t).astype(int))["F1"])
    pr = (pte >= th).astype(int)
    m = met(yte_cg, pr)
    c = cost_pair(cg_test, pair[0], pair[1], early=early_only) if pair else dict(tok=0, lat_s=0.0, usd_1k=0.0)
    print(f"  {name:34s} | P={m['P']:.4f} R={m['R']:.4f} FPR={m['FPR']:.4f} F1={m['F1']:.4f} F2={m['F2']:.4f} | tok={c['tok']:4d} lat={c['lat_s']:.2f} usd={c['usd_1k']:.3f}")
    return {**m, **c}, pr, pte

t3_cg = {}
t3_cg["Union"] = {**met(yte_cg, np.ones_like(yte_cg)), "tok": 0, "lat_s": 0.0, "usd_1k": 0.0}
print(f"  {'Union':34s} | P={t3_cg['Union']['P']:.4f} R={t3_cg['Union']['R']:.4f} FPR={t3_cg['Union']['FPR']:.4f} F1={t3_cg['Union']['F1']:.4f} F2={t3_cg['Union']['F2']:.4f}")
t3_cg["LR"], _, _ = fit_eval_sup("Logistic Regression", make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)))
t3_cg["RF_pure"], _, _ = fit_eval_sup("RF-200 (w/o slice_loc)", RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42), include_sloc=False)
t3_cg["GBDT"], _, _ = fit_eval_sup("GBDT", HistGradientBoostingClassifier(max_depth=6, random_state=42))
t3_cg["RF"], pr_rf_cg, pte_rf_cg = fit_eval_sup("RF-200 (w/ slice_loc)", RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42))
# Selective
rf_tmp = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42).fit(Xtr_cg, ytr_cg)
th_rf_cg = max(np.linspace(0.2, 0.8, 61), key=lambda t: met(ytr_cg, (rf_tmp.predict_proba(Xtr_cg)[:, 1] >= t).astype(int))["F1"])
routed_cg = [cg_test[k] for k in range(len(cg_test)) if 0.25 <= pte_rf_cg[k] <= 0.75]
pr_sel_cg = np.array([int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1) if 0.25 <= pte_rf_cg[k] <= 0.75 else int(pte_rf_cg[k] >= th_rf_cg) for k, i in enumerate(cg_test)])
m_sel = met(yte_cg, pr_sel_cg)
c_sel_routed = cost_pair(routed_cg, "llama4", "mistral", early=True)
frac_sel = len(routed_cg) / len(cg_test)
c_sel = dict(tok=round(frac_sel * c_sel_routed["tok"]), lat_s=round(frac_sel * c_sel_routed["lat_s"], 2), usd_1k=round(frac_sel * c_sel_routed["usd_1k"], 3))
print(f"  {'Selective RF-Conf -> LLM':34s} | P={m_sel['P']:.4f} R={m_sel['R']:.4f} FPR={m_sel['FPR']:.4f} F1={m_sel['F1']:.4f} F2={m_sel['F2']:.4f} | tok={c_sel['tok']:4d} lat={c_sel['lat_s']:.2f} usd={c_sel['usd_1k']:.3f}")
t3_cg["Selective"] = {**m_sel, **c_sel}
t3_cg["ER_L4M"], _, _ = fit_eval_sup("Early-Reject Hybrid L4+M", RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42), ("llama4", "mistral"), early_only=True)
t3_cg["ER_GLMM"], _, _ = fit_eval_sup("Early-Reject Hybrid GLM+M", RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42), ("glm", "mistral"), early_only=True)
t3_cg["Hyb_L4M"], _, _ = fit_eval_sup("Hybrid L4+M", RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42), ("llama4", "mistral"), early_only=False)
t3_cg["Hyb_GLMM"], _, _ = fit_eval_sup("Hybrid GLM+M", RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42), ("glm", "mistral"), early_only=False)

for m in M6:
    pm = [verdicts[m]["slice"][0][i][0] for i in cg_test]
    mm = met(yte_cg, pm); cc = cost_pair(cg_test, m)
    t3_cg[f"single_{m}"] = {**mm, **cc}
    print(f"  {'Single: '+m:34s} | P={mm['P']:.4f} R={mm['R']:.4f} FPR={mm['FPR']:.4f} F1={mm['F1']:.4f} F2={mm['F2']:.4f} | tok={cc['tok']:4d} lat={cc['lat_s']:.2f} usd={cc['usd_1k']:.3f}")

# Multi-verifier zero-shot on D_test^cg
for tag, pfn, cdict in [
    ("Same-2 Mistral x2", lambda i: int(verdicts["mistral"]["slice"][0][i][0] and verdicts["mistral"]["slice"][1][i][0]), cost_pair(cg_test, "mistral", "mistral", run2=1, early=True)),
    ("Top-3 Majority", lambda i: int((verdicts["mistral"]["slice"][0][i][0] + verdicts["gptoss"]["slice"][0][i][0] + verdicts["qwen"]["slice"][0][i][0]) >= 2), None),
    ("OR GLM|Mistral", lambda i: int(verdicts["glm"]["slice"][0][i][0] or verdicts["mistral"]["slice"][0][i][0]), cost_pair(cg_test, "glm", "mistral", early=False)),
    ("Cross-2 GLM+Mistral", lambda i: int(verdicts["glm"]["slice"][0][i][0] and verdicts["mistral"]["slice"][0][i][0]), cost_pair(cg_test, "glm", "mistral", early=True)),
    ("Cross-2 L4+Mistral", lambda i: int(verdicts["llama4"]["slice"][0][i][0] and verdicts["mistral"]["slice"][0][i][0]), cost_pair(cg_test, "llama4", "mistral", early=True)),
]:
    pm = [pfn(i) for i in cg_test]
    mm = met(yte_cg, pm)
    if cdict is None:
        tok = round(float(np.mean([sum(verdicts[m]["slice"][0][i][1] + verdicts[m]["slice"][0][i][2] for m in ("mistral", "gptoss", "qwen")) for i in cg_test])))
        lat = round(float(np.mean([sum(verdicts[m]["slice"][0][i][3] for m in ("mistral", "gptoss", "qwen")) for i in cg_test])) / 1000.0, 2)
        usd = round(float(np.mean([sum((verdicts[m]["slice"][0][i][1]*PRICING[m][0] + verdicts[m]["slice"][0][i][2]*PRICING[m][1])/1000.0 for m in ("mistral", "gptoss", "qwen")) for i in cg_test])), 3)
        cdict = dict(tok=tok, lat_s=lat, usd_1k=usd)
    t3_cg[tag] = {**mm, **cdict}
    print(f"  {tag:34s} | P={mm['P']:.4f} R={mm['R']:.4f} FPR={mm['FPR']:.4f} F1={mm['F1']:.4f} F2={mm['F2']:.4f} | tok={cdict['tok']:4d} lat={cdict['lat_s']:.2f} usd={cdict['usd_1k']:.3f}")

pa_l4m_cg = {i: int(verdicts["llama4"]["slice"][0][i][0] and verdicts["mistral"]["slice"][0][i][0]) for i in cg_test}
pb_m2_cg  = {i: int(verdicts["mistral"]["slice"][0][i][0] and verdicts["mistral"]["slice"][1][i][0]) for i in cg_test}
out["tost_cg"] = clustered_bs(cg_test, pa_l4m_cg, pb_m2_cg)
print("D_test^cg TOST (L4+M vs M x2):", out["tost_cg"])
out["t3_cg"] = t3_cg

# =========================================================================
# 2. Complete 2x2 Untruncated LOC x CC Quadrant Audit (All 7 Models)
# =========================================================================
print("\n=== 2. COMPLETE 2x2 UNTRUNCATED LOC x CC QUADRANTS (ALL 7 MODELS) ===")
quads = {
    "short_low_cc":  [i for i in cal_ids if items[i]["loc"] <= 165 and items[i]["cc"] <= 32 and items[i].get("full_chars", len(items[i].get("full_code", ""))) <= 20000],
    "long_low_cc":   [i for i in cal_ids if items[i]["loc"] > 165 and items[i]["cc"] <= 32 and items[i].get("full_chars", len(items[i].get("full_code", ""))) <= 20000],
    "short_high_cc": [i for i in cal_ids if items[i]["loc"] <= 165 and items[i]["cc"] > 32 and items[i].get("full_chars", len(items[i].get("full_code", ""))) <= 20000],
    "long_high_cc":  [i for i in cal_ids if items[i]["loc"] > 165 and items[i]["cc"] > 32 and items[i].get("full_chars", len(items[i].get("full_code", ""))) <= 20000],
}
out["quads_7m"] = {}
for qn, qids in quads.items():
    nc = len(set(items[i]["contract"] for i in qids))
    print(f"  [{qn}] n={len(qids)} across {nc} contracts")
    out["quads_7m"][qn] = {"n": len(qids), "contracts": nc, "models": {}}
    for m in M7:
        sub = [i for i in qids if i in verdicts[m]["slice"][0] and i in verdicts[m]["full"][0]]
        bs = clustered_bs(sub, {i: verdicts[m]["slice"][0][i][0] for i in sub}, {i: verdicts[m]["full"][0][i][0] for i in sub})
        out["quads_7m"][qn]["models"][m] = bs
        if qn == "long_low_cc":
            print(f"    {m:8s}: {bs['diff_pp']:+6.2f} pp {bs['ci95']} p={bs['p']:.4f}")

# =========================================================================
# 3. DeepSeek-V3 Cross-Endpoint 6-Category Audit (n=300) WITH RAW TEXT
# =========================================================================
print("\n=== 3. DEEPSEEK-V3 CROSS-ENDPOINT 6-CATEGORY AUDIT (n=300) ===")
ds_dir_recs = [json.loads(l) for l in open(T2O / "planB_ds_direct_300.jsonl", encoding="utf-8") if l.strip()]
ds_or_recs  = [json.loads(l) for l in open(T2O / "planB_ds_or_slice_300.jsonl", encoding="utf-8") if l.strip()]
dir_sl = {r["id"]: r for r in ds_dir_recs if r["mode"] == "slice_ds_direct_r4"}
dir_fl = {r["id"]: r for r in ds_dir_recs if r["mode"] == "full_ds_direct_r4"}
or_sl  = {r["id"]: r for r in ds_or_recs  if r["mode"] == "slice_ds_or_r4"}
sub300 = sorted(set(dir_sl) & set(dir_fl) & set(or_sl))
print(f"Matched n={len(sub300)} alerts across all 6 categories:")
print("  Raw-text JSON parse breakdown:")
for tag, mp in [("Direct_Slice_Dec30", dir_sl), ("Direct_Full_Dec30", dir_fl), ("OR_Slice_Dec30", or_sl)]:
    pc = Counter(mp[i]["parse_src"] for i in sub300)
    yt = [items[i]["is_true_vuln"] for i in sub300]
    yp = [mp[i]["verdict"] for i in sub300]
    m = met(yt, yp)
    print(f"    {tag:20s}: P={m['P']:.4f} R={m['R']:.4f} FPR={m['FPR']:.4f} F1={m['F1']:.4f} | parse={dict(pc)}")

# Compare against original Dec. 24-25 direct DeepSeek-V3 slice on the exact same n=300!
yt300 = [items[i]["is_true_vuln"] for i in sub300]
orig_sl = {i: verdicts["deepseek"]["slice"][0][i][0] for i in sub300}
m_orig = met(yt300, [orig_sl[i] for i in sub300])
print(f"    {'Direct_Slice_Dec24':20s}: P={m_orig['P']:.4f} R={m_orig['R']:.4f} FPR={m_orig['FPR']:.4f} F1={m_orig['F1']:.4f}")
bs_or_vs_dir30 = clustered_bs(sub300, {i: or_sl[i]["verdict"] for i in sub300}, {i: dir_sl[i]["verdict"] for i in sub300})
bs_dir30_vs_24 = clustered_bs(sub300, {i: dir_sl[i]["verdict"] for i in sub300}, orig_sl)
bs_sl_vs_fl30  = clustered_bs(sub300, {i: dir_sl[i]["verdict"] for i in sub300}, {i: dir_fl[i]["verdict"] for i in sub300})
print("  OR_Slice_Dec30 vs Direct_Slice_Dec30:", bs_or_vs_dir30)
print("  Direct_Slice_Dec30 vs Direct_Slice_Dec24:", bs_dir30_vs_24)
print("  Direct_Slice_Dec30 vs Direct_Full_Dec30 :", bs_sl_vs_fl30)
agree_or_dir30 = np.mean([or_sl[i]["verdict"] == dir_sl[i]["verdict"] for i in sub300]) * 100
agree_dir30_24 = np.mean([dir_sl[i]["verdict"] == orig_sl[i] for i in sub300]) * 100
print(f"  Verdict agreement: OR_Dec30 vs Dir_Dec30 = {agree_or_dir30:.1f}% | Dir_Dec30 vs Dir_Dec24 = {agree_dir30_24:.1f}%")

print("  Per-category breakdown on n=300 (Dec24 DirSlice | Dec30 DirFull | Dec30 DirSlice | Dec30 ORSlice):")
percat_ds = {}
for c in all_v:
    cids = [i for i in sub300 if items[i]["vuln_type"] == c]
    ytc = [items[i]["is_true_vuln"] for i in cids]
    m24 = met(ytc, [orig_sl[i] for i in cids])
    m30f = met(ytc, [dir_fl[i]["verdict"] for i in cids])
    m30s = met(ytc, [dir_sl[i]["verdict"] for i in cids])
    mors = met(ytc, [or_sl[i]["verdict"] for i in cids])
    percat_ds[c] = {"n": len(cids), "tp": sum(ytc), "dec24_s": m24, "dec30_f": m30f, "dec30_s": m30s, "or30_s": mors}
    print(f"    {c:20s} (n={len(cids):2d}, TP={sum(ytc):2d}): Dec24S={m24['F1']:.4f}(R={m24['R']:.2f}) | Dec30F={m30f['F1']:.4f}(R={m30f['R']:.2f}) | Dec30S={m30s['F1']:.4f}(R={m30s['R']:.2f}) | OR30S={mors['F1']:.4f}(R={mors['R']:.2f})")
out["ds_endpoint_300"] = {"n": len(sub300), "percat": percat_ds, "bs_or_vs_dir30": bs_or_vs_dir30, "bs_dir30_vs_24": bs_dir30_vs_24, "bs_sl_vs_fl30": bs_sl_vs_fl30, "agree_or_dir30": round(float(agree_or_dir30), 1), "agree_dir30_24": round(float(agree_dir30_24), 1)}

# =========================================================================
# 4. Sliced-Input GPTLens (n=301 DeepSeek-V3 & n=595 Llama-4-Scout)
# =========================================================================
print("\n=== 4. SLICED-INPUT GPTLENS EXACT MATCHED EVALUATION ===")
out["gptlens_sliced"] = {}
for tag, full_fn, sl_fn, model_key in [
    ("DS_301", "baseline_gptlens_test600.jsonl", "planB_gptlens_sliced_ds301.jsonl", "deepseek"),
    ("L4_595", "baseline_gptlens_llama_test600.jsonl", "planB_gptlens_sliced_l4_595.jsonl", "llama4"),
]:
    full_map = {r["id"]: r for r in (json.loads(l) for l in open(RES / full_fn, encoding="utf-8") if l.strip())}
    sl_map   = {r["id"]: r for r in (json.loads(l) for l in open(T2O / sl_fn, encoding="utf-8") if l.strip())}
    sub = sorted(set(full_map) & set(sl_map))
    yt = [items[i]["is_true_vuln"] for i in sub]
    mf = met(yt, [full_map[i]["verdict"] for i in sub])
    ms = met(yt, [sl_map[i]["verdict"] for i in sub])
    m1 = met(yt, [verdicts[model_key]["slice"][0][i][0] for i in sub])
    mc = met(yt, [int(verdicts["llama4"]["slice"][0][i][0] and verdicts["mistral"]["slice"][0][i][0]) for i in sub])
    pin, pout = PRICING[model_key]
    pt_s = [sl_map[i]["total_prompt_tokens"] for i in sub]
    ct_s = [sl_map[i]["total_completion_tokens"] for i in sub]
    lat_s = [sl_map[i]["latency_ms"] for i in sub]
    tok_s = round(float(np.mean([p + c for p, c in zip(pt_s, ct_s)])))
    usd_s = round(float(np.mean([(p * pin + c * pout) / 1000.0 for p, c in zip(pt_s, ct_s)])), 3)
    lat_sec = round(float(np.mean(lat_s)) / 1000.0, 2)
    bs_sl_vs_full = clustered_bs(sub, {i: sl_map[i]["verdict"] for i in sub}, {i: full_map[i]["verdict"] for i in sub})
    bs_c2_vs_sl   = clustered_bs(sub, {i: int(verdicts["llama4"]["slice"][0][i][0] and verdicts["mistral"]["slice"][0][i][0]) for i in sub}, {i: sl_map[i]["verdict"] for i in sub})
    bs_s1_vs_sl   = clustered_bs(sub, {i: verdicts[model_key]["slice"][0][i][0] for i in sub}, {i: sl_map[i]["verdict"] for i in sub})
    print(f"  [{tag}] matched n={len(sub)}:")
    print(f"    Full GPTLens   : P={mf['P']:.4f} R={mf['R']:.4f} FPR={mf['FPR']:.4f} F1={mf['F1']:.4f}")
    print(f"    Sliced GPTLens : P={ms['P']:.4f} R={ms['R']:.4f} FPR={ms['FPR']:.4f} F1={ms['F1']:.4f} | tok={tok_s} lat={lat_sec:.2f}s ${usd_s:.3f}/1k")
    print(f"    Single Slice   : P={m1['P']:.4f} R={m1['R']:.4f} FPR={m1['FPR']:.4f} F1={m1['F1']:.4f}")
    print(f"    Cross-2 Cascade: P={mc['P']:.4f} R={mc['R']:.4f} FPR={mc['FPR']:.4f} F1={mc['F1']:.4f}")
    print(f"    Sliced GPTLens vs Full GPTLens  : {bs_sl_vs_full}")
    print(f"    Cross-2 vs Sliced GPTLens       : {bs_c2_vs_sl}")
    print(f"    Single Slice vs Sliced GPTLens  : {bs_s1_vs_sl}")
    out["gptlens_sliced"][tag] = {
        "n": len(sub), "full": mf, "sliced": {**ms, "tok": tok_s, "lat_s": lat_sec, "usd_1k": usd_s},
        "single": m1, "cross2": mc, "bs_sl_vs_full": bs_sl_vs_full, "bs_c2_vs_sl": bs_c2_vs_sl, "bs_s1_vs_sl": bs_s1_vs_sl,
    }

# =========================================================================
# 5. Expanded Live reasoning_tokens Telemetry (n=25 stratified alerts/model)
# =========================================================================
print("\n=== 5. EXPANDED LIVE reasoning_tokens TELEMETRY (n=25/model) ===")
spot_recs = [json.loads(l) for l in open(T2O / "planB_reasoning_spot25.jsonl", encoding="utf-8") if l.strip()]
out["reasoning_spot25"] = {}
for mode in ["spot25_mistral", "spot25_gptoss", "spot25_ds_or"]:
    sub = [r for r in spot_recs if r["mode"] == mode]
    cts = [r["completion_tokens"] for r in sub]
    rts = [int((r.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for r in sub]
    shares = [100.0 * rt / ct if ct > 0 else 0.0 for rt, ct in zip(rts, cts)]
    clens = [len(r.get("raw_content", "")) for r in sub]
    res = {
        "n": len(sub),
        "mean_ct": round(float(np.mean(cts)), 1),
        "mean_rt": round(float(np.mean(rts)), 1),
        "median_rt": round(float(np.median(rts)), 1),
        "mean_share_pct": round(float(np.mean(shares)), 1),
        "median_share_pct": round(float(np.median(shares)), 1),
        "iqr_share_pct": [round(float(np.percentile(shares, 25)), 1), round(float(np.percentile(shares, 75)), 1)],
        "mean_visible_chars": round(float(np.mean(clens)), 1),
    }
    out["reasoning_spot25"][mode] = res
    print(f"  {mode:16s} (n={res['n']}): mean_CT={res['mean_ct']}, mean_RT={res['mean_rt']}, share={res['mean_share_pct']:.1f}% (median {res['median_share_pct']:.1f}%, IQR {res['iqr_share_pct']}), visible_chars={res['mean_visible_chars']}")

(WORK / "planB_complete_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nSaved -> planB_complete_audit.json")
