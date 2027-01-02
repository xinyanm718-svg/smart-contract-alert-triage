import os
#!/usr/bin/env python3
"""
Precision Offline Computation for Second-Round EMSE Review Fixes:
  1. Unified contract-clustered bootstrap (B=5,000) for ALL Low-CC rows in Table 1
     (fixing p=0.0001 vs 1/5001 floor & exact Holm-adjusted Low-CC p-values).
  2. Full centered multi-model regression with Liang-Zeger contract-clustered SEs,
     hierarchical Models 1/2/3, and exact VIF multicollinearity diagnostics.
  3. Exact GPTLens subset (n=301, n=595) latency & USD cost for BOTH GPTLens and
     our matched Single-Slice / Cross-2 methods, plus exact D_test^cg latency & USD
     for Selective RF-Conf -> LLM and Early-Reject Hybrid (v1, v1*v2).
  4. True raw-stream importance-reweighted (16,934 alerts) sensitivity estimate.
  5. Full 6-category DASP breakdown on strict D_test^cg + access_control diagnosis.
  6. Hybrid L4+Mistral vs GLM+Mistral D_test^cg diagnostic + Selective routing
     band sensitivity curve ([0.1,0.9], [0.2,0.8], [0.25,0.75], [0.3,0.7], [0.4,0.6]).
  7. Exact analytical base-rate crossover pi* check on D_test & D_test^cg.
"""

import json, math, re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

MVP_ROOT = Path(os.environ.get("SC_MVP_ROOT", str(Path(__file__).resolve().parent)))
WORK_DIR = Path(__file__).resolve().parent
RES_DIR = MVP_ROOT / "results" / "six_models"
SALZANO_DIR = MVP_ROOT / "external" / "salzano"

items = {r["id"]: r for r in (json.loads(l) for l in open(MVP_ROOT / "data" / "slices_full.jsonl", encoding="utf-8") if l.strip())}
cal_ids = [i for i, r in items.items() if r["split"] == "cal"]
test_ids = [i for i, r in items.items() if r["split"] == "test"]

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
PRICING = {
    "deepseek": (0.27, 1.10),
    "qwen": (0.40, 1.20),
    "glm": (0.01, 0.01),
    "llama4": (0.08, 0.30),
    "mistral": (0.10, 0.30),
    "gptoss": (0.05, 0.20),
}

verdicts = {}
model_meta = {}
for m, fname in MODELS.items():
    verdicts[m] = defaultdict(lambda: defaultdict(dict))
    slugs = Counter()
    pts_s, cts_s = [], []
    with open(RES_DIR / fname, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            v = 1 if r.get("verdict") in (1, True, "1", "true", "True") else 0
            pt = int(r.get("prompt_tokens", 0) or 0)
            ct = int(r.get("completion_tokens", 0) or 0)
            lat = float(r.get("latency_ms", 0.0) or 0.0)
            verdicts[m][r["mode"]][int(r["run_id"])][r["id"]] = (v, pt, ct, lat)
            slugs[r.get("model", "")] += 1
            if r["mode"] == "slice" and int(r["run_id"]) == 0:
                pts_s.append(pt); cts_s.append(ct)
    model_meta[m] = {
        "slugs": dict(slugs),
        "total_rows": sum(slugs.values()),
        "slice_mean_pt": round(float(np.mean(pts_s)), 1),
        "slice_mean_ct": round(float(np.mean(cts_s)), 1),
    }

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
    fa0 = 2 * tot[0] / (2 * tot[0] + tot[1] + tot[2]) if (2 * tot[0] + tot[1] + tot[2]) > 0 else 0.0
    fb0 = 2 * tot[3] / (2 * tot[3] + tot[4] + tot[5]) if (2 * tot[3] + tot[4] + tot[5]) > 0 else 0.0
    obs = fa0 - fb0
    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=float)
    for bi in range(B):
        s = stats[rng.integers(0, nc, size=nc)].sum(axis=0)
        fa = 2 * s[0] / (2 * s[0] + s[1] + s[2]) if (2 * s[0] + s[1] + s[2]) > 0 else 0.0
        fb = 2 * s[3] / (2 * s[3] + s[4] + s[5]) if (2 * s[3] + s[4] + s[5]) > 0 else 0.0
        diffs[bi] = fa - fb
    pv = min(1.0, max(float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))), 1.0 / (B + 1)))
    return {"diff_pp": round(obs * 100, 2), "ci_lo": round(float(np.percentile(diffs, 2.5)) * 100, 2),
            "ci_hi": round(float(np.percentile(diffs, 97.5)) * 100, 2), "p": pv}

out = {"model_meta": model_meta}

# =========================================================================
# 1. Table 1 Low-CC Contract-Clustered Bootstrap (B=5,000) + Monotonic Holm
# =========================================================================
print("=== 1. Table 1 Low-CC Contract-Clustered Bootstrap (B=5,000) ===")
low_res = {}
low_ps = []
for m in M7:
    sub = [i for i in cal_ids if items[i]["cc_group"] == "low" and i in verdicts[m]["full"][0] and i in verdicts[m]["slice"][0]]
    pa = {i: verdicts[m]["slice"][0][i][0] for i in sub}
    pb = {i: verdicts[m]["full"][0][i][0] for i in sub}
    bs = clustered_bs(sub, pa, pb, B=5000, seed=42)
    low_res[m] = bs
    low_ps.append((m, bs["p"]))
low_ps.sort(key=lambda x: x[1])
prev = 0.0
low_holm = {}
for idx, (m, pv) in enumerate(low_ps):
    adj = min(1.0, max(prev, pv * (len(low_ps) - idx)))
    low_holm[m] = adj; prev = adj
for m in M7:
    bs = low_res[m]
    bs["holm_p"] = round(low_holm[m], 4)
    bs["p"] = round(bs["p"], 4)
    print(f"  {m:8s}: {bs['diff_pp']:+6.2f} pp [{bs['ci_lo']:+6.2f}, {bs['ci_hi']:+6.2f}] cl_p={bs['p']:.4f} Holm-p={bs['holm_p']:.4f}")
out["low_cc_clustered"] = low_res

# =========================================================================
# 2. Full Centered Multi-Model Regression (Models 1/2/3 + Exact VIF)
# =========================================================================
print("\n=== 2. Full Centered Multi-Model Regression & VIF Diagnostics ===")
rows = []
for m in M7:
    for i in cal_ids:
        if i in verdicts[m]["slice"][0] and i in verdicts[m]["full"][0]:
            y = items[i]["is_true_vuln"]
            rows.append({
                "contract": items[i]["contract"],
                "model": m,
                "gain": int(verdicts[m]["slice"][0][i][0] == y) - int(verdicts[m]["full"][0][i][0] == y),
                "log_cc": math.log1p(items[i]["cc"]),
                "log_loc": math.log1p(items[i]["loc"]),
                "is_trunc": float(items[i].get("full_chars", len(items[i].get("full_code", ""))) > 20000),
            })
df = pd.DataFrame(rows)
df["c_log_cc"] = df["log_cc"] - df["log_cc"].mean()
df["c_log_loc"] = df["log_loc"] - df["log_loc"].mean()

# Compute exact VIF among [c_log_cc, c_log_loc, is_trunc] at alert level
df_u = df.drop_duplicates(subset=["contract", "log_cc", "log_loc", "is_trunc"])
X_vif = df[["c_log_cc", "c_log_loc", "is_trunc"]].values
vifs = {}
for j, col in enumerate(["c_log_cc", "c_log_loc", "is_trunc"]):
    others = np.column_stack([np.ones(len(X_vif)), np.delete(X_vif, j, axis=1)])
    yj = X_vif[:, j]
    bj = np.linalg.lstsq(others, yj, rcond=None)[0]
    ss_res = np.sum((yj - others @ bj) ** 2)
    ss_tot = np.sum((yj - yj.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    vifs[col] = round(float(1.0 / (1.0 - r2)), 2)
print(f"  VIFs: {vifs} | r(log_cc, log_loc) = {df['log_cc'].corr(df['log_loc']):.4f}")

def fit_cl_ols(pred_cols):
    # Effect-coded model FEs so intercept = unweighted 7-model mean gain at average CC/LOC & untruncated!
    dummies = pd.get_dummies(df["model"], dtype=float)
    ref = "llama3b"
    eff = dummies.drop(columns=[ref]).sub(dummies[ref], axis=0)
    X_df = pd.concat([pd.Series(1.0, index=df.index, name="const"), df[pred_cols], eff], axis=1)
    X = X_df.values
    yv = df["gain"].values
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    resid = yv - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    clusters = df.groupby("contract").indices
    G, N, K = len(clusters), X.shape[0], X.shape[1]
    for idx_arr in clusters.values():
        u = X[idx_arr].T @ resid[idx_arr]
        meat += np.outer(u, u)
    V = (G / (G - 1)) * ((N - 1) / (N - K)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.diag(V))
    res = {}
    for nm, b, s in zip(X_df.columns, beta, se):
        if nm in ("const", *pred_cols):
            z = b / s
            p = math.erfc(abs(z) / math.sqrt(2))
            res[nm] = {"beta": round(float(b), 4), "se": round(float(s), 4), "z": round(float(z), 2), "p": float(f"{p:.4g}")}
    return res

reg_models = {
    "vif": vifs,
    "r_logcc_logloc": round(float(df["log_cc"].corr(df["log_loc"])), 4),
    "M1_cc_trunc": fit_cl_ols(["c_log_cc", "is_trunc"]),
    "M2_loc_trunc": fit_cl_ols(["c_log_loc", "is_trunc"]),
    "M3_joint": fit_cl_ols(["c_log_cc", "c_log_loc", "is_trunc"]),
}
for k in ("M1_cc_trunc", "M2_loc_trunc", "M3_joint"):
    print(f"  {k}: {reg_models[k]}")
out["regression"] = reg_models

# =========================================================================
# 3. Exact Table 2 Subset Latency/USD (GPTLens + Matched Subsets + D_test^cg)
# =========================================================================
print("\n=== 3. Exact GPTLens & Subset Latency / USD + D_test^cg Selective & Early-Reject Hybrid ===")
# Build exact D_cal^cg / D_test^cg split
all_ids_6 = [i for i in items if all(i in verdicts[m]["slice"][0] for m in M6)]
rng = np.random.default_rng(42)
contracts_sorted = sorted(set(items[i]["contract"] for i in all_ids_6))
rng.shuffle(contracts_sorted)
cg_cal_c = set(contracts_sorted[:int(0.30 * len(contracts_sorted))])
cg_cal = [i for i in all_ids_6 if items[i]["contract"] in cg_cal_c]
cg_test = [i for i in all_ids_6 if items[i]["contract"] not in cg_cal_c]

def eval_lat_usd(id_list, m1, m2=None, r1=0, r2=0, unconditional=False):
    pt1 = np.array([verdicts[m1]["slice"][r1][i][1] for i in id_list])
    ct1 = np.array([verdicts[m1]["slice"][r1][i][2] for i in id_list])
    la1 = np.array([verdicts[m1]["slice"][r1][i][3] for i in id_list])
    p1i, p1o = PRICING[m1]
    if m2 is None:
        return {
            "tok": round(float(np.mean(pt1 + ct1)), 1),
            "lat_s": round(float(np.mean(la1)) / 1000.0, 2),
            "usd_1k": round(float(np.mean(pt1 * p1i + ct1 * p1o) / 1000.0), 3),
        }
    g1 = np.ones(len(id_list)) if unconditional else np.array([verdicts[m1]["slice"][r1][i][0] for i in id_list])
    pt2 = np.array([verdicts[m2]["slice"][r2][i][1] for i in id_list])
    ct2 = np.array([verdicts[m2]["slice"][r2][i][2] for i in id_list])
    la2 = np.array([verdicts[m2]["slice"][r2][i][3] for i in id_list])
    p2i, p2o = PRICING[m2]
    return {
        "tok": round(float(np.mean(pt1 + ct1 + g1 * (pt2 + ct2))), 1),
        "lat_s": round(float(np.mean(la1 + g1 * la2)) / 1000.0, 2),
        "usd_1k": round(float(np.mean(pt1 * p1i + ct1 * p1o + g1 * (pt2 * p2i + ct2 * p2o)) / 1000.0), 3),
    }

gptlens_cost = {}
for tag, fname, base_m in [
    ("deepseek_301", "baseline_gptlens_test600.jsonl", "deepseek"),
    ("llama4_595", "baseline_gptlens_llama_test600.jsonl", "llama4"),
]:
    recs_g = [json.loads(l) for l in open(RES_DIR / fname, encoding="utf-8") if l.strip()]
    recs_g = [r for r in recs_g if r["id"] in items]
    sub = sorted(r["id"] for r in recs_g)
    # Inspect fields of GPTLens log!
    sample_keys = list(recs_g[0].keys())
    pin, pout = PRICING[base_m]
    pts_g = [int(r.get("prompt_tokens", 0) or 0) for r in recs_g]
    cts_g = [int(r.get("completion_tokens", 0) or 0) for r in recs_g]
    tots_g = [int(r.get("total_tokens", 0) or (pt + ct)) for r, pt, ct in zip(recs_g, pts_g, cts_g)]
    lats_g = [float(r.get("latency_ms", 0) or 0) for r in recs_g]
    has_split = sum(pts_g) > 0
    if has_split:
        usd_g = round(float(np.mean([pt * pin + ct * pout for pt, ct in zip(pts_g, cts_g)]) / 1000.0), 3)
    else:
        # If only total_tokens logged, inspect ratio or use blended/input lower bound
        usd_g = round(float(np.mean(tots_g) * pin / 1000.0), 3)
    lat_g = round(float(np.mean(lats_g)) / 1000.0, 2) if sum(lats_g) > 0 else None
    s_info = eval_lat_usd(sub, base_m)
    c_info = eval_lat_usd(sub, "llama4", "mistral")
    gptlens_cost[tag] = {
        "n": len(sub), "keys": sample_keys, "has_pt_ct_split": has_split,
        "gptlens_mean_pt": round(float(np.mean(pts_g)), 1),
        "gptlens_mean_ct": round(float(np.mean(cts_g)), 1),
        "gptlens_mean_tot": round(float(np.mean(tots_g)), 1),
        "gptlens_lat_s": lat_g, "gptlens_usd_1k": usd_g,
        "same_backbone_slice": s_info, "cross2_slice": c_info,
    }
    print(f"  [{tag}] keys={sample_keys}")
    print(f"    GPTLens: tok={np.mean(tots_g):.0f} (pt={np.mean(pts_g):.0f}, ct={np.mean(cts_g):.0f}), lat={lat_g}s, ${usd_g:.3f}/1k")
    print(f"    Single : {s_info}")
    print(f"    Cross2 : {c_info}")

# Exact D_test^cg Selective RF-Conf -> LLM latency & USD
all_t = sorted(set(t for r in items.values() for t in r["source_tools"]))
all_v = sorted(set(r["vuln_type"] for r in items.values()))
def feat(id_list, llm_pair=None, early_only=False):
    X, y = [], []
    for i in id_list:
        r = items[i]
        row = [r["cc"], r["loc"], r["slice_loc"], len(r["source_tools"])]
        row += [1 if t in r["source_tools"] else 0 for t in all_t]
        row += [1 if r["vuln_type"] == vt else 0 for vt in all_v]
        if llm_pair:
            v1 = verdicts[llm_pair[0]]["slice"][0][i][0]
            v2 = verdicts[llm_pair[1]]["slice"][0][i][0]
            row += ([v1, v1 * v2] if early_only else [v1, v2, v1 * v2])
        X.append(row); y.append(r["is_true_vuln"])
    return np.array(X, float), np.array(y, int)

sel_band_curve = {}
for sname, tr, te in [("D_test", cal_ids, test_ids), ("D_test_cg", cg_cal, cg_test)]:
    Xtr, ytr = feat(tr)
    Xte, yte = feat(te)
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42).fit(Xtr, ytr)
    th_rf = max(np.linspace(0.2, 0.8, 61), key=lambda th: calc_metrics(ytr, (rf.predict_proba(Xtr)[:, 1] >= th).astype(int))["F1"])
    probs = rf.predict_proba(Xte)[:, 1]
    band_rows = []
    for lo, hi in [(0.10, 0.90), (0.20, 0.80), (0.25, 0.75), (0.30, 0.70), (0.40, 0.60)]:
        preds = []
        called_ids = []
        for idx_e, i in enumerate(te):
            if lo <= probs[idx_e] <= hi:
                called_ids.append(i)
                preds.append(int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1))
            else:
                preds.append(int(probs[idx_e] >= th_rf))
        mc = calc_metrics(yte, preds)
        frac = len(called_ids) / len(te)
        c_called = eval_lat_usd(called_ids, "llama4", "mistral") if called_ids else {"tok": 0, "lat_s": 0, "usd_1k": 0}
        band_rows.append({
            "band": f"[{lo:.2f}, {hi:.2f}]",
            "llm_pct": round(100 * frac, 1),
            "F1": mc["F1"], "FPR": mc["FPR"],
            "eff_tok": round(frac * c_called["tok"], 1),
            "eff_lat_s": round(frac * c_called["lat_s"], 2),
            "usd_1k": round(frac * c_called["usd_1k"], 3),
        })
    sel_band_curve[sname] = band_rows
    print(f"\n  [Selective Band Sensitivity on {sname}]")
    for br in band_rows:
        print(f"    {br['band']}: LLM={br['llm_pct']:4.1f}% | F1={br['F1']:.4f} | FPR={br['FPR']:.4f} | tok={br['eff_tok']:5.1f} | lat={br['eff_lat_s']:.2f}s | ${br['usd_1k']:.3f}/1k")

out["gptlens_exact_cost"] = gptlens_cost
out["selective_band_curve"] = sel_band_curve

# =========================================================================
# 4. True Raw-Stream Multiplicity-Reweighted Estimate (16,934 raw alerts)
# =========================================================================
print("\n=== 4. True Raw-Stream (16,934 Alerts) Multiplicity-Reweighted Evaluation ===")
TARGET_CATEGORIES = ["reentrancy", "unchecked_low_calls", "arithmetic", "time_manipulation", "access_control", "denial_service"]
def parse_findings(text):
    if not isinstance(text, str) or text.strip().lower() in ("no", "nan", ""): return []
    out_l = []
    for part in text.split(";"):
        part = part.strip()
        if ":" not in part: continue
        loc_str, vtype = part.split(":", 1)
        loc_str, vtype = loc_str.strip(), vtype.strip().lower()
        if loc_str.lower() == "none" or not vtype: continue
        m = re.match(r"^(\d+)(?:\s*-\s*(\d+))?$", loc_str)
        if not m: continue
        s = int(m.group(1)); e = int(m.group(2)) if m.group(2) else s
        out_l.append((s, e, vtype))
    return list(dict.fromkeys(out_l))

def match_gt(s, e, vt, gt_items):
    return 1 if any(gv == vt and not (e < gs or s > ge) for gs, ge, gv in gt_items) else 0

gt_df = pd.read_csv(SALZANO_DIR / "csvs" / "sample_of_interest.csv")
gt_real = gt_df[gt_df["label"] != "smartbugs_curated"]
gt_map = {row["contract"]: parse_findings(row["tag"]) for _, row in gt_real.iterrows()}
sol_stems = {p.stem for p in (SALZANO_DIR / "contracts").rglob("*.sol")}
vlog = pd.read_csv(SALZANO_DIR / "vulnerabilities_log.csv")
union_df = vlog[vlog["Tool"].isin(["slither", "conkas", "smartcheck"])]

raw_merged = set()
for _, row in union_df.iterrows():
    c = str(row["File name"])
    if c not in gt_map or c not in sol_stems: continue
    for s, e, vt in parse_findings(row["Mapped_findings"]):
        if vt in TARGET_CATEGORIES:
            raw_merged.add((c, s, e, vt))

bucket_mult = Counter()
for (c, s, e, vt) in raw_merged:
    lbl = match_gt(s, e, vt, gt_map[c])
    bucket_mult[(c, vt, lbl)] += 1

# Reweight strict D_test^cg by exact raw-stream multiplicity (100% unseen contracts!)
weights_cg = np.array([bucket_mult[(items[i]["contract"], items[i]["vuln_type"], items[i]["is_true_vuln"])] for i in cg_test], float)
yt_cg = np.array([items[i]["is_true_vuln"] for i in cg_test], int)

def w_metrics(yt, yp, w):
    yp = np.asarray(yp, int)
    tp = float(np.sum(w[(yt == 1) & (yp == 1)]))
    fp = float(np.sum(w[(yt == 0) & (yp == 1)]))
    fn = float(np.sum(w[(yt == 1) & (yp == 0)]))
    tn = float(np.sum(w[(yt == 0) & (yp == 0)]))
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {"w_n": int(np.sum(w)), "pi_pct": round(100 * float(np.sum(w[yt == 1]) / np.sum(w)), 2),
            "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "FPR": round(fpr, 4)}

# Fit RF & Hybrid on cg_cal
Xtr_cg, ytr_cg = feat(cg_cal)
Xte_cg, _ = feat(cg_test)
rf_cg = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42).fit(Xtr_cg, ytr_cg)
th_rf_cg = max(np.linspace(0.2, 0.8, 61), key=lambda th: calc_metrics(ytr_cg, (rf_cg.predict_proba(Xtr_cg)[:, 1] >= th).astype(int))["F1"])
pred_rf_cg = (rf_cg.predict_proba(Xte_cg)[:, 1] >= th_rf_cg).astype(int)

Xtr_h, _ = feat(cg_cal, ("llama4", "mistral"))
Xte_h, _ = feat(cg_test, ("llama4", "mistral"))
rf_h_cg = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42).fit(Xtr_h, ytr_cg)
th_h_cg = max(np.linspace(0.2, 0.8, 61), key=lambda th: calc_metrics(ytr_cg, (rf_h_cg.predict_proba(Xtr_h)[:, 1] >= th).astype(int))["F1"])
pred_hlm_cg = (rf_h_cg.predict_proba(Xte_h)[:, 1] >= th_h_cg).astype(int)

Xtr_gm, _ = feat(cg_cal, ("glm", "mistral"))
Xte_gm, _ = feat(cg_test, ("glm", "mistral"))
rf_gm_cg = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42).fit(Xtr_gm, ytr_cg)
th_gm_cg = max(np.linspace(0.2, 0.8, 61), key=lambda th: calc_metrics(ytr_cg, (rf_gm_cg.predict_proba(Xtr_gm)[:, 1] >= th).astype(int))["F1"])
pred_hgm_cg = (rf_gm_cg.predict_proba(Xte_gm)[:, 1] >= th_gm_cg).astype(int)

pred_m2_cg = np.array([int(verdicts["mistral"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][1][i][0] == 1) for i in cg_test])
pred_lm_cg = np.array([int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1) for i in cg_test])

rw = {
    "Union": w_metrics(yt_cg, np.ones_like(yt_cg), weights_cg),
    "Mistralx2": w_metrics(yt_cg, pred_m2_cg, weights_cg),
    "L4+Mistral": w_metrics(yt_cg, pred_lm_cg, weights_cg),
    "RF_only": w_metrics(yt_cg, pred_rf_cg, weights_cg),
    "Hybrid_L4M": w_metrics(yt_cg, pred_hlm_cg, weights_cg),
    "Hybrid_GLM_M": w_metrics(yt_cg, pred_hgm_cg, weights_cg),
}
for k, v in rw.items():
    print(f"  Raw-Reweighted D_test^cg {k:14s}: w_n={v['w_n']}, pi={v['pi_pct']:.2f}% | P={v['P']:.4f}, R={v['R']:.4f}, F1={v['F1']:.4f}, FPR={v['FPR']:.4f}")
out["raw_stream_reweighted_cg"] = rw

# =========================================================================
# 5. Full 6-Category Held-Out Breakdown on Strict D_test^cg + access_control Diagnosis
# =========================================================================
print("\n=== 5. Full 6-Category DASP Breakdown on Strict D_test^cg ===")
probs_rf_cg = rf_cg.predict_proba(Xte_cg)[:, 1]
pred_sel_cg = np.array([
    int(verdicts["llama4"]["slice"][0][i][0] == 1 and verdicts["mistral"]["slice"][0][i][0] == 1)
    if 0.25 <= probs_rf_cg[k] <= 0.75 else int(probs_rf_cg[k] >= th_rf_cg)
    for k, i in enumerate(cg_test)
])

cat_cg = {}
for vt in sorted(all_v):
    mask = np.array([items[i]["vuln_type"] == vt for i in cg_test])
    ys = yt_cg[mask]
    cat_cg[vt] = {
        "n": int(mask.sum()), "tp": int(ys.sum()), "pi_pct": round(100 * float(ys.mean()), 2),
        "Mistralx2": calc_metrics(ys, pred_m2_cg[mask]),
        "L4+Mistral": calc_metrics(ys, pred_lm_cg[mask]),
        "RF_only": calc_metrics(ys, pred_rf_cg[mask]),
        "Selective": calc_metrics(ys, pred_sel_cg[mask]),
        "Hybrid_L4M": calc_metrics(ys, pred_hlm_cg[mask]),
        "Hybrid_GLM_M": calc_metrics(ys, pred_hgm_cg[mask]),
    }
    c = cat_cg[vt]
    print(f"  {vt:20s} (n={c['n']:4d}, TP={c['tp']:3d}, pi={c['pi_pct']:5.2f}%): "
          f"M2={c['Mistralx2']['F1']:.4f} | L4+M={c['L4+Mistral']['F1']:.4f} (R={c['L4+Mistral']['R']:.3f}, FPR={c['L4+Mistral']['FPR']:.3f}) | "
          f"RF={c['RF_only']['F1']:.4f} | Sel={c['Selective']['F1']:.4f} | HybL4={c['Hybrid_L4M']['F1']:.4f} | HybGLM={c['Hybrid_GLM_M']['F1']:.4f}")
out["per_category_cg"] = cat_cg

# =========================================================================
# 6. Hybrid L4+Mistral vs GLM+Mistral Feature Importance & Overfitting Diagnostic
# =========================================================================
print("\n=== 6. Hybrid L4+Mistral vs GLM+Mistral D_test^cg Diagnostic ===")
fnames_h = ["cc", "loc", "slice_loc", "n_tools"] + all_t + all_v + ["v1", "v2", "v1*v2"]
imp_l4 = dict(zip(fnames_h, [round(float(x), 4) for x in rf_h_cg.feature_importances_]))
imp_gm = dict(zip(fnames_h, [round(float(x), 4) for x in rf_gm_cg.feature_importances_]))
print(f"  Hybrid L4+M LLM-feat sum importance: {imp_l4['v1']+imp_l4['v2']+imp_l4['v1*v2']:.4f} (v1={imp_l4['v1']}, v2={imp_l4['v2']}, v1*v2={imp_l4['v1*v2']})")
print(f"  Hybrid GLM+M LLM-feat sum importance: {imp_gm['v1']+imp_gm['v2']+imp_gm['v1*v2']:.4f} (v1={imp_gm['v1']}, v2={imp_gm['v2']}, v1*v2={imp_gm['v1*v2']})")
# Check correlation between RF predictions and Llama-4 vs GLM-4 on cg_test FPs
fp_mask = (yt_cg == 0)
rf_p_fp = pred_rf_cg[fp_mask]
l4_fp = np.array([verdicts["llama4"]["slice"][0][i][0] for i in cg_test])[fp_mask]
gl_fp = np.array([verdicts["glm"]["slice"][0][i][0] for i in cg_test])[fp_mask]
mi_fp = np.array([verdicts["mistral"]["slice"][0][i][0] for i in cg_test])[fp_mask]
print(f"  FP correlation with RF-only: corr(RF, Llama4)={np.corrcoef(rf_p_fp, l4_fp)[0,1]:.4f}, corr(RF, GLM4)={np.corrcoef(rf_p_fp, gl_fp)[0,1]:.4f}, corr(RF, Mistral)={np.corrcoef(rf_p_fp, mi_fp)[0,1]:.4f}")

# =========================================================================
# 7. Analytical Base-Rate Crossover pi* (Proposition 1)
# =========================================================================
def pi_star(tpr_c, fpr_c, tpr_s, fpr_s):
    dc = tpr_c * fpr_s - tpr_s * fpr_c
    return dc / ((tpr_s - tpr_c) + dc)

ps_dtest = pi_star(0.8013, 0.2155, 0.9406, 0.2974)
m_lm_cg = calc_metrics(yt_cg, pred_lm_cg)
m_m2_cg = calc_metrics(yt_cg, pred_m2_cg)
ps_cg = pi_star(m_lm_cg["R"], m_lm_cg["FPR"], m_m2_cg["R"], m_m2_cg["FPR"])
print(f"\n=== 7. Analytical Crossover pi* ===")
print(f"  D_test   : TPR_c=0.8013, FPR_c=0.2155 vs TPR_s=0.9406, FPR_s=0.2974 -> pi* = {ps_dtest*100:.2f}% (actual pi = 21.54%)")
print(f"  D_test^cg: TPR_c={m_lm_cg['R']:.4f}, FPR_c={m_lm_cg['FPR']:.4f} vs TPR_s={m_m2_cg['R']:.4f}, FPR_s={m_m2_cg['FPR']:.4f} -> pi* = {ps_cg*100:.2f}% (actual pi = 21.87%)")
out["pi_star"] = {"D_test_pct": round(ps_dtest * 100, 2), "D_test_cg_pct": round(ps_cg * 100, 2)}

with open(WORK_DIR / "round2_precision_audit.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("\nSaved -> round2_precision_audit.json")
