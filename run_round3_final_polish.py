#!/usr/bin/env python3
"""
Round-3 Final Polish Diagnostics:
  1. Class-stratified contract-clustered Liang-Zeger regressions on D_cal:
     - ALL (N=12,901): Delta Acc
     - Y=1 true positives: Delta TPR
     - Y=0 false positives: Delta TNR
  2. Exact 6-class Macro-F1 on strict D_test^cg + verification of Mistral x2
     0.6968 coincidence + diagnosis of RF-200 denial_service collapse.
"""

import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

MVP = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
RES = MVP / "results" / "six_models"

items = {r["id"]: r for r in (json.loads(l) for l in open(MVP / "data" / "slices_full.jsonl", encoding="utf-8") if l.strip())}
cal_ids = [i for i, r in items.items() if r["split"] == "cal"]

MODELS = {
    "deepseek": "verdicts_deepseek_full.jsonl", "qwen": "verdicts_qwen_full.jsonl",
    "glm": "verdicts_glm_flash_full.jsonl", "llama4": "verdicts_llama_full.jsonl",
    "mistral": "verdicts_mistral_full.jsonl", "gptoss": "verdicts_gpt_full.jsonl",
    "llama3b": "verdicts_llama3b_full.jsonl",
}
verdicts = {}
for m, fn in MODELS.items():
    verdicts[m] = defaultdict(lambda: defaultdict(dict))
    for l in open(RES / fn, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            v = 1 if r.get("verdict") in (1, True, "1", "true", "True") else 0
            verdicts[m][r["mode"]][int(r["run_id"])][r["id"]] = v

rows = []
for m in ["deepseek", "gptoss", "qwen", "glm", "mistral", "llama4", "llama3b"]:
    for i in cal_ids:
        if i in verdicts[m]["full"][0] and i in verdicts[m]["slice"][0]:
            r = items[i]
            y = r["is_true_vuln"]
            vf, vs = verdicts[m]["full"][0][i], verdicts[m]["slice"][0][i]
            rows.append({
                "model": m, "contract": r["contract"], "y": y,
                "gain": int(vs == y) - int(vf == y),
                "log_cc": math.log1p(r["cc"]), "log_loc": math.log1p(r["loc"]),
                "is_trunc": int(len(r["full_code"]) > 20000),
            })
df_all = pd.DataFrame(rows)
df_all["c_log_cc"] = df_all["log_cc"] - df_all["log_cc"].mean()
df_all["c_log_loc"] = df_all["log_loc"] - df_all["log_loc"].mean()

def fit_cl(df, pred_cols):
    dummies = pd.get_dummies(df["model"], dtype=float)
    eff = dummies.drop(columns=["llama3b"]).sub(dummies["llama3b"], axis=0)
    X_df = pd.concat([pd.Series(1.0, index=df.index, name="const"), df[pred_cols], eff], axis=1)
    X, yv = X_df.values, df["gain"].values
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    resid = yv - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    clusters = df.groupby("contract").indices
    G, N, K = len(clusters), X.shape[0], X.shape[1]
    for idx in clusters.values():
        u = X[idx].T @ resid[idx]
        meat += np.outer(u, u)
    V = (G / (G - 1)) * ((N - 1) / (N - K)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.diag(V))
    out = {}
    for nm, b, s in zip(X_df.columns, beta, se):
        if nm in ("const", *pred_cols):
            z = b / s
            p = math.erfc(abs(z) / math.sqrt(2))
            out[nm] = {"beta": round(float(b), 4), "se": round(float(s), 4), "z": round(float(z), 2), "p": float(f"{p:.4g}")}
    return G, N, out

out = {"class_stratified_reg": {}}
for tag, sub in [
    ("ALL_Delta_Acc", df_all),
    ("Y1_Delta_TPR", df_all[df_all["y"] == 1].copy()),
    ("Y0_Delta_TNR", df_all[df_all["y"] == 0].copy()),
]:
    print(f"\n=== {tag} ===")
    out["class_stratified_reg"][tag] = {}
    for mn, cols in [
        ("M1_cc", ["c_log_cc", "is_trunc"]),
        ("M2_loc", ["c_log_loc", "is_trunc"]),
        ("M3_joint", ["c_log_cc", "c_log_loc", "is_trunc"]),
    ]:
        G, N, res = fit_cl(sub, cols)
        out["class_stratified_reg"][tag][mn] = {"N": N, "G": G, **res}
        print(f"  {mn:8s} (N={N:5d}, G={G:4d}): {res}")

# Macro-F1 & Mistral x2 0.6968 verification
r2 = json.loads((WORK / "round2_precision_audit.json").read_text(encoding="utf-8"))
pc = r2["per_category_cg"]
print("\n=== Exact 6-Class Macro-F1 on Strict D_test^cg ===")
macro = {}
for m in ["Mistralx2", "L4+Mistral", "RF_only", "Selective", "Hybrid_L4M", "Hybrid_GLM_M"]:
    vals = [pc[c][m]["F1"] for c in pc]
    mf = round(float(np.mean(vals)), 4)
    macro[m] = mf
    print(f"  {m:14s}: Macro-F1 = {mf:.4f} | cats = {[round(v, 4) for v in vals]}")
out["macro_f1_cg"] = macro

ar = pc["arithmetic"]["Mistralx2"]
tm = pc["time_manipulation"]["Mistralx2"]
print(f"\nMistralx2 arithmetic exact F1        = {2*ar['tp']/(2*ar['tp']+ar['fp']+ar['fn']):.6f} (TP={ar['tp']}, FP={ar['fp']}, FN={ar['fn']})")
print(f"Mistralx2 time_manipulation exact F1 = {2*tm['tp']/(2*tm['tp']+tm['fp']+tm['fn']):.6f} (TP={tm['tp']}, FP={tm['fp']}, FN={tm['fn']})")

# Diagnose RF-200 denial_service collapse on D_test^cg
M6 = ["deepseek", "qwen", "glm", "llama4", "mistral", "gptoss"]
all_ids = [i for i in items if all(i in verdicts[m]["slice"][0] for m in M6)]
rng = np.random.default_rng(42)
cs = sorted(set(items[i]["contract"] for i in all_ids))
rng.shuffle(cs)
cgc = set(cs[:int(0.30 * len(cs))])
cg_cal = [i for i in all_ids if items[i]["contract"] in cgc]
cg_test = [i for i in all_ids if items[i]["contract"] not in cgc]
dos_cal = [items[i] for i in cg_cal if items[i]["vuln_type"] == "denial_service"]
dos_test = [items[i] for i in cg_test if items[i]["vuln_type"] == "denial_service"]
print("\n=== denial_service D_cal^cg vs D_test^cg RF-200 Collapse Diagnostic ===")
dos_diag = {}
for tag, lst in [("D_cal_cg", dos_cal), ("D_test_cg", dos_test)]:
    tp_n = sum(x["is_true_vuln"] for x in lst)
    pi = 100 * tp_n / len(lst)
    sl_tp = float(np.median([x["slice_loc"] for x in lst if x["is_true_vuln"] == 1]))
    sl_fp = float(np.median([x["slice_loc"] for x in lst if x["is_true_vuln"] == 0]))
    cc_tp = float(np.median([x["cc"] for x in lst if x["is_true_vuln"] == 1]))
    cc_fp = float(np.median([x["cc"] for x in lst if x["is_true_vuln"] == 0]))
    dos_diag[tag] = {"n": len(lst), "tp": tp_n, "pi_pct": round(pi, 2), "med_sloc_tp": sl_tp, "med_sloc_fp": sl_fp, "med_cc_tp": cc_tp, "med_cc_fp": cc_fp}
    print(f"  {tag:9s}: n={len(lst):3d}, TP={tp_n:2d} (pi={pi:5.2f}%) | med slice_loc TP={sl_tp:.1f} vs FP={sl_fp:.1f} | med CC TP={cc_tp:.1f} vs FP={cc_fp:.1f}")
out["denial_service_diag"] = dos_diag

(WORK / "round3_final_polish.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\nSaved -> round3_final_polish.json")
