#!/usr/bin/env python3
"""
Exact OOB threshold recomputation using the EXACT split & feature definitions
of run_round2_offline_audit.py (D_cal^cg = 537 contracts / 1,866 alerts,
D_test^cg = 1,256 contracts / 4,276 alerts).
"""
import json, math
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MVP_ROOT = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK_DIR = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
RES_DIR = MVP_ROOT / "results" / "six_models"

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
}
M6 = ["deepseek", "qwen", "glm", "llama4", "mistral", "gptoss"]
PRICING = {"llama4": (0.08, 0.30), "mistral": (0.10, 0.30), "glm": (0.01, 0.01)}

verdicts = {}
for m, fname in MODELS.items():
    verdicts[m] = defaultdict(lambda: defaultdict(dict))
    with open(RES_DIR / fname, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            v = 1 if r.get("verdict") in (1, True, "1", "true", "True") else 0
            pt = int(r.get("prompt_tokens", 0) or 0)
            ct = int(r.get("completion_tokens", 0) or 0)
            lat = float(r.get("latency_ms", 0.0) or 0.0)
            verdicts[m][r["mode"]][int(r["run_id"])][r["id"]] = (v, pt, ct, lat)

all_ids_6 = [i for i in items if all(i in verdicts[m]["slice"][0] for m in M6)]
rng = np.random.default_rng(42)
contracts_sorted = sorted(set(items[i]["contract"] for i in all_ids_6))
rng.shuffle(contracts_sorted)
cg_cal_c = set(contracts_sorted[:int(0.30 * len(contracts_sorted))])
cg_cal = [i for i in all_ids_6 if items[i]["contract"] in cg_cal_c]
cg_test = [i for i in all_ids_6 if items[i]["contract"] not in cg_cal_c]
print(f"EXACT split: cg_cal={len(cg_cal)} ({len(cg_cal_c)} c), cg_test={len(cg_test)} ({len(contracts_sorted)-len(cg_cal_c)} c)")

CATS = ["access_control", "arithmetic", "denial_service", "reentrancy", "time_manipulation", "unchecked_low_calls"]
TOOLS = ["slither", "conkas", "smartcheck"]

def feat(id_list, use_slice_loc=True, llm_mode=None):
    rows = []
    for i in id_list:
        r = items[i]
        ts = set(r.get("source_tools", []))
        f = [r["cc"], r["loc"]]
        if use_slice_loc:
            f.append(r["slice_loc"])
        f.append(len(ts))
        for t in TOOLS:
            f.append(1 if t in ts else 0)
        for c in CATS:
            f.append(1 if r["vuln_type"] == c else 0)
        if llm_mode == "l4m_full":
            v1 = verdicts["llama4"]["slice"][0][i][0]
            v2 = verdicts["mistral"]["slice"][0][i][0]
            f.extend([v1, v2, v1 * v2])
        elif llm_mode == "l4m_er":
            v1 = verdicts["llama4"]["slice"][0][i][0]
            v2 = verdicts["mistral"]["slice"][0][i][0]
            f.extend([v1, v1 * v2])
        elif llm_mode == "glmm_full":
            v1 = verdicts["glm"]["slice"][0][i][0]
            v2 = verdicts["mistral"]["slice"][0][i][0]
            f.extend([v1, v2, v1 * v2])
        elif llm_mode == "glmm_er":
            v1 = verdicts["glm"]["slice"][0][i][0]
            v2 = verdicts["mistral"]["slice"][0][i][0]
            f.extend([v1, v1 * v2])
        rows.append(f)
    return np.asarray(rows, float)

def metrics(yt, yp, w=None):
    yt, yp = np.asarray(yt, int), np.asarray(yp, int)
    if w is None:
        tp = float(np.sum((yt == 1) & (yp == 1)))
        fp = float(np.sum((yt == 0) & (yp == 1)))
        fn = float(np.sum((yt == 1) & (yp == 0)))
        tn = float(np.sum((yt == 0) & (yp == 0)))
    else:
        w = np.asarray(w, float)
        tp = float(np.sum(w[(yt == 1) & (yp == 1)]))
        fp = float(np.sum(w[(yt == 0) & (yp == 1)]))
        fn = float(np.sum(w[(yt == 1) & (yp == 0)]))
        tn = float(np.sum(w[(yt == 0) & (yp == 0)]))
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    f2 = 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(P=round(p,4), R=round(r,4), FPR=round(fpr,4), F1=round(f1,4), F2=round(f2,4))

def best_thr(y, prob):
    bt, bf = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f = metrics(y, (prob >= t).astype(int))["F1"]
        if f > bf:
            bf, bt = f, float(t)
    return round(bt, 2)

configs = [
    ("LR", "lr", True, None),
    ("RF-200 w/o slice_loc", "rf", False, None),
    ("GBDT", "gbdt", True, None),
    ("RF-200 w/ slice_loc", "rf", True, None),
    ("Early-Reject L4+M", "rf", True, "l4m_er"),
    ("Early-Reject GLM+M", "rf", True, "glmm_er"),
    ("Hybrid L4+M", "rf", True, "l4m_full"),
    ("Hybrid GLM+M", "rf", True, "glmm_full"),
]

def run_split(tr_ids, te_ids, label):
    print(f"\n=== {label} ===")
    y_tr = np.array([items[i]["is_true_vuln"] for i in tr_ids])
    y_te = np.array([items[i]["is_true_vuln"] for i in te_ids])
    g_tr = np.array([items[i]["contract"] for i in tr_ids])
    preds = {}
    rf_prob_te, rf_thr = None, None
    for name, kind, usl, lmode in configs:
        X_tr, X_te = feat(tr_ids, usl, lmode), feat(te_ids, usl, lmode)
        if kind == "rf":
            clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=8, random_state=42, oob_score=True, n_jobs=-1)
            clf.fit(X_tr, y_tr)
            p_oof = clf.oob_decision_function_[:, 1]
            p_oof = np.where(np.isnan(p_oof), 0.5, p_oof)
            thr = best_thr(y_tr, p_oof)
            p_te = clf.predict_proba(X_te)[:, 1]
            if name == "RF-200 w/ slice_loc":
                rf_prob_te, rf_thr = p_te, thr
        else:
            gkf = GroupKFold(n_splits=5)
            p_oof = np.zeros(len(y_tr))
            for tr_i, va_i in gkf.split(X_tr, y_tr, g_tr):
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)) if kind == "lr" else HistGradientBoostingClassifier(max_depth=6, random_state=42)
                m.fit(X_tr[tr_i], y_tr[tr_i])
                p_oof[va_i] = m.predict_proba(X_tr[va_i])[:, 1]
            thr = best_thr(y_tr, p_oof)
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)) if kind == "lr" else HistGradientBoostingClassifier(max_depth=6, random_state=42)
            m.fit(X_tr, y_tr)
            p_te = m.predict_proba(X_te)[:, 1]
        yp = (p_te >= thr).astype(int)
        preds[name] = yp
        r = metrics(y_te, yp)
        print(f"  {name:22s} | thr={thr:.2f} | P={r['P']:.4f} R={r['R']:.4f} FPR={r['FPR']:.4f} F1={r['F1']:.4f} F2={r['F2']:.4f}")
    l4m = np.array([verdicts["llama4"]["slice"][0][i][0] * verdicts["mistral"]["slice"][0][i][0] for i in te_ids])
    routed = (rf_prob_te >= 0.25) & (rf_prob_te <= 0.75)
    sel_pred = np.where(routed, l4m, (rf_prob_te >= rf_thr).astype(int))
    preds["Selective"] = sel_pred
    sr = metrics(y_te, sel_pred)
    print(f"  {'Selective [0.25,0.75]':22s} | rf_thr={rf_thr:.2f} routed={routed.mean()*100:.1f}% | P={sr['P']:.4f} R={sr['R']:.4f} FPR={sr['FPR']:.4f} F1={sr['F1']:.4f} F2={sr['F2']:.4f}")
    return preds, y_te

cg_preds, y_cg = run_split(cg_cal, cg_test, "STRICT ZERO-OVERLAP D_test^cg (OOB/GroupCV)")
t1_preds, y_t1 = run_split(cal_ids, test_ids, "TIER-1 D_test (OOB/GroupCV)")

print("\n=== 6-CATEGORY D_test^cg BREAKDOWN (OOB GLOBAL THRESHOLDS) ===")
for name in ["RF-200 w/ slice_loc", "Selective", "Hybrid L4+M", "Hybrid GLM+M"]:
    f1s = {}
    for c in CATS:
        idx = [k for k, i in enumerate(cg_test) if items[i]["vuln_type"] == c]
        f1s[c] = metrics(y_cg[idx], cg_preds[name][idx])["F1"]
    macro = round(float(np.mean(list(f1s.values()))), 4)
    print(f"  {name:20s}: Macro={macro:.4f} | " + " ".join(f"{c[:5]}={f1s[c]:.4f}" for c in CATS))

print("\n=== DETERMINISTIC CASE STUDY 2 DETAILS ===")
for cid in ["full_05112", "full_04478"]:
    r = items[cid]
    print(f"  {cid}: contract={r['contract']} loc={r['loc']} cc={r['cc']} slice_loc={r['slice_loc']} tools={r['source_tools']} target_line={r['target_line']}")
    print(f"    DS full={verdicts['deepseek']['full'][0][cid][0]} slice={verdicts['deepseek']['slice'][0][cid][0]} no_callees={verdicts['deepseek']['slice_no_callees'][0][cid][0]}")
    print(f"    others: " + ", ".join(f"{m}={verdicts[m]['slice'][0][cid][0]}" for m in ["qwen","glm","llama4","mistral","gptoss"]))
