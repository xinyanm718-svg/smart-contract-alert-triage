import os
import re
import json
import random
import logging
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from slither import Slither

logging.getLogger("CryticCompile").setLevel(logging.ERROR)

BASE_DIR = Path(__file__).resolve().parent.parent
SALZANO_DIR = BASE_DIR / "external" / "salzano"
SOLC_BINS = BASE_DIR / "solc_bins"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CATEGORIES = [
    "reentrancy",
    "unchecked_low_calls",
    "arithmetic",
    "time_manipulation",
    "access_control",
    "denial_service",
]
TOOLS_UNION = ["slither", "conkas", "smartcheck"]


def parse_findings(text: str):
    if not isinstance(text, str) or text.strip().lower() in ("no", "nan", ""):
        return []
    items = []
    for part in text.split(";"):
        part = part.strip()
        if ":" not in part:
            continue
        loc_str, vtype = part.split(":", 1)
        loc_str = loc_str.strip()
        vtype = vtype.strip().lower()
        if loc_str.lower() == "none" or not vtype:
            continue
        m = re.match(r"^(\d+)(?:\s*-\s*(\d+))?$", loc_str)
        if not m:
            continue
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else start
        items.append((start, end, vtype))
    return list(dict.fromkeys(items))


def match_ground_truth(start: int, end: int, vtype: str, gt_items):
    for g_start, g_end, g_type in gt_items:
        if g_type == vtype and not (end < g_start or start > g_end):
            return 1
    return 0


def index_sol_files():
    mapping = {}
    for p in (SALZANO_DIR / "contracts").rglob("*.sol"):
        mapping[p.stem] = p
    return mapping


def pick_solc_candidates(sol_code: str):
    m = re.search(r"pragma\s+solidity\s+[^0-9]*(\d+\.\d+)", sol_code)
    if not m:
        return ["0.4.26", "0.5.17"]
    mm = m.group(1)
    if mm == "0.4":
        return ["0.4.26", "0.5.17"]
    if mm == "0.5":
        return ["0.5.17", "0.4.26"]
    if mm in ("0.6", "0.7"):
        return ["0.7.6", "0.5.17"]
    return ["0.8.19", "0.7.6"]


def extract_pragma_line(source_lines) -> str:
    for ln in source_lines[:30]:
        if "pragma solidity" in ln:
            return ln.strip()
    return "// pragma solidity unknown"


def get_source_snippet(source_lines, element) -> str:
    if not element or not getattr(element, "source_mapping", None):
        return ""
    lines = element.source_mapping.lines
    if not lines:
        return ""
    s, e = max(1, min(lines)), min(len(source_lines), max(lines))
    return "\n".join(f"{i}: {source_lines[i-1]}" for i in range(s, e + 1))


def fallback_window_slice(source_lines, start: int, end: int, radius: int = 20) -> str:
    s = max(1, start - radius)
    e = min(len(source_lines), end + radius)
    return "\n".join(f"{i}: {source_lines[i-1]}" for i in range(s, e + 1))


def build_slice_variants(pragma_line, sv_snips, mod_snips, func_snip, callee_snips):
    def assemble(include_pragma=True, include_mod=True, include_callees=True):
        parts = []
        if include_pragma:
            parts.append(pragma_line)
        if sv_snips:
            parts.append("// --- State Variables ---")
            parts.extend(sv_snips)
        if include_mod and mod_snips:
            parts.append("// --- Modifiers ---")
            parts.extend(mod_snips)
        parts.append("// --- Target Function ---")
        parts.append(func_snip)
        if include_callees and callee_snips:
            parts.append("// --- 1-hop Internal Callees ---")
            parts.extend(callee_snips)
        return "\n".join(parts)

    return {
        "slice_code": assemble(True, True, True),
        "slice_no_modifier": assemble(True, False, True),
        "slice_no_callees": assemble(True, True, False),
        "slice_no_pragma": assemble(False, True, True),
    }


def analyze_contract(args):
    sol_path, alerts = args
    logging.getLogger("CryticCompile").setLevel(logging.ERROR)
    code = sol_path.read_text(encoding="utf-8", errors="ignore")
    source_lines = code.splitlines()
    loc = len(source_lines)
    pragma_line = extract_pragma_line(source_lines)

    slither_obj = None
    total_cc = 0
    for ver in pick_solc_candidates(code):
        solc_exe = str(SOLC_BINS / ver / "solc.exe")
        try:
            slither_obj = Slither(str(sol_path), solc=solc_exe)
            for contract in slither_obj.contracts:
                for func in contract.functions_declared:
                    total_cc += sum(1 for n in func.nodes if n.is_conditional()) + 1
            break
        except Exception:
            slither_obj = None

    if slither_obj is None:
        total_cc = len(re.findall(r"\b(if|for|while|require|assert)\b|&&|\|\||\?", code)) + 1

    results = []
    for a in alerts:
        start, end, vtype, is_tp, tools = a["start"], a["end"], a["vuln_type"], a["is_tp"], a["tools"]
        variants = None
        slice_method = "fallback"

        if slither_obj is not None:
            target_func = None
            for contract in slither_obj.contracts:
                for func in contract.functions_declared:
                    if func.source_mapping and func.source_mapping.lines:
                        if any(start <= ln <= end for ln in func.source_mapping.lines):
                            target_func = func
                            break
                if target_func:
                    break

            if target_func is not None:
                state_vars = set(target_func.state_variables_read + target_func.state_variables_written)
                sv_snips = [sn for sv in list(state_vars)[:10] if (sn := get_source_snippet(source_lines, sv))]
                mod_snips = [sn for mod in target_func.modifiers if (sn := get_source_snippet(source_lines, mod))]
                func_snip = get_source_snippet(source_lines, target_func)
                callees = [c for c in target_func.internal_calls if hasattr(c, "source_mapping")]
                callee_snips = [sn for c in callees[:2] if (sn := get_source_snippet(source_lines, c))]

                variants = build_slice_variants(pragma_line, sv_snips, mod_snips, func_snip, callee_snips)
                slice_method = "slither"

        if variants is None:
            fb = fallback_window_slice(source_lines, start, end, radius=20)
            variants = {
                "slice_code": pragma_line + "\n" + fb,
                "slice_no_modifier": pragma_line + "\n" + fb,
                "slice_no_callees": pragma_line + "\n" + fb,
                "slice_no_pragma": fb,
            }
            slice_method = "fallback"

        results.append({
            "contract": sol_path.stem,
            "target_line": f"{start}-{end}" if start != end else str(start),
            "vuln_type": vtype,
            "source_tools": tools,
            "is_true_vuln": is_tp,
            "loc": loc,
            "cc": total_cc,
            "slice_loc": len(variants["slice_code"].splitlines()),
            "slice_method": slice_method,
            "full_code": code,
            **variants,
        })
    return results, (slither_obj is not None)


def main():
    random.seed(42)
    gt_df = pd.read_csv(SALZANO_DIR / "csvs" / "sample_of_interest.csv")
    gt_real = gt_df[gt_df["label"] != "smartbugs_curated"].copy()
    gt_map = {row["contract"]: parse_findings(row["tag"]) for _, row in gt_real.iterrows()}

    vlog = pd.read_csv(SALZANO_DIR / "vulnerabilities_log.csv")
    union_df = vlog[vlog["Tool"].isin(TOOLS_UNION)].copy()
    sol_index = index_sol_files()

    # Aggregate 3-tool union across ALL real-world contracts (dedup per contract+category+label)
    alert_tools = defaultdict(set)
    for _, row in union_df.iterrows():
        cname = str(row["File name"])
        if cname not in gt_map or cname not in sol_index:
            continue
        tool = str(row["Tool"])
        for s, e, vt in parse_findings(row["Mapped_findings"]):
            if vt in TARGET_CATEGORIES:
                alert_tools[(cname, s, e, vt)].add(tool)

    all_alerts = []
    seen_contract_cat_label = set()
    for (cname, s, e, vt), tools in alert_tools.items():
        is_tp = match_ground_truth(s, e, vt, gt_map[cname])
        key = (cname, vt, is_tp)
        if key in seen_contract_cat_label:
            continue
        seen_contract_cat_label.add(key)
        all_alerts.append({
            "contract": cname,
            "start": s,
            "end": e,
            "vuln_type": vt,
            "is_tp": is_tp,
            "tools": sorted(tools),
        })

    by_contract = defaultdict(list)
    for a in all_alerts:
        by_contract[a["contract"]].append(a)

    task_args = [(sol_index[c], al) for c, al in by_contract.items()]
    print(f"FULL SCALE | Unique real contracts to slice: {len(task_args)} | Total dedup alerts: {len(all_alerts)}")

    out_records = []
    slither_ok = 0
    rec_id = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(analyze_contract, a) for a in task_args]
        for idx, fut in enumerate(as_completed(futures), 1):
            recs, ok = fut.result()
            if ok:
                slither_ok += 1
            for r in recs:
                r["id"] = f"full_{rec_id:05d}"
                rec_id += 1
                out_records.append(r)
            if idx % 200 == 0 or idx == len(task_args):
                print(f"[{idx}/{len(task_args)}] processed | slither_ok={slither_ok} | alerts={len(out_records)}", flush=True)

    # Stratified 30% calibration / 70% test split by (vuln_type, is_true_vuln)
    strata = defaultdict(list)
    for idx, r in enumerate(out_records):
        strata[(r["vuln_type"], r["is_true_vuln"])].append(idx)

    cal_indices = set()
    for key, idxs in strata.items():
        random.shuffle(idxs)
        n_cal = max(1, int(round(len(idxs) * 0.30)))
        cal_indices.update(idxs[:n_cal])

    for idx, r in enumerate(out_records):
        r["split"] = "cal" if idx in cal_indices else "test"

    # Fit CC thresholds strictly on calibration split (prevent data leakage)
    cal_ccs = sorted(r["cc"] for r in out_records if r["split"] == "cal")
    cc_median = cal_ccs[len(cal_ccs) // 2]
    cc_q33 = cal_ccs[len(cal_ccs) // 3]
    cc_q66 = cal_ccs[(2 * len(cal_ccs)) // 3]

    for r in out_records:
        r["cc_group"] = "low" if r["cc"] <= cc_median else "high"
        if r["cc"] <= cc_q33:
            r["cc_tier"] = "low"
        elif r["cc"] <= cc_q66:
            r["cc_tier"] = "mid"
        else:
            r["cc_tier"] = "high"

    out_path = DATA_DIR / "slices_full.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta_cols = ["id", "contract", "vuln_type", "is_true_vuln", "split", "loc", "cc", "cc_group", "cc_tier", "slice_loc", "slice_method"]
    df_out = pd.DataFrame([{k: r[k] for k in meta_cols} for r in out_records])
    print("\n================ FULL EXTRACTION SUMMARY ================")
    print(f"Contracts: {len(task_args)} (Slither AST ok: {slither_ok}/{len(task_args)})")
    print(f"Total alerts: {len(df_out)} | TP: {df_out['is_true_vuln'].sum()} | FP: {(df_out['is_true_vuln']==0).sum()}")
    print(f"Split counts: {df_out['split'].value_counts().to_dict()}")
    print(f"Cal-fitted CC thresholds: median={cc_median}, q33={cc_q33}, q66={cc_q66}")
    print(f"Avg Full LOC: {df_out['loc'].mean():.1f} -> Avg Slice LOC: {df_out['slice_loc'].mean():.1f} "
          f"(Reduction: {(1 - df_out['slice_loc'].mean()/df_out['loc'].mean())*100:.1f}%)")
    print(f"Slice method breakdown: {df_out['slice_method'].value_counts().to_dict()}")
    print("Saved to:", out_path)


if __name__ == "__main__":
    main()
