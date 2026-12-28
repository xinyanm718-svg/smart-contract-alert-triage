#!/usr/bin/env python3
"""
Offline preparation for Tier 2 experiments (100% local, zero API calls):
  - Tier 2A: Build cross-function state-mutator + fixed 1-hop callee slices
             for all 308 time_manipulation alerts in D_cal.
  - Tier 2B: Extract & Slither-AST-slice modern Solidity (>=0.6.x, incl. 0.8.x)
             contracts from Salzano's further_validation.zip (non_real_world_contracts).
  - Tier 2C: Build stratified n=300 D_test subset and check existing run_ids
             for Llama-4-Scout & Mistral-5-Nano.
"""

import io
import os
import re
import json
import zipfile
import logging
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from slither import Slither
from slither.core.declarations import Function

logging.getLogger("CryticCompile").setLevel(logging.ERROR)

ROOT = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
OUT_DIR = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage\tier2_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SOLC_BINS = ROOT / "solc_bins"
SALZANO_DIR = ROOT / "external" / "salzano"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def pick_solc_candidates(sol_code: str):
    m = re.search(r"pragma\s+solidity\s+[^0-9;]*(\d+\.\d+)", sol_code)
    if not m:
        return ["0.8.19", "0.7.6", "0.5.17", "0.4.26"]
    mm = m.group(1)
    if mm == "0.4":
        return ["0.4.26", "0.5.17"]
    if mm == "0.5":
        return ["0.5.17", "0.4.26"]
    if mm in ("0.6", "0.7"):
        return ["0.7.6", "0.8.19", "0.5.17"]
    return ["0.8.19", "0.7.6"]


def extract_pragma_line(source_lines) -> str:
    for ln in source_lines[:35]:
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


# ---------------------------------------------------------------------------
# TIER 2A: Cross-Function State-Mutator + 1-hop Callee Slicing on D_cal time_manipulation (n=308)
# ---------------------------------------------------------------------------
print("=== Preparing Tier 2A: Cross-Function State-Mutator Slices for time_manipulation (D_cal) ===")
slices_full = {}
with open(ROOT / "data" / "slices_full.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            slices_full[r["id"]] = r

tm_cal = [r for r in slices_full.values() if r["split"] == "cal" and r["vuln_type"] == "time_manipulation"]
sol_index = {p.stem: p for p in (SALZANO_DIR / "contracts").rglob("*.sol")}

# Cache Slither parses per contract
slither_cache = {}
tm_records = []
added_mutator_cnt = 0
added_callee_cnt = 0
slither_parsed_cnt = 0

for r in tm_cal:
    c = r["contract"]
    sol_path = sol_index.get(c)
    code = r["full_code"]
    source_lines = code.splitlines()
    pragma_line = extract_pragma_line(source_lines)
    parts_line = str(r["target_line"]).split("-")
    start = int(parts_line[0])
    end = int(parts_line[-1])

    if c not in slither_cache:
        sl_obj = None
        if sol_path and sol_path.exists():
            for ver in pick_solc_candidates(code):
                solc_exe = str(SOLC_BINS / ver / "solc.exe")
                try:
                    sl_obj = Slither(str(sol_path), solc=solc_exe)
                    break
                except Exception:
                    sl_obj = None
        slither_cache[c] = sl_obj

    sl_obj = slither_cache[c]
    enhanced_slice = r["slice_code"]
    n_mutators = 0
    n_callees = 0

    if sl_obj is not None:
        slither_parsed_cnt += 1
        target_func = None
        target_contract = None
        for contract in sl_obj.contracts:
            for func in contract.functions_declared:
                if func.source_mapping and func.source_mapping.lines:
                    if any(start <= ln <= end for ln in func.source_mapping.lines):
                        target_func = func
                        target_contract = contract
                        break
            if target_func:
                break

        if target_func is not None:
            state_vars = set(target_func.state_variables_read + target_func.state_variables_written)
            sv_snips = [sn for sv in list(state_vars)[:10] if (sn := get_source_snippet(source_lines, sv))]
            mod_snips = [sn for mod in target_func.modifiers if (sn := get_source_snippet(source_lines, mod))]
            func_snip = get_source_snippet(source_lines, target_func)

            # Fixed 1-hop internal callees (proper Function check, excluding target_func)
            callee_funcs = []
            for cal in target_func.internal_calls:
                if isinstance(cal, Function) and cal != target_func and cal.source_mapping and cal.source_mapping.lines:
                    if cal not in callee_funcs:
                        callee_funcs.append(cal)
            callee_snips = [sn for cf in callee_funcs[:2] if (sn := get_source_snippet(source_lines, cf))]
            n_callees = len(callee_snips)
            if n_callees > 0:
                added_callee_cnt += 1

            # Cross-function state-mutator extraction: constructor + up to 3 sibling functions
            # that write any referenced state variable of target_func!
            mutator_funcs = []
            seen_f = {target_func, *callee_funcs[:2]}
            # Search across target_contract and its inheritance hierarchy
            search_contracts = [target_contract] + list(getattr(target_contract, "inheritance", []))
            # 1) Prioritize constructor(s) writing referenced state variables
            for sc in search_contracts:
                for fn in sc.functions_declared:
                    if fn in seen_f:
                        continue
                    if fn.is_constructor and (set(fn.state_variables_written) & state_vars):
                        mutator_funcs.append(fn)
                        seen_f.add(fn)
            # 2) Then lifecycle/setter functions writing referenced state variables (sorted by overlap size, compact first)
            cand_muts = []
            for sc in search_contracts:
                for fn in sc.functions_declared:
                    if fn in seen_f or fn.is_constructor:
                        continue
                    overlap = len(set(fn.state_variables_written) & state_vars)
                    if overlap > 0 and fn.source_mapping and fn.source_mapping.lines:
                        cand_muts.append((-overlap, len(fn.source_mapping.lines), fn))
            cand_muts.sort(key=lambda x: (x[0], x[1]))
            for _, _, fn in cand_muts[:3]:
                if fn not in seen_f:
                    mutator_funcs.append(fn)
                    seen_f.add(fn)

            mut_snips = [sn for mf in mutator_funcs[:4] if (sn := get_source_snippet(source_lines, mf))]
            n_mutators = len(mut_snips)
            if n_mutators > 0:
                added_mutator_cnt += 1

            parts = [pragma_line]
            if sv_snips:
                parts.append("// --- State Variables ---")
                parts.extend(sv_snips)
            if mod_snips:
                parts.append("// --- Modifiers ---")
                parts.extend(mod_snips)
            parts.append("// --- Target Function ---")
            parts.append(func_snip)
            if callee_snips:
                parts.append("// --- 1-hop Internal Callees ---")
                parts.extend(callee_snips)
            if mut_snips:
                parts.append("// --- Cross-Function State Initializers & Mutators ---")
                parts.extend(mut_snips)
            enhanced_slice = "\n".join(parts)

    tm_records.append({
        "id": r["id"],
        "contract": c,
        "target_line": r["target_line"],
        "vuln_type": r["vuln_type"],
        "is_true_vuln": r["is_true_vuln"],
        "cc": r["cc"],
        "cc_group": r["cc_group"],
        "loc": r["loc"],
        "orig_slice_loc": r["slice_loc"],
        "enhanced_slice_loc": len(enhanced_slice.splitlines()),
        "n_mutators_added": n_mutators,
        "n_callees_added": n_callees,
        "slice_code": enhanced_slice,
    })

tm_out = OUT_DIR / "tier2a_tm_enhanced_slices.jsonl"
with open(tm_out, "w", encoding="utf-8") as f:
    for rec in tm_records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

avg_orig = np.mean([x["orig_slice_loc"] for x in tm_records])
avg_enh = np.mean([x["enhanced_slice_loc"] for x in tm_records])
avg_full = np.mean([x["loc"] for x in tm_records])
print(f"  Tier 2A ready: n={len(tm_records)} | Slither parsed={slither_parsed_cnt} | "
      f"mutators added={added_mutator_cnt}/{len(tm_records)} ({100*added_mutator_cnt/len(tm_records):.1f}%) | "
      f"1-hop callees resolved={added_callee_cnt}/{len(tm_records)}")
print(f"  LOC comparison: Full={avg_full:.1f} -> Base Slice={avg_orig:.1f} -> State-Mutator Slice={avg_enh:.1f} "
      f"(-{(1 - avg_enh/avg_full)*100:.1f}% vs Full)")

# ---------------------------------------------------------------------------
# TIER 2B: Modern Solidity (>=0.6.x, incl. 0.8.x) Generalization Dataset
# ---------------------------------------------------------------------------
print("\n=== Preparing Tier 2B: Modern Solidity (0.6.x--0.8.x) Generalization Split ===")
fz = SALZANO_DIR / "further_validation.zip"
mod_sol_dir = OUT_DIR / "modern_sols"
mod_sol_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(fz) as zf:
    df_nr = pd.read_csv(io.BytesIO(zf.read("further_validation/non_real_world_contracts/non_real_world_contracts.csv")))
    sol_bytes = {}
    for n in zf.namelist():
        if n.startswith("further_validation/non_real_world_contracts/") and n.endswith(".sol") and "__MACOSX" not in n:
            sol_bytes[Path(n).name] = zf.read(n)

# Inspect Tag / result / manual_checked values
print("  non_real_world_contracts columns:", list(df_nr.columns))
print("  Tag sample:", df_nr["Tag"].value_counts(dropna=False).head(12).to_dict())
print("  manual_checked sample:", df_nr["manual_checked"].value_counts(dropna=False).head(10).to_dict())

def infer_vuln_category(name_str, tag_str, res_str):
    combo = f"{name_str} {tag_str} {res_str}".lower()
    if "front" in combo:
        return "front_running"
    if "bad_random" in combo or "randomness" in combo:
        return "bad_randomness"
    if "reentrancy" in combo:
        return "reentrancy"
    if "arithmetic" in combo or "overflow" in combo or "underflow" in combo:
        return "arithmetic"
    if "unchecked" in combo or "low-level" in combo or "low_level" in combo:
        return "unchecked_low_calls"
    if "access" in combo or "unprotected" in combo or "tx_origin" in combo or "suicide" in combo:
        return "access_control"
    if "time" in combo or "timestamp" in combo:
        return "time_manipulation"
    if "dos" in combo or "denial" in combo:
        return "denial_service"
    return "other"

def find_target_line_modern(source_lines, tag_str, vtype):
    # If Tag has a code snippet, match it
    if isinstance(tag_str, str) and tag_str.strip().lower() not in ("no", "nan", "", "none"):
        # Sometimes Tag has "snippet: Category;" format
        snippet = tag_str.split(":")[0].strip() if ":" in tag_str else tag_str.strip()
        needle = re.sub(r"\s+", "", snippet)[:35]
        if len(needle) >= 5:
            for idx, ln in enumerate(source_lines, 1):
                if needle in re.sub(r"\s+", "", ln):
                    return idx
    patterns = {
        "reentrancy": r"\.(call|send|transfer)\b",
        "arithmetic": r"(\+=|-=|\*=|\+|\-|\*)",
        "unchecked_low_calls": r"\.(call|send|delegatecall)\b",
        "denial_service": r"\b(for|while)\s*\(",
        "access_control": r"\b(selfdestruct|suicide|tx\.origin|owner|function\s+\w+)",
        "time_manipulation": r"\b(now|block\.timestamp)\b",
    }
    pat = patterns.get(vtype, r"\bfunction\s+\w+")
    for idx, ln in enumerate(source_lines, 1):
        if re.search(pat, ln):
            return idx
    return max(1, len(source_lines) // 2)

modern_records = []
ver_stats = Counter()
ver_slither_ok = Counter()

for idx, row in df_nr.iterrows():
    fname = str(row["name"]).strip()
    if fname not in sol_bytes:
        continue
    code = sol_bytes[fname].decode("utf-8", errors="ignore")
    m_ver = re.search(r"pragma\s+solidity\s+[^0-9;]*(\d+\.\d+)", code)
    ver_mm = m_ver.group(1) if m_ver else "none"
    if ver_mm not in ("0.6", "0.7", "0.8"):
        continue

    tag_str = str(row.get("Tag", "")).strip()
    res_str = str(row.get("result", "")).strip()
    man_str = str(row.get("manual_checked", "")).strip()
    vtype = infer_vuln_category(fname, tag_str, res_str)
    # Determine ground truth label from Tag / manual_checked
    # In Salzano's CSV, check if Tag != 'no' means vulnerable
    is_tp = 0 if tag_str.lower() in ("no", "nan", "", "none") else 1

    # Write temp .sol for Slither
    sol_path = mod_sol_dir / fname
    sol_path.write_text(code, encoding="utf-8")
    source_lines = code.splitlines()
    loc = len(source_lines)
    pragma_line = extract_pragma_line(source_lines)
    tline = find_target_line_modern(source_lines, tag_str, vtype)

    ver_stats[ver_mm] += 1
    sl_obj = None
    for sv in pick_solc_candidates(code):
        solc_exe = str(SOLC_BINS / sv / "solc.exe")
        try:
            sl_obj = Slither(str(sol_path), solc=solc_exe)
            break
        except Exception:
            sl_obj = None

    slice_method = "fallback"
    slice_code = pragma_line + "\n" + fallback_window_slice(source_lines, tline, tline, radius=20)
    cc = len(re.findall(r"\b(if|for|while|require|assert)\b|&&|\|\||\?", code)) + 1

    if sl_obj is not None:
        ver_slither_ok[ver_mm] += 1
        cc = sum(sum(1 for n in fn.nodes if n.is_conditional()) + 1
                 for ct in sl_obj.contracts for fn in ct.functions_declared)
        target_func = None
        for ct in sl_obj.contracts:
            for fn in ct.functions_declared:
                if fn.source_mapping and fn.source_mapping.lines:
                    if min(fn.source_mapping.lines) <= tline <= max(fn.source_mapping.lines):
                        target_func = fn
                        break
            if target_func:
                break
        if target_func is not None:
            svs = set(target_func.state_variables_read + target_func.state_variables_written)
            sv_snips = [sn for sv in list(svs)[:10] if (sn := get_source_snippet(source_lines, sv))]
            mod_snips = [sn for md in target_func.modifiers if (sn := get_source_snippet(source_lines, md))]
            fn_snip = get_source_snippet(source_lines, target_func)
            parts = [pragma_line]
            if sv_snips:
                parts.append("// --- State Variables ---")
                parts.extend(sv_snips)
            if mod_snips:
                parts.append("// --- Modifiers ---")
                parts.extend(mod_snips)
            parts.append("// --- Target Function ---")
            parts.append(fn_snip)
            slice_code = "\n".join(parts)
            slice_method = "slither"

    modern_records.append({
        "id": f"mod_{idx:03d}_{Path(fname).stem}",
        "contract": fname,
        "sol_version": f"{ver_mm}.x",
        "target_line": str(tline),
        "vuln_type": vtype,
        "is_true_vuln": is_tp,
        "tag_raw": tag_str[:80],
        "manual_raw": man_str[:80],
        "loc": loc,
        "cc": cc,
        "slice_loc": len(slice_code.splitlines()),
        "slice_method": slice_method,
        "full_code": code,
        "slice_code": slice_code,
    })

mod_out = OUT_DIR / "tier2b_modern_solidity.jsonl"
with open(mod_out, "w", encoding="utf-8") as f:
    for rec in modern_records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"  Modern Solidity (>=0.6.x) extracted: n={len(modern_records)} | versions={dict(ver_stats)} | Slither AST compile ok={dict(ver_slither_ok)}")
print(f"  Categories: {Counter(r['vuln_type'] for r in modern_records)} | TP={sum(r['is_true_vuln'] for r in modern_records)} / {len(modern_records)}")
print(f"  Avg Full LOC={np.mean([r['loc'] for r in modern_records]):.1f} -> Slice LOC={np.mean([r['slice_loc'] for r in modern_records]):.1f} "
      f"(Slither sliced={sum(r['slice_method']=='slither' for r in modern_records)}/{len(modern_records)})")

# ---------------------------------------------------------------------------
# TIER 2C: Stratified n=300 D_test Subset for T=0.0 vs T=0.7 (3-Seed Variance)
# ---------------------------------------------------------------------------
print("\n=== Preparing Tier 2C: Stratified n=300 D_test Subset (T=0.0 vs T=0.7 3-Seed Check) ===")
# Check existing run_ids on D_test for llama4 & mistral
RES_DIR = ROOT / "results" / "six_models"
for m, fn in [("llama4", "verdicts_llama_full.jsonl"), ("mistral", "verdicts_mistral_full.jsonl")]:
    rc = Counter()
    with open(RES_DIR / fn, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if slices_full.get(rec["id"], {}).get("split") == "test" and rec["mode"] == "slice":
                    rc[int(rec["run_id"])] += 1
    print(f"  Existing D_test slice run_ids for {m:8s}: {dict(sorted(rc.items()))}")

# Build stratified n=300 D_test subset (seed 42)
rng = np.random.default_rng(42)
test_items = [r for r in slices_full.values() if r["split"] == "test"]
strata = defaultdict(list)
for r in test_items:
    strata[(r["vuln_type"], r["is_true_vuln"])].append(r)

sub300 = []
for key in sorted(strata.keys()):
    grp = list(strata[key])
    rng.shuffle(grp)
    k = max(1, int(round(300 * len(grp) / len(test_items))))
    sub300.extend(grp[:k])
# Trim/pad to exact 300
sub300 = sub300[:300]
sub300_out = OUT_DIR / "tier2c_test300.jsonl"
with open(sub300_out, "w", encoding="utf-8") as f:
    for r in sub300:
        f.write(json.dumps({
            "id": r["id"], "contract": r["contract"], "target_line": r["target_line"],
            "vuln_type": r["vuln_type"], "is_true_vuln": r["is_true_vuln"],
            "cc": r["cc"], "cc_group": r["cc_group"], "slice_code": r["slice_code"]
        }, ensure_ascii=False) + "\n")
print(f"  Tier 2C subset ready: n={len(sub300)} (TP={sum(r['is_true_vuln'] for r in sub300)}, pi={100*sum(r['is_true_vuln'] for r in sub300)/len(sub300):.2f}%)")
