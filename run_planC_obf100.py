#!/usr/bin/env python3
"""
Plan C - #1: Identifier-Obfuscation / Anti-Memorization Probe (n=100 on strict D_test^cg)
Strips all comments and renames all non-keyword/non-builtin identifiers to id_0, id_1, ...
while preserving original line numbers and Solidity/EVM semantics.
Runs Llama-4-Scout + Mistral-5-Nano via OpenRouter (200 real API calls, full raw text saved).
"""
import os, re, json, time
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request
import numpy as np

MVP = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
RES = MVP / "results" / "six_models"
T2O = WORK / "tier2_results"
T2O.mkdir(exist_ok=True)
OUT_JSONL = T2O / "planC_obf_100.jsonl"

# Load OpenRouter key
OR_KEY = ""
for line in (MVP / ".env").read_text(encoding="utf-8").splitlines():
    if line.startswith("OPENROUTER_API_KEY="):
        OR_KEY = line.split("=", 1)[1].strip().strip('"').strip("'")
assert OR_KEY, "Missing OPENROUTER_API_KEY"

CRITERIA = {
    "reentrancy": "External call (.call(), .send(), .transfer(), or call to an untrusted contract) occurs before state variables are updated, without an effective reentrancy guard/lock.",
    "unchecked_low_calls": "A low-level call (.call(), .send(), .delegatecall(), .callcode()) is invoked without checking its boolean return value (e.g., not wrapped in require(), assert(), or an if-check).",
    "arithmetic": "An integer arithmetic operation (+, -, *, /, +=, -=) in Solidity <0.8.0 can overflow or underflow because it does not use SafeMath or explicit bounds checks.",
    "time_manipulation": "Contract logic, conditions, state changes, deadlines, or payouts directly rely on block.timestamp or now, which miners can slightly manipulate.",
    "access_control": "A sensitive function (e.g., withdrawing funds, changing owner/critical state, or selfdestruct) lacks proper caller authorization (such as onlyOwner / msg.sender check) or has flawed visibility/constructor naming.",
    "denial_service": "Code contains an unbounded loop over dynamic arrays/mappings or external call inside a loop/revert-prone call that can run out of gas or permanently block execution.",
}

SOL_KEYWORDS = {
    "pragma","solidity","contract","library","interface","abstract","is","using","for","struct","enum",
    "event","modifier","function","constructor","fallback","receive","mapping","returns","return",
    "public","private","internal","external","view","pure","payable","constant","immutable","virtual","override",
    "memory","storage","calldata","indexed","anonymous","unchecked","try","catch","assembly","let",
    "if","else","while","do","break","continue","new","delete","emit","throw","revert","require","assert",
    "true","false","bool","string","address","byte","bytes","int","uint","fixed","ufixed","var",
    "msg","sender","value","data","sig","gas","tx","origin","gasprice","block","timestamp","number",
    "difficulty","gaslimit","coinbase","blockhash","now","this","super","suicide","selfdestruct",
    "call","delegatecall","callcode","staticcall","send","transfer","balance","code","codehash",
    "keccak256","sha256","sha3","ecrecover","ripemd160","addmod","mulmod","push","pop","length",
    "abi","encode","encodePacked","encodeWithSelector","encodeWithSignature","decode",
    "wei","gwei","szabo","finney","ether","seconds","minutes","hours","days","weeks","years",
    "type","min","max","creationCode","runtimeCode","_",
}
for b in range(8, 257, 8):
    SOL_KEYWORDS.add(f"uint{b}"); SOL_KEYWORDS.add(f"int{b}")
for b in range(1, 33):
    SOL_KEYWORDS.add(f"bytes{b}")

def obfuscate_slice(slice_code: str) -> str:
    # Keep original "123: " line prefix on each line; strip comments & rename user identifiers
    lines = slice_code.splitlines()
    prefixes, bodies = [], []
    for ln in lines:
        m = re.match(r"^(\s*\d+:\s?)(.*)$", ln)
        if m:
            prefixes.append(m.group(1))
            bodies.append(m.group(2))
        else:
            prefixes.append("")
            bodies.append(ln)
    joined = "\n".join(bodies)
    # Strip /* ... */ preserving newlines
    joined = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), joined, flags=re.S)
    # Strip // ... to end of line
    joined = re.sub(r"//[^\n]*", "", joined)
    # Rename identifiers deterministically (skip pragma line)
    id_map = {}
    out_lines = []
    for pref, body in zip(prefixes, joined.splitlines()):
        if "pragma solidity" in body:
            out_lines.append(pref + body)
            continue
        def repl(match):
            tok = match.group(0)
            if tok in SOL_KEYWORDS or tok.startswith("0x") or tok[0].isdigit():
                return tok
            if tok not in id_map:
                id_map[tok] = f"id_{len(id_map)}"
            return id_map[tok]
        # Avoid touching string literals
        parts = re.split(r'(".*?"|\'.*?\')', body)
        for pi in range(0, len(parts), 2):
            parts[pi] = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", repl, parts[pi])
        out_lines.append(pref + "".join(parts))
    return "\n".join(out_lines)

# Load dataset & strict D_test^cg
items = {r["id"]: r for r in (json.loads(l) for l in open(MVP/"data"/"slices_full.jsonl", encoding="utf-8") if l.strip())}
M6 = ["deepseek","qwen","glm","llama4","mistral","gptoss"]
FNS = {"deepseek":"verdicts_deepseek_full.jsonl","qwen":"verdicts_qwen_full.jsonl","glm":"verdicts_glm_flash_full.jsonl",
       "llama4":"verdicts_llama_full.jsonl","mistral":"verdicts_mistral_full.jsonl","gptoss":"verdicts_gpt_full.jsonl"}
orig_v = {m: {} for m in ("llama4", "mistral")}
all_have = set(items.keys())
for m, fn in FNS.items():
    have_m = set()
    for l in open(RES/fn, encoding="utf-8"):
        r = json.loads(l)
        if r["mode"] == "slice" and int(r["run_id"]) == 0:
            have_m.add(r["id"])
            if m in orig_v:
                orig_v[m][r["id"]] = 1 if r["verdict"] in (1, True, "1", "true", "True") else 0
    all_have &= have_m

all_ids = [i for i in items if i in all_have]
rng = np.random.default_rng(42)
cs = sorted(set(items[i]["contract"] for i in all_ids))
rng.shuffle(cs)
cgc = set(cs[:int(0.30 * len(cs))])
cg_test = [i for i in all_ids if items[i]["contract"] not in cgc]

# Stratified sample n=100 from strict D_test^cg by (vuln_type, is_true_vuln)
rng_s = np.random.default_rng(2026)
strata = defaultdict(list)
for i in cg_test:
    strata[(items[i]["vuln_type"], items[i]["is_true_vuln"])].append(i)
sample_ids = []
N_TARGET = 100
for k, idlist in sorted(strata.items()):
    idlist = sorted(idlist)
    rng_s.shuffle(idlist)
    take = max(1, round(N_TARGET * len(idlist) / len(cg_test)))
    sample_ids.extend(idlist[:min(take, len(idlist))])
# Trim/pad to exact 100
if len(sample_ids) > N_TARGET:
    rng_s.shuffle(sample_ids)
    sample_ids = sorted(sample_ids[:N_TARGET])
elif len(sample_ids) < N_TARGET:
    rem = [i for i in cg_test if i not in set(sample_ids)]
    rng_s.shuffle(rem)
    sample_ids = sorted(sample_ids + rem[:N_TARGET - len(sample_ids)])

print(f"Selected stratified n={len(sample_ids)} from D_test^cg (TP={sum(items[i]['is_true_vuln'] for i in sample_ids)})")
print("Sample obfuscated preview (first alert):")
print(obfuscate_slice(items[sample_ids[0]]["slice_code"])[:350])

# Load already completed rows for resume safety
done = {}
if OUT_JSONL.exists():
    for l in open(OUT_JSONL, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            done[(r["model_key"], r["id"])] = r

def parse_verdict(raw: str):
    t = raw.strip()
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("verdict", "")).upper()
            if "ACCEPT" in v: return 1, "json"
            if "REJECT" in v: return 0, "json"
        except Exception:
            pass
    u = t.upper()
    if "ACCEPT" in u and "REJECT" not in u: return 1, "fallback"
    return 0, "fallback"

def call_or(model_id: str, prompt: str, max_tok: int):
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": max_tok,
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {OR_KEY}", "Content-Type": "application/json"},
    )
    for attempt in range(5):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                d = json.loads(resp.read().decode("utf-8"))
                lat_ms = (time.time() - t0) * 1000.0
                msg = d["choices"][0]["message"]
                raw = msg.get("content") or ""
                u = d.get("usage") or {}
                return raw, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), lat_ms
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))

JOBS = []
for mkey, mid, mtok in [("llama4", "meta-llama/llama-4-scout", 256), ("mistral", "mistralai/mistral-5-nano", 4096)]:
    for aid in sample_ids:
        if (mkey, aid) not in done:
            JOBS.append((mkey, mid, mtok, aid))

print(f"Pending OpenRouter obfuscation calls: {len(JOBS)}")

def run_one(job):
    mkey, mid, mtok, aid = job
    r = items[aid]
    vt = r["vuln_type"]
    obf = obfuscate_slice(r["slice_code"])
    tline = str(r["target_line"])
    prompt = (
        f"You are auditing a Solidity smart contract using the DASP TOP 10 taxonomy. "
        f"A static analyzer flagged line(s) {tline} for vulnerability category: [{vt}]. "
        f"DASP criterion for [{vt}]: {CRITERIA[vt]} "
        f"Inspect the provided code carefully (pay attention to the pragma version, modifiers, require/if checks, SafeMath usage, and state updates). "
        f"Decide whether line(s) {tline} genuinely matches this DASP vulnerability criterion (ACCEPT) or is a false positive (REJECT). "
        f"Code:\n{obf}\n"
        f'Respond strictly in JSON format with no markdown wrapper: {{"verdict": "ACCEPT" or "REJECT", "reason": "one brief sentence"}}.'
    )
    raw, pt, ct, lat_ms = call_or(mid, prompt, mtok)
    v, psrc = parse_verdict(raw)
    return {
        "id": aid, "model_key": mkey, "model_id": mid, "mode": "slice_obf_100",
        "vuln_type": vt, "is_true_vuln": r["is_true_vuln"], "verdict": v, "parse_src": psrc,
        "prompt_tokens": pt, "completion_tokens": ct, "latency_ms": round(lat_ms, 1), "raw_text": raw,
    }

if JOBS:
    with ThreadPoolExecutor(max_workers=4) as ex, open(OUT_JSONL, "a", encoding="utf-8") as fout:
        futs = [ex.submit(run_one, j) for j in JOBS]
        cnt = 0
        for f in as_completed(futs):
            rec = f.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done[(rec["model_key"], rec["id"])] = rec
            cnt += 1
            if cnt % 25 == 0 or cnt == len(JOBS):
                print(f"  Completed {cnt}/{len(JOBS)}")

# Compute exact comparison: Original vs Obfuscated on matched n=100
def f1_metrics(yt, yp):
    yt, yp = np.asarray(yt, int), np.asarray(yp, int)
    tp = int(((yt==1)&(yp==1)).sum()); fp = int(((yt==0)&(yp==1)).sum()); fn = int(((yt==1)&(yp==0)).sum()); tn = int(((yt==0)&(yp==0)).sum())
    p = tp/(tp+fp) if (tp+fp) else 0.0; r = tp/(tp+fn) if (tp+fn) else 0.0
    f1 = 2*p*r/(p+r) if (p+r) else 0.0; fpr = fp/(fp+tn) if (fp+tn) else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, P=round(p,4), R=round(r,4), FPR=round(fpr,4), F1=round(f1,4))

def clustered_bs_diff(id_list, pa, pb, B=5000, seed=42):
    by_c = defaultdict(list)
    for i in id_list: by_c[items[i]["contract"]].append(i)
    ck = sorted(by_c.keys()); nc = len(ck)
    st = np.zeros((nc, 6), int)
    for idx, c in enumerate(ck):
        for i in by_c[c]:
            y = items[i]["is_true_vuln"]; a, b = pa[i], pb[i]
            if y==1 and a==1: st[idx,0]+=1
            elif y==0 and a==1: st[idx,1]+=1
            elif y==1 and a==0: st[idx,2]+=1
            if y==1 and b==1: st[idx,3]+=1
            elif y==0 and b==1: st[idx,4]+=1
            elif y==1 and b==0: st[idx,5]+=1
    tot = st.sum(0)
    fa0 = 2*tot[0]/(2*tot[0]+tot[1]+tot[2]) if (2*tot[0]+tot[1]+tot[2]) else 0.0
    fb0 = 2*tot[3]/(2*tot[3]+tot[4]+tot[5]) if (2*tot[3]+tot[4]+tot[5]) else 0.0
    rg = np.random.default_rng(seed); df = np.empty(B)
    for b in range(B):
        s = st[rg.integers(0, nc, nc)].sum(0)
        fa = 2*s[0]/(2*s[0]+s[1]+s[2]) if (2*s[0]+s[1]+s[2]) else 0.0
        fb = 2*s[3]/(2*s[3]+s[4]+s[5]) if (2*s[3]+s[4]+s[5]) else 0.0
        df[b] = fa - fb
    pv = min(1.0, max(float(2*min(np.mean(df<=0), np.mean(df>=0))), 1.0/(B+1)))
    return dict(diff_pp=round((fa0-fb0)*100, 2), ci95=[round(float(np.percentile(df,2.5))*100,2), round(float(np.percentile(df,97.5))*100,2)], p=round(pv,4))

yt = [items[i]["is_true_vuln"] for i in sample_ids]
print("\n=== #1 IDENTIFIER-OBFUSCATION PROBE RESULTS (n=100, D_test^cg) ===")
for tag, pa, pb in [
    ("Llama-4-Scout", {i: done[("llama4",i)]["verdict"] for i in sample_ids}, {i: orig_v["llama4"][i] for i in sample_ids}),
    ("Mistral-5-Nano", {i: done[("mistral",i)]["verdict"] for i in sample_ids}, {i: orig_v["mistral"][i] for i in sample_ids}),
    ("Cross-2 (L4+Mistral)", {i: int(done[("llama4",i)]["verdict"] and done[("mistral",i)]["verdict"]) for i in sample_ids},
                             {i: int(orig_v["llama4"][i] and orig_v["mistral"][i]) for i in sample_ids}),
]:
    m_obf = f1_metrics(yt, [pa[i] for i in sample_ids])
    m_org = f1_metrics(yt, [pb[i] for i in sample_ids])
    agree = np.mean([pa[i] == pb[i] for i in sample_ids]) * 100.0
    bs = clustered_bs_diff(sample_ids, pa, pb)
    print(f"  {tag:22s} | Orig F1={m_org['F1']:.4f} (FPR={m_org['FPR']:.4f}) -> Obf F1={m_obf['F1']:.4f} (FPR={m_obf['FPR']:.4f}) | dF1={bs['diff_pp']:+.2f} pp {bs['ci95']} p={bs['p']:.4f} | Agree={agree:.1f}%")
print("JSON compliance:", Counter((m, done[(m,i)]["parse_src"]) for m in ("llama4","mistral") for i in sample_ids))
