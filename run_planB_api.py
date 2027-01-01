#!/usr/bin/env python3
"""
Plan B Targeted Real API Verification Suite (Resumable, Full Raw Text & Latency Logging):
  B1a: Direct api.deepseek.com (deepseek-chat) Full + Slice on stratified n=300 (6 DASP classes, 600 calls)
  B1b: Direct api.deepseek.com (deepseek-chat) Sliced-Input GPTLens on exact matched n=301 subset (602 calls)
  B2a: OpenRouter (deepseek/deepseek-chat) Slice on exact same stratified n=300 (6 DASP classes, 300 calls)
  B2b: OpenRouter (meta-llama/llama-4-scout) Sliced-Input GPTLens on exact matched n=595 subset (1,190 calls)
  B2c: OpenRouter reasoning_tokens live telemetry expansion (n=25 stratified alerts x 3 models = 75 calls)
"""
import os, re, json, time, asyncio
from pathlib import Path
from collections import defaultdict
from openai import AsyncOpenAI

MVP = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
RES = MVP / "results" / "six_models"
OUT_DIR = WORK / "tier2_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load .env silently (never print keys)
_env = MVP / ".env"
if _env.exists():
    for _l in _env.read_text(encoding="utf-8").splitlines():
        _l = _l.strip()
        if _l and not _l.startswith("#") and "=" in _l:
            _k, _v = _l.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

DS_KEY = os.environ.get("DEEPSEEK_FRESH_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
OR_KEY = os.environ.get("FOREIGN_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")
OR_URL = os.environ.get("FOREIGN_BASE_URL", "https://openrouter.ai/api/v1")

DASP_CRITERIA = {
    "reentrancy": "External call (.call(), .send(), .transfer(), or call to an untrusted contract) occurs before state variables are updated, without an effective reentrancy guard/lock.",
    "unchecked_low_calls": "A low-level call (.call(), .send(), .delegatecall(), .callcode()) is invoked without checking its boolean return value (e.g., not wrapped in require(), assert(), or an if-check).",
    "arithmetic": "An integer arithmetic operation (+, -, *, /, +=, -=) in Solidity <0.8.0 can overflow or underflow because it does not use SafeMath or explicit bounds checks.",
    "time_manipulation": "Contract logic, conditions, state changes, deadlines, or payouts directly rely on block.timestamp or now, which miners can slightly manipulate.",
    "access_control": "A sensitive function (e.g., withdrawing funds, changing owner/critical state, or selfdestruct) lacks proper caller authorization (such as onlyOwner / msg.sender check) or has flawed visibility/constructor naming.",
    "denial_service": "Code contains an unbounded loop over dynamic arrays/mappings or external call inside a loop/revert-prone call that can run out of gas or permanently block execution.",
}

PROMPT_TEMPLATE = """You are auditing a Solidity smart contract using the DASP TOP 10 taxonomy.
A static analyzer flagged line(s) {target_line} for vulnerability category: [{vuln_type}].
DASP criterion for [{vuln_type}]:
{criterion}

Inspect the provided code carefully (pay attention to the pragma version, modifiers, require/if checks, SafeMath usage, and state updates).
Decide whether line(s) {target_line} genuinely matches this DASP vulnerability criterion (ACCEPT) or is a false positive (REJECT).

Code:
```solidity
{code}
```

Respond strictly in JSON format with no markdown wrapper:
{{"verdict": "ACCEPT" or "REJECT", "reason": "one brief sentence"}}"""

AUDITOR_PROMPT = """You are a smart contract security auditor (GPTLens Stage 1: Auditor).
A candidate alert was flagged at line(s) {target_line} for category [{vuln_type}] in the following Solidity smart contract.
Analyze the contract carefully and explain:
1. Whether a genuine [{vuln_type}] vulnerability exists at line(s) {target_line}.
2. The exact attack vector or why it is safe (e.g., pragma >=0.8.0, SafeMath, modifiers, checks-effects-interactions).

Contract:
```solidity
{code}
```

Respond strictly in JSON:
{{"auditor_verdict": "VULNERABLE" or "SAFE", "reasoning": "concise technical reasoning (max 3 sentences)"}}"""

CRITIC_PROMPT = """You are a strict smart contract security critic (GPTLens Stage 2: Critic).
Review the Auditor's finding for line(s) {target_line} ([{vuln_type}]) against the contract code.
Score the finding on Correctness (0-9) and Severity (0-9), and give a final binary decision (ACCEPT if genuine vulnerability with Correctness >= 6, else REJECT).

Auditor Report:
- Verdict: {auditor_verdict}
- Reasoning: {reasoning}

Contract:
```solidity
{code}
```

Respond strictly in JSON:
{{"correctness": 0-9, "severity": 0-9, "verdict": "ACCEPT" or "REJECT"}}"""

def parse_json_safe(text: str) -> dict:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.S).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}

def parse_verdict(text: str):
    d = parse_json_safe(text)
    v_str = str(d.get("verdict", "")).upper().strip()
    if v_str == "ACCEPT":
        return 1, "json"
    if v_str == "REJECT":
        return 0, "json"
    up = (text or "").upper()
    if '"ACCEPT"' in up or re.search(r"\bACCEPT\b", up):
        return 1, "fallback"
    if '"REJECT"' in up or re.search(r"\bREJECT\b", up):
        return 0, "fallback"
    return 0, "ambiguous_reject"

def load_done(path: Path, key_fn):
    done = set()
    if path.exists():
        for l in open(path, encoding="utf-8"):
            if l.strip():
                try:
                    done.add(key_fn(json.loads(l)))
                except Exception:
                    pass
    return done

async def run_triage_batch(tag, client, model_id, jobs, out_path, conc=15):
    done = load_done(out_path, lambda r: (r["id"], r["mode"]))
    todo = [j for j in jobs if (j[0]["id"], j[1]) not in done]
    print(f"[{tag}] total={len(jobs)}, already_done={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return
    sem = asyncio.Semaphore(conc)
    lock = asyncio.Lock()
    ok = fail = 0

    async def worker(item, mode, code_text):
        nonlocal ok, fail
        max_chars = 20000 if "full" in mode else 12000
        prompt = PROMPT_TEMPLATE.format(
            target_line=item["target_line"],
            vuln_type=item["vuln_type"],
            criterion=DASP_CRITERIA[item["vuln_type"]],
            code=code_text[:max_chars],
        )
        async with sem:
            for attempt in range(4):
                t0 = time.perf_counter()
                try:
                    resp = await client.chat.completions.create(
                        model=model_id, temperature=0.7,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    raw_d = resp.model_dump()
                    txt = (resp.choices[0].message.content or "").strip()
                    usage = raw_d.get("usage") or {}
                    v, parse_src = parse_verdict(txt)
                    rec = {
                        "id": item["id"], "contract": item["contract"], "vuln_type": item["vuln_type"],
                        "is_true_vuln": item["is_true_vuln"], "mode": mode, "model": model_id,
                        "resp_model": raw_d.get("model"), "verdict": v, "parse_src": parse_src,
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "completion_tokens_details": usage.get("completion_tokens_details"),
                        "latency_ms": lat_ms, "raw_content": txt,
                    }
                    async with lock:
                        with open(out_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ok += 1
                    return
                except Exception as e:
                    if attempt == 3:
                        async with lock:
                            fail += 1
                        if fail <= 5:
                            print(f"  [{tag}] ERR id={item['id']} {mode}: {str(e)[:120]}", flush=True)
                        return
                    await asyncio.sleep(1.5 * (attempt + 1))

    await asyncio.gather(*(worker(*j) for j in todo))
    print(f"[{tag}] DONE ok={ok}, fail={fail}", flush=True)

async def run_sliced_gptlens(tag, client, model_id, items_list, out_path, conc=15):
    done = load_done(out_path, lambda r: r["id"])
    todo = [it for it in items_list if it["id"] not in done]
    print(f"[{tag}] total={len(items_list)}, already_done={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return
    sem = asyncio.Semaphore(conc)
    lock = asyncio.Lock()
    ok = fail = 0

    async def worker(item):
        nonlocal ok, fail
        code = item["slice_code"][:12000]
        p1 = AUDITOR_PROMPT.format(target_line=item["target_line"], vuln_type=item["vuln_type"], code=code)
        async with sem:
            for attempt in range(4):
                t0 = time.perf_counter()
                try:
                    r1 = await client.chat.completions.create(
                        model=model_id, temperature=0.7,
                        messages=[{"role": "user", "content": p1}],
                    )
                    txt1 = (r1.choices[0].message.content or "").strip()
                    d1 = parse_json_safe(txt1)
                    aud_v = str(d1.get("auditor_verdict", "SAFE")).upper().strip()
                    reason = str(d1.get("reasoning", ""))[:400]
                    t1_in = int(r1.usage.prompt_tokens if r1.usage else 0)
                    t1_out = int(r1.usage.completion_tokens if r1.usage else 0)

                    p2 = CRITIC_PROMPT.format(
                        target_line=item["target_line"], vuln_type=item["vuln_type"],
                        auditor_verdict=aud_v, reasoning=reason, code=code,
                    )
                    r2 = await client.chat.completions.create(
                        model=model_id, temperature=0.0,
                        messages=[{"role": "user", "content": p2}],
                    )
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    txt2 = (r2.choices[0].message.content or "").strip()
                    d2 = parse_json_safe(txt2)
                    verdict = 1 if str(d2.get("verdict", "")).upper().strip() == "ACCEPT" else 0
                    t2_in = int(r2.usage.prompt_tokens if r2.usage else 0)
                    t2_out = int(r2.usage.completion_tokens if r2.usage else 0)

                    rec = {
                        "id": item["id"], "contract": item["contract"], "vuln_type": item["vuln_type"],
                        "is_true_vuln": item["is_true_vuln"], "model": model_id,
                        "auditor_verdict": 1 if "VULN" in aud_v else 0,
                        "critic_correctness": d2.get("correctness", 0),
                        "verdict": verdict,
                        "total_prompt_tokens": t1_in + t2_in,
                        "total_completion_tokens": t1_out + t2_out,
                        "latency_ms": lat_ms,
                        "auditor_raw": txt1, "critic_raw": txt2,
                    }
                    async with lock:
                        with open(out_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ok += 1
                    return
                except Exception as e:
                    if attempt == 3:
                        async with lock:
                            fail += 1
                        if fail <= 5:
                            print(f"  [{tag}] ERR id={item['id']}: {str(e)[:120]}", flush=True)
                        return
                    await asyncio.sleep(1.5 * (attempt + 1))

    await asyncio.gather(*(worker(it) for it in todo))
    print(f"[{tag}] DONE ok={ok}, fail={fail}", flush=True)

async def main():
    slices_full = {r["id"]: r for r in (json.loads(l) for l in open(MVP / "data" / "slices_full.jsonl", encoding="utf-8") if l.strip())}
    test300 = [json.loads(l) for l in open(WORK / "tier2_data" / "tier2c_test300.jsonl", encoding="utf-8") if l.strip()]
    # Hydrate full_code & slice_code from slices_full
    test300_full = [slices_full[r["id"]] for r in test300]

    gpt_ds_ids = [json.loads(l)["id"] for l in open(RES / "baseline_gptlens_test600.jsonl", encoding="utf-8") if l.strip()]
    gpt_l4_ids = [json.loads(l)["id"] for l in open(RES / "baseline_gptlens_llama_test600.jsonl", encoding="utf-8") if l.strip()]
    gpt_ds_items = [slices_full[i] for i in gpt_ds_ids]
    gpt_l4_items = [slices_full[i] for i in gpt_l4_ids]

    # Pick n=25 stratified alerts from test300 for reasoning_tokens expansion (4-5 per category)
    by_cat = defaultdict(list)
    for it in test300_full:
        by_cat[it["vuln_type"]].append(it)
    spot25 = []
    for c in sorted(by_cat):
        spot25.extend(by_cat[c][:4])
    spot25.append(by_cat["arithmetic"][4])  # exact 25

    ds_client = AsyncOpenAI(api_key=DS_KEY, base_url="https://api.deepseek.com/v1", timeout=60.0)
    or_client = AsyncOpenAI(api_key=OR_KEY, base_url=OR_URL, timeout=60.0)

    try:
        # Run DeepSeek direct tasks & OpenRouter tasks concurrently!
        jobs_ds_direct = (
            [(it, "slice_ds_direct_r4", it["slice_code"]) for it in test300_full]
            + [(it, "full_ds_direct_r4", it["full_code"]) for it in test300_full]
        )
        jobs_or_ds = [(it, "slice_ds_or_r4", it["slice_code"]) for it in test300_full]
        jobs_spot_m = [(it, "spot25_mistral", it["slice_code"]) for it in spot25]
        jobs_spot_g = [(it, "spot25_gptoss", it["slice_code"]) for it in spot25]
        jobs_spot_d = [(it, "spot25_ds_or", it["slice_code"]) for it in spot25]

        await asyncio.gather(
            run_triage_batch("B1a_DS_Direct_300", ds_client, "deepseek-chat", jobs_ds_direct, OUT_DIR / "planB_ds_direct_300.jsonl", conc=18),
            run_sliced_gptlens("B1b_GPTLens_Sliced_DS_301", ds_client, "deepseek-chat", gpt_ds_items, OUT_DIR / "planB_gptlens_sliced_ds301.jsonl", conc=15),
            run_triage_batch("B2a_DS_OR_Slice_300", or_client, "deepseek/deepseek-chat", jobs_or_ds, OUT_DIR / "planB_ds_or_slice_300.jsonl", conc=10),
            run_sliced_gptlens("B2b_GPTLens_Sliced_L4_595", or_client, "meta-llama/llama-4-scout", gpt_l4_items, OUT_DIR / "planB_gptlens_sliced_l4_595.jsonl", conc=15),
            run_triage_batch("B2c_Spot25_Mistral", or_client, "mistralai/mistral-5-nano", jobs_spot_m, OUT_DIR / "planB_reasoning_spot25.jsonl", conc=6),
            run_triage_batch("B2c_Spot25_GPTOSS", or_client, "openai/gpt-oss-20b", jobs_spot_g, OUT_DIR / "planB_reasoning_spot25.jsonl", conc=6),
            run_triage_batch("B2c_Spot25_DS_OR", or_client, "deepseek/deepseek-chat", jobs_spot_d, OUT_DIR / "planB_reasoning_spot25.jsonl", conc=6),
        )
    finally:
        await ds_client.close()
        await or_client.close()

if __name__ == "__main__":
    asyncio.run(main())
