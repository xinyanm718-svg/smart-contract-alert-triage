#!/usr/bin/env python3
"""
Tier 2 Targeted API Experiments (Resumable, Low-Cost, Exact Paper Prompt Protocol):
  - Tier 2A: Cross-Function State-Mutator Slicing Repair on D_cal time_manipulation (n=308)
             Models: DeepSeek-V3, Qwen-Plus, GPT-OSS-20B (all 3 models that degraded on TM).
  - Tier 2B: Deterministic T=0.0 Decoding + 3-Seed Variance (T=0.7 run_id=2) on
             stratified D_test subset (n=300) for Llama-4-Scout & Mistral-5-Nano.
  - Tier 2C: Modern Solidity (0.7.x--0.8.x) Slicer Compatibility & Triage Check on
             Salzano's compilable modern contracts (Full vs. AST-Slice) for Llama-4 & Mistral-5.
"""

import os
import re
import time
import json
import asyncio
import logging
from pathlib import Path
from collections import Counter
import numpy as np
from openai import AsyncOpenAI

logging.getLogger("CryticCompile").setLevel(logging.ERROR)

MVP_ROOT = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\sc-cascade-mvp")
WORK_DIR = Path(r"C:\Users\keaiy\.gemini\antigravity\scratch\emse-smart-contract-triage")
T2_DIR = WORK_DIR / "tier2_data"
T2_OUT = WORK_DIR / "tier2_results"
T2_OUT.mkdir(parents=True, exist_ok=True)

# Load .env silently (never print keys!)
_env_file = MVP_ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

MODEL_CFG = {
    "deepseek": {
        "model_id": "deepseek/deepseek-chat",
        "base_url": os.getenv("FOREIGN_BASE_URL", "https://openrouter.ai/api/v1"),
        "key_envs": ["FOREIGN_API_KEY", "OPENROUTER_API_KEY"],
        "conc": 5,
    },
    "qwen": {
        "model_id": os.getenv("QWEN_MODEL", "qwen-plus"),
        "base_url": os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "key_envs": ["QWEN_API_KEY"],
        "conc": 15,
    },
    "gptoss": {
        "model_id": os.getenv("GPT_MODEL", "openai/gpt-oss-20b"),
        "base_url": os.getenv("FOREIGN_BASE_URL", "https://openrouter.ai/api/v1"),
        "key_envs": ["FOREIGN_API_KEY", "OPENROUTER_API_KEY"],
        "conc": 15,
    },
    "llama4": {
        "model_id": os.getenv("LLAMA_MODEL", "meta-llama/llama-4-scout"),
        "base_url": os.getenv("FOREIGN_BASE_URL", "https://openrouter.ai/api/v1"),
        "key_envs": ["FOREIGN_API_KEY", "OPENROUTER_API_KEY"],
        "conc": 15,
    },
    "mistral": {
        "model_id": os.getenv("MISTRAL_MODEL", "mistralai/mistral-5-nano"),
        "base_url": os.getenv("FOREIGN_BASE_URL", "https://openrouter.ai/api/v1"),
        "key_envs": ["FOREIGN_API_KEY", "OPENROUTER_API_KEY"],
        "conc": 15,
    },
}

DASP_CRITERIA = {
    "reentrancy": "External call (.call(), .send(), .transfer(), or call to an untrusted contract) occurs before state variables are updated, without an effective reentrancy guard/lock.",
    "unchecked_low_calls": "A low-level call (.call(), .send(), .delegatecall(), .callcode()) is invoked without checking its boolean return value (e.g., not wrapped in require(), assert(), or an if-check).",
    "arithmetic": "An integer arithmetic operation (+, -, *, /, +=, -=) in Solidity <0.8.0 can overflow or underflow because it does not use SafeMath or explicit bounds checks.",
    "time_manipulation": "Contract logic, conditions, state changes, deadlines, or payouts directly rely on block.timestamp or now, which miners can slightly manipulate.",
    "access_control": "A sensitive function (e.g., withdrawing funds, changing owner/critical state, or selfdestruct) lacks proper caller authorization (such as onlyOwner / msg.sender check) or has flawed visibility/constructor naming.",
    "denial_service": "Code contains an unbounded loop over dynamic arrays/mappings or external call inside a loop/revert-prone call that can run out of gas or permanently block execution.",
    "bad_randomness": "Contract generates randomness using predictable on-chain values such as block.timestamp, blockhash, or block.difficulty.",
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


def parse_verdict(text: str) -> int:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return 1 if str(d.get("verdict", "")).upper().strip() == "ACCEPT" else 0
        except Exception:
            pass
    u = text.upper()
    if "ACCEPT" in u and "REJECT" not in u:
        return 1
    return 0


def get_client(mkey: str) -> tuple[AsyncOpenAI, str, int]:
    cfg = MODEL_CFG[mkey]
    key = ""
    for env_name in cfg["key_envs"]:
        key = os.getenv(env_name, "")
        if key:
            break
    if not key:
        raise RuntimeError(f"Missing API key for {mkey}")
    return AsyncOpenAI(api_key=key, base_url=cfg["base_url"], timeout=60.0), cfg["model_id"], cfg["conc"]


async def call_one(client, sem, mkey, model_id, item, mode, code_text, temperature, run_id):
    max_chars = 20000 if mode == "full" else 14000
    crit = DASP_CRITERIA.get(item["vuln_type"], "Standard DASP TOP 10 vulnerability definition.")
    prompt = PROMPT_TEMPLATE.format(
        target_line=item["target_line"],
        vuln_type=item["vuln_type"],
        criterion=crit,
        code=code_text[:max_chars],
    )
    async with sem:
        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                resp = await client.chat.completions.create(
                    model=model_id,
                    temperature=temperature,
                    messages=[{"role": "user", "content": prompt}],
                )
                lat = round((time.perf_counter() - t0) * 1000.0, 1)
                txt = resp.choices[0].message.content or ""
                v = parse_verdict(txt)
                return {
                    "id": item["id"],
                    "contract": item["contract"],
                    "vuln_type": item["vuln_type"],
                    "model_key": mkey,
                    "model": model_id,
                    "mode": mode,
                    "temperature": temperature,
                    "run_id": run_id,
                    "is_true_vuln": item["is_true_vuln"],
                    "verdict": v,
                    "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
                    "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
                    "latency_ms": lat,
                }
            except Exception as e:
                if attempt == 3:
                    return {
                        "_error": True,
                        "id": item["id"],
                        "model_key": mkey,
                        "mode": mode,
                        "temperature": temperature,
                        "run_id": run_id,
                        "error": str(e)[:180],
                    }
                await asyncio.sleep(2.0 * (attempt + 1))


async def run_batch(tag: str, mkey: str, jobs: list[tuple[dict, str, str, float, int]], out_path: Path):
    done = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if not r.get("_error"):
                        done.add((r["id"], r["model_key"], r["mode"], float(r["temperature"]), int(r["run_id"])))

    pending = [j for j in jobs if (j[0]["id"], mkey, j[1], float(j[3]), int(j[4])) not in done]
    print(f"[{tag} | {mkey}] total={len(jobs)}, already_done={len(done)}, pending={len(pending)}", flush=True)
    if not pending:
        return

    client, model_id, conc = get_client(mkey)
    sem = asyncio.Semaphore(conc)
    coros = [call_one(client, sem, mkey, model_id, it, mode, code, temp, rid) for (it, mode, code, temp, rid) in pending]
    ok, err = 0, 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for fut in asyncio.as_completed(coros):
            res = await fut
            if res.get("_error"):
                err += 1
            else:
                ok += 1
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
            if (ok + err) % 100 == 0 or (ok + err) == len(pending):
                print(f"  [{tag} | {mkey}] progress {ok+err}/{len(pending)} (ok={ok}, err={err})", flush=True)
    await client.close()


async def main():
    import socket
    socket.getaddrinfo("api.deepseek.com", 443)  # Fast preflight check
    # --- Tier 2A: time_manipulation State-Mutator Repair (n=308 x 3 models) ---
    tm_items = [json.loads(l) for l in open(T2_DIR / "tier2a_tm_enhanced_slices.jsonl", encoding="utf-8") if l.strip()]
    out_2a = T2_OUT / "tier2a_tm_repair_verdicts.jsonl"
    for mkey in ("deepseek", "qwen", "gptoss"):
        jobs = [(it, "slice_state_mutators", it["slice_code"], 0.7, 0) for it in tm_items]
        await run_batch("Tier2A_TM_Repair", mkey, jobs, out_2a)

    # --- Tier 2B: Stratified D_test n=300 (T=0.0 + T=0.7 run_id=2) for Llama-4 & Mistral-5 ---
    t300_items = [json.loads(l) for l in open(T2_DIR / "tier2c_test300.jsonl", encoding="utf-8") if l.strip()]
    out_2b = T2_OUT / "tier2b_temp_seed_verdicts.jsonl"
    for mkey in ("llama4", "mistral"):
        jobs = []
        for it in t300_items:
            jobs.append((it, "slice", it["slice_code"], 0.0, 0))  # Deterministic T=0.0
            jobs.append((it, "slice", it["slice_code"], 0.7, 2))  # 3rd stochastic seed at T=0.7
        await run_batch("Tier2B_Temp_Seed", mkey, jobs, out_2b)

    # --- Tier 2C: Modern Solidity (0.7.x--0.8.x) Compilable Split (Full vs. AST-Slice) ---
    mod_path = T2_DIR / "tier2b_modern_compilable.jsonl"
    if mod_path.exists():
        mod_items = [json.loads(l) for l in open(mod_path, encoding="utf-8") if l.strip()]
        out_2c = T2_OUT / "tier2c_modern_verdicts.jsonl"
        for mkey in ("llama4", "mistral", "qwen"):
            jobs = []
            for it in mod_items:
                jobs.append((it, "full", it["full_code"], 0.7, 0))
                jobs.append((it, "slice", it["slice_code"], 0.7, 0))
            await run_batch("Tier2C_Modern08", mkey, jobs, out_2c)

    print("\nALL TIER 2 API EXPERIMENTS COMPLETED!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
