"""Calls the AI model safely: tries two models, checks the answer, logs everything."""
import json
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def numbers_in(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def check_numbers(answer, facts):
    """The AI may only use numbers that we gave it, so it cannot invent any."""
    invented = numbers_in(answer) - numbers_in(facts) - {24.0, 95.0, 2.5}   # 24 hours, N95, PM2.5
    if invented:
        raise ValueError(f"the answer contains numbers that are not in the facts: {sorted(invented)}")


def hide_key(text):
    key = os.getenv("GROQ_API_KEY", "").strip()
    return text.replace(key, "***") if key else text


def ask(agent, run_id, prompt, check):
    """Returns (answer, log rows). The answer is None if every model failed.

    check(answer) turns the text into the final result, or raises an error
    if the text cannot be used.
    """
    calls = []
    for model in MODELS:
        started = time.time()
        reply, error, result = "", "", None
        try:
            from groq import Groq
            client = Groq(api_key=os.environ["GROQ_API_KEY"].strip(), timeout=40, max_retries=1)
            answer = client.chat.completions.create(
                model=model, temperature=0.3, max_completion_tokens=3000,
                reasoning_effort="low", response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}])
            reply = answer.choices[0].message.content or ""
            result = check(json.loads(reply))
        except Exception as problem:            # any failure must lead to the fallback
            error = hide_key(f"{type(problem).__name__}: {problem}")[:500]
        calls.append({"call_id": f"{run_id}-{agent}-{model}",
                      "time": pd.Timestamp.now(tz="UTC").floor("s"), "run_id": run_id,
                      "agent": agent, "model": model, "prompt": prompt, "response": reply,
                      "latency_ms": round((time.time() - started) * 1000),
                      "status": "failed" if error else "ok", "error": error})
        print(f"   {model}: {'FAILED, ' + error if error else 'ok'}")
        if not error:
            return result, calls
    return None, calls