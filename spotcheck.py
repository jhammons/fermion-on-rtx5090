#!/usr/bin/env python3
"""Quality spot-checks for Neutrino-2 via its OpenAI-compatible API.

Runs four prompts (reasoning traps, code, constraint-following), records
wall time per request, and saves the full JSON response for each.
Server must be running: `fermion serve neutrino-2` on port 8000.
"""
import json
import time
import urllib.request

API = "http://127.0.0.1:8000/v1/chat/completions"
OUT_DIR = "results"

PROMPTS = [
    ("bat-and-ball",
     "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than "
     "the ball. How much does the ball cost?"),
    ("widgets",
     "If it takes 5 machines 5 minutes to make 5 widgets, how long would it "
     "take 100 machines to make 100 widgets?"),
    ("fibonacci",
     "Write a Python function fibonacci(n) that returns the nth Fibonacci "
     "number, iteratively, handling n=0."),
    ("vowels",
     "Write exactly three sentences about the moon. Each sentence must "
     "begin with a different vowel."),
]

for name, prompt in PROMPTS:
    body = json.dumps({
        "model": "neutrino-2",
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        API, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())
    except Exception as e:
        print(f"=== {name}: FAILED ({e}) ===\n")
        continue
    dt = time.perf_counter() - t0
    with open(f"{OUT_DIR}/spotcheck-{name}.json", "w") as f:
        json.dump(data, f, indent=2)
    msg = data["choices"][0]["message"]
    print(f"=== {name}  ({dt:.1f}s wall) ===")
    print(f"message keys: {sorted(msg.keys())}")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        print(f"reasoning ({len(reasoning)} chars, first 400): {reasoning[:400]}")
    print(f"content: {msg.get('content', '')[:1200]}")
    print(f"usage: {data.get('usage')}")
    print(f"finish_reason: {data['choices'][0].get('finish_reason')}")
    print()