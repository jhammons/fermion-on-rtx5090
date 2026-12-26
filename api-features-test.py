#!/usr/bin/env python3
"""Feature tests against the fermion serve OpenAI-compatible API (127.0.0.1:8000).

Tests: streaming (time-to-first-chunk), tool calling, JSON output mode,
and reasoning-effort levels (low vs high) on a verifiable math problem.
Run from the repo root with the server up.
"""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8000/v1"
RESULTS = {}


def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req)


# 1. Streaming — time to first chunk, chunk count, assembled text
t0 = time.perf_counter()
ttft = None
chunks = 0
text = ""
resp = post("/chat/completions", {
    "model": "neutrino-2",
    "messages": [{"role": "user", "content": "Count from 1 to 20, one number per line."}],
    "stream": True,
    "max_tokens": 300,
    "reasoning_effort": "none",
})
for raw in resp:
    line = raw.decode("utf-8", "replace").strip()
    if not line.startswith("data:"):
        continue
    data = line[5:].strip()
    if data == "[DONE]":
        break
    chunks += 1
    if ttft is None:
        ttft = time.perf_counter() - t0
    try:
        j = json.loads(data)
        delta = j["choices"][0].get("delta", {})
        text += delta.get("content") or ""
    except Exception:
        pass
RESULTS["streaming"] = {
    "ttft_s": round(ttft, 3),
    "chunks": chunks,
    "total_s": round(time.perf_counter() - t0, 3),
    "text_preview": text[:80],
}
print("streaming:", RESULTS["streaming"])

# 2. Tool calling — expect a get_weather call with city=Paris
tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}}]
t0 = time.perf_counter()
j = json.loads(post("/chat/completions", {
    "model": "neutrino-2",
    "messages": [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}],
    "tools": tools,
    "tool_choice": "auto",
    "max_tokens": 400,
}).read())
RESULTS["tools"] = {
    "tool_calls": j["choices"][0]["message"].get("tool_calls"),
    "finish": j["choices"][0].get("finish_reason"),
    "s": round(time.perf_counter() - t0, 2),
}
print("tools:", json.dumps(RESULTS["tools"])[:400])

# 3. JSON output mode — expect a valid JSON object with the requested keys
t0 = time.perf_counter()
j = json.loads(post("/chat/completions", {
    "model": "neutrino-2",
    "messages": [{
        "role": "user",
        "content": "Return ONLY a JSON object with keys 'name' (a string) and 'numbers' (a list of three integers).",
    }],
    "response_format": {"type": "json_object"},
    "max_tokens": 300,
}).read())
content = j["choices"][0]["message"]["content"]
parsed, ok = None, False
try:
    parsed = json.loads(content)
    ok = isinstance(parsed, dict) and "name" in parsed and "numbers" in parsed
except Exception:
    pass
RESULTS["json_mode"] = {
    "valid_json_with_keys": ok,
    "content": content[:200],
    "s": round(time.perf_counter() - t0, 2),
}
print("json_mode:", RESULTS["json_mode"])

# 4. Reasoning effort — chickens/cows: 15 heads, 44 legs → 7 cows (verifiable)
q = ("A farmer has chickens and cows, 15 heads and 44 legs in total. "
     "How many cows does the farmer have? Give the answer as a number.")
effort = {}
for level in ("low", "high"):
    t0 = time.perf_counter()
    j = json.loads(post("/chat/completions", {
        "model": "neutrino-2",
        "messages": [{"role": "user", "content": q}],
        "reasoning_effort": level,
        "max_tokens": 4000,
    }).read())
    u = j.get("usage", {}) or {}
    details = u.get("completion_tokens_details") or {}
    effort[level] = {
        "reasoning_tokens": details.get("reasoning_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "s": round(time.perf_counter() - t0, 2),
        "answer_tail": (j["choices"][0]["message"]["content"] or "")[-80:],
    }
RESULTS["effort"] = effort
print("effort:", json.dumps(effort))

with open("results/api-features.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)
print("\nsaved results/api-features.json")