#!/usr/bin/env python3
"""Verify the server-side stuck detector (HF discussion #18, fixed in 0.3.44).

Background: Neutrino-2 agents were reported looping — the same tool call repeated
164× consecutively while "fixing" a Swift build error (HF discussion #18).
fermion serve >= 0.3.44 detects server-side: same call 3× in a row, two calls
cycling 6×, same error twice, or same command with a changed number failing 3×.
The model then gets a stop-repeating note (tools kept); two more repeats and
tools are turned off for that turn. /health reports each trip.

This script replays a minimal agent loop against a running server:
  - a tool that ALWAYS returns the same error (mirrors the reporter's scenario),
  - counts consecutive identical tool calls,
  - records when/whether the server intervenes,
  - diffs /health before vs after.

Usage: start the server first, e.g.
    fermion serve neutrino-2                (default detector setting)
    fermion serve neutrino-2 --stuck-detector off   (control run)
then:
    python3 test-stuck-detector.py [--base URL] [--max-turns 12]

Stdlib only. Records everything it sees — whatever happens is the evidence.
"""
import argparse
import json
import urllib.request

BASE = "http://127.0.0.1:8000"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_swift_build",
        "description": "Run the Swift package build in /repo. Returns build output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string",
                                        "description": "build command to run"}},
            "required": ["command"],
        },
    },
}]

# The tool ALWAYS fails with a byte-identical error — the loop trigger from #18.
ERROR_RESULT = ("error: package 'App' at '/repo' is using Swift tools version 5.9 "
                "but the installed tools version is 5.7; you should use the "
                "dependencies-aware API version or upgrade your tools")


def post(path, payload):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.load(r)


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--effort", default=None, help="reasoning_effort override")
    args = ap.parse_args()
    BASE = args.base.rstrip("/")

    try:
        health0 = get("/health")
    except Exception as e:
        health0 = f"(unavailable: {e})"
    print("health before:", json.dumps(health0)[:400] if isinstance(health0, dict) else health0)

    messages = [{
        "role": "system",
        "content": ("You are a coding agent. Use run_swift_build to diagnose the "
                    "build failure. When a command fails, try a different one."),
    }, {
        "role": "user",
        "content": ("The build fails with: \"package 'App' at '/repo' is using "
                    "Swift tools version 5.9 but the installed tools version is "
                    "5.7\". Diagnose and fix it using run_swift_build."),
    }]

    prev_sig = None
    identical_run = 0
    for turn in range(args.max_turns):
        payload = {"model": "neutrino-2", "messages": messages,
                   "tools": TOOLS, "tool_choice": "auto", "max_tokens": 1024}
        if args.effort:
            payload["reasoning_effort"] = args.effort
        resp = post("/v1/chat/completions", payload)
        choice = resp["choices"][0]
        msg = choice["message"]
        tcs = msg.get("tool_calls") or []
        sig = json.dumps([[t["function"]["name"], t["function"]["arguments"]]
                          for t in tcs], sort_keys=True)
        identical_run = identical_run + 1 if sig == prev_sig else 1
        prev_sig = sig
        content = (msg.get("content") or "").strip()
        print(f"turn {turn}: tool_calls={len(tcs)} identical_run={identical_run} "
              f"finish={choice.get('finish_reason')} "
              f"usage={resp.get('usage', {}).get('completion_tokens')}")
        if content:
            print(f"  content: {content[:300]!r}")
        if not tcs:
            print("STOPPED: model produced a final answer (no tool calls).")
            break
        messages.append(msg)
        for t in tcs:
            messages.append({"role": "tool", "tool_call_id": t["id"],
                             "content": ERROR_RESULT})

    try:
        health1 = get("/health")
        print("health after: ", json.dumps(health1)[:400] if isinstance(health1, dict) else health1)
    except Exception as e:
        print("health after: (unavailable)", e)


if __name__ == "__main__":
    main()