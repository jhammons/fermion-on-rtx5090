# Running Fermion Research's models on an RTX 5090 — independent notes

**Date:** 2026-12-30 — revised; the first version of these notes covered fermion-research 0.3.37. Everything below was re-run on 0.3.46, plus two reported bug fixes verified and the bundled Collider CLI tested.
**Hardware:** AMD Ryzen 9 9950X3D (16c/32t) · 125 GB RAM · NVIDIA GeForce RTX 5090 32 GB · Manjaro Linux (kernel 7.3.4)
**Software:** fermion-research 0.3.46 · native CUDA runtime (no PyTorch needed for Neutrino-2) · torch 2.16.0+cpu (Phonon only) · Python 3.12.16
**Claims referenced:** fermionresearch.com, docs/collider hardware table, and the FermionResearch/Neutrino-2 model card on Hugging Face

## TL;DR

- **Neutrino-2** (26.4B looped-architecture reasoning model, 4.80 GB weights): **270.3 tok/s** single-stream decode on an RTX 5090 (draft head on) — ~2.6× Fermion's claimed 102.1 tok/s sustained on a fanless MacBook Air M5, and above their top published CUDA chat figure (205 tok/s, H100). Without the draft head: 222.0 tok/s.
- **The draft head's value moved with the runtime.** On 0.3.46 it adds +22% decode (222.0 → 270.3) but makes prefill ~4× slower (4,725 → 1,184 tok/s). On 0.3.37 the head effect was marginal (191.4 off vs 193.1 on). Net win depends on the prompt/output ratio — and the runtime is changing fast enough that any published analysis lags it.
- **Three more backends work on this box:** Vulkan (opt-in) decodes at 91.3 tok/s; the zero-PyTorch CPU backend at 12.2 tok/s — below their claimed 17.3 tok/s on an M5 Air (the M5 has far higher memory bandwidth), but useful where no CUDA GPU exists.
- **Phonon-2.5** (ASR, CPU-only): word-perfect on the JFK test clip; steady-state 1.027 s — faster than 0.3.37 (1.225 s).
- **Quality + API surface:** 4/4 spot-checks pass; streaming, tool calling, JSON mode, and reasoning-effort scaling all work as advertised; reasoning traces are exposed cleanly.
- **Two reported bug fixes verified:** the server-side stuck detector cuts an endless tool-call loop from 7 turns to 3 (HF discussion #18); `FERMION_MODEL_DIR` now actually directs where weights download (HF discussion #28).
- **Collider** (the bundled agent CLI): one-shot mode works as documented — auto-spawns the server, answers, cleans up after itself.
- **The ship cadence is real:** same GPU, 193.1 → 270.3 tok/s decode between 0.3.37 and 0.3.46 (+40% in three days).

## Setup

- `uv venv` with Python 3.12; `pip install fermion-research` (0.3.46). The Neutrino-2 GPU path uses a prebuilt native runtime — no PyTorch install needed (since 0.3.39). Phonon needs the speech extra: `pip install "fermion-research[speech]" --extra-index-url https://download.pytorch.org/whl/cpu`.
- `fermion doctor`: all checks pass, including the newer ones — `neutrino2_cpu` (x86 AVX512-VNNI+BF16 kernel, SHA-256-verified) and `neutrino2_vulkan` (Vulkan 1.4.357, opt-in backend).
- Weights auto-download from Hugging Face with SHA-256 verification (4.80 GB server weights + 130 MB draft head) and cache in `~/.fermion/models`.
- Context auto-sizes to free VRAM: 32K → ~11 GB; 131K → ~14.5 GB (11.3 GB with 4-bit Fermion-KV). This box has room for ~604K tokens (BF16 cache) or ~1M (4-bit KV).

## Neutrino-2 on RTX 5090

`fermion bench neutrino-2` on 0.3.46 — four backend configurations (raw logs: `results/bench-0.3.46*.log`), 32K ctx:

| Backend | Prefill | Decode (single stream, greedy) | Load |
|---|---|---|---|
| CUDA, draft head on (default) | 1,184 tok/s | **270.3 tok/s** | 5.9 s |
| CUDA, `--no-spec` | **4,725 tok/s** | 222.0 tok/s | 3.2 s |
| Vulkan (FP16, opt-in) | 2,186 tok/s | 91.3 tok/s | 25.2 s |
| CPU (`--backend cpu`, zero-PyTorch SIMD) | 53 tok/s | 12.2 tok/s | 2.4 s |

Honest observations:

- **Decode 270.3 tok/s single stream** exceeds every CUDA number Fermion publishes for chat (47–205 tok/s range, topped by H100 @ 205). Sample sizes are 65–99 tokens per run — order-of-magnitude, not precision.
- **Draft head:** +22% decode here, but ~4× prefill cost. On 0.3.37 the same comparison was 191.4 (off) vs 193.1 (on) — marginal. The head's economics are workload-dependent, and they changed within one runtime release.
- **CPU backend** (12.2 tok/s on a 16-core desktop) lands below their claimed 17.3 tok/s on an M5 Air — M5 memory bandwidth is simply higher. The value is "no GPU required," not "fast."
- **Vulkan** works on NVIDIA but is slower than CUDA (91.3 vs 222–270) and takes 25.2 s to load (first-run compile). Its real audience is AMD/Intel GPUs.
- **Prefill varies run-to-run** (`--warmup` defaults to 1 token); 0.3.37 showed 447 → 3,272 tok/s cold-vs-warm on identical prompts. Treat single prefill numbers with caution.
- The bench-vs-serve draft-head default inconsistency from 0.3.37 (bench spec-on, serve spec-off) is still worth a docs note.

Comparison against published claims:

| Metric | Fermion's claim (hardware) | This machine (RTX 5090, 0.3.46) |
|---|---|---|
| Decode, sustained | 102.1 tok/s, 150 burst (fanless MacBook Air M5, 16 GB) | **270.3 tok/s** single stream (head on) |
| Decode, no spec head | 44.4 tok/s (MacBook Air M5) | **222.0 tok/s** |
| CUDA chat range | 47–205 tok/s single stream (L4→H100) | **270.3 tok/s** — above top claim |
| CPU-only | 17.3 tok/s (MacBook Air M5) | **12.2 tok/s** (desktop x86, 16 threads) |
| Batched serving | 2,073 tok/s @ batch 288 (1× H100) | not tested (single-stream) |
| Context | 131K tokens in 6.3 GB RAM (Fermion-KV Compact, Air) | 131K ctx auto-selected on serve; ~5 GB VRAM kept free |
| Accuracy | 98.8% retained vs. release, 9 benchmarks | 4/4 spot-checks pass (below) |

## Serving & API

`fermion serve neutrino-2` comes up ready in seconds with weights cached; `/health` reports version 0.3.46, backend `cuda`, ~15 GB GPU memory in use. Studio UI at http://127.0.0.1:8000/ · `/v1/models` reports model id `neutrino-2`, context_window 131072.

API feature tests (`api-features-test.py`) — **all pass** on 0.3.46 (raw: `results/api-features.json`):

- **Streaming:** TTFT 0.004 s, 41 SSE chunks; count-1-to-20 completed in 0.121 s total.
- **Tool calling:** correct `get_weather` call with `{"city": "Paris"}`, `finish_reason: "tool_calls"`, 0.2 s.
- **JSON mode:** valid JSON with exactly the requested keys (`{"name": "Neutrino-2", "numbers": [2, 2, 2]}`), 0.65 s.
- **Reasoning effort:** low → 76 reasoning tokens; high → 102; both correctly answer the chickens/cows problem (7) — effort levels genuinely scale the thinking budget.

## Stuck detector — verified fix for HF discussion #18

Discussion #18 reports an agent looping the same tool call 164 times. The owner's fix (0.3.44): `fermion serve` breaks loops server-side. Verified with `test-stuck-detector.py` against a tool that always returns the same byte-identical error:

- **`--stuck-detector enforce` (default):** the model called the erroring tool on turns 0–2; on turn 3 the server cut it off (no tool calls, `finish_reason: stop`) and the model produced the correct final diagnosis. Loop ended after 3 tool turns.
- **`--stuck-detector off` (control):** the same loop ran **7 consecutive identical tool calls** before the model stopped on its own.

The detector cut the identical-call run ~57% (7 → 3) — and both runs reached the correct answer. Flags: `--stuck-repeat` (default 3, in a row for Neutrino-2), `--stuck-alt` (A-B-A-B alternation, default 6), `--stuck-error` (default 2), `--stuck-whitelist` for poll/wait tools. `/health` reports trips (the trip-report field was truncated in my captured logs — worth a fuller JSON surface).

## FERMION_MODEL_DIR — verified fix for HF discussion #28

Discussion #28 reports v0.3.43 ignoring `FERMION_MODEL_DIR` / `FERMION_CACHE_DIR` / `HF_HOME` (downloads always landed in `~/.fermion/models`). The owner's fix (0.3.44): the variable now sets where weights and draft heads download. Verified:

- Moved `~/.fermion/models` aside, set `FERMION_MODEL_DIR=/home/jch/fermion-test-models`, ran `fermion run neutrino-2 "What is 17 * 23?"`.
- The fresh 4.8 GB server weights + 130 MB draft head downloaded **into the specified directory**, and the model answered **391** — matching the owner's example. Fix confirmed on 0.3.46.

## Collider (bundled agent CLI)

`collider` ships inside `fermion-research` (Apache-2.0, zero third-party deps). One-shot test:

- `collider "What is 17 * 23?"` → **391** in 1.1 s. Telemetry: 126 out / 112 in tokens (87% cached via prefix warming), TTFT 0.11 s, 111.6 tok/s, 1 tool step, exit 0.
- It auto-spawned `fermion serve neutrino-2` (~15 GB VRAM) when no server was running and cleaned it up on exit (back to 36 MiB) — the documented promise, kept.
- Feature surface (from `--help`): one-shot ≤12 tool steps, `collider chat`, `--base-url`/`--model`/`--no-autostart`, `--api-key`, `--all-tools` (17 workspace tools), `--tool-module`, `--mcp-config`, saved sessions, hooks, `--sandbox {none,docker,bwrap}`, `collider doctor`.

## Phonon-2.5 on CPU

- **JFK clip (11.0 s, 16 kHz mono):** word-perfect transcript, 22/22 words, on both 0.3.37 and 0.3.46. Steady-state wall time **1.027 s** on 0.3.46 (vs 1.225 s on 0.3.37); ~6.5 cores active.
- **110 s clip** (same speech ×10 via ffmpeg): transcribed in 1.420 s on 0.3.37; all 10 repetitions correct — segmentation + stitching works with no drift. (Long-clip test was run on 0.3.37; the JFK accuracy check was re-confirmed on 0.3.46.)
- **Derived:** marginal decode throughput ≈508× real-time; ≈7 s of CPU per hour of audio — consistent with their 6–20 s/hr claim on a MacBook Air M5.
- Full details: `results/phonon-results.md`.

## Quality spot-checks (Neutrino-2)

Prompts in `results/spotcheck-prompts.md`; runner script `spotcheck.py` (via the OpenAI-compatible API). On 0.3.46 — **all 4 PASS**:

1. **Bat-and-ball** → ✅ ball costs $0.05, bat $1.05 (152 reasoning tokens).
2. **5 machines / 5 widgets** → ✅ "5 minutes" with correct rate explanation (138 reasoning tokens).
3. **Fibonacci(n)** → ✅ correct iterative code with an n<0 guard; executed: fib(0..10) = [0,1,1,2,3,5,8,13,21,34,55], ValueError on n=-1 (97 reasoning tokens).
4. **Vowel constraint** → ✅ exactly three sentences starting A / E / I (305 reasoning tokens).

The API exposes `reasoning_content` and `usage.completion_tokens_details.reasoning_tokens` — clean observability for a reasoning model.

## DX observations

- **Smooth throughout:** doctor → bench → serve → API all worked first try across two versions; downloads SHA-256-verified; context auto-sized to VRAM; no manual config.
- **The cadence is the story:** 193.1 → 270.3 tok/s decode on identical hardware between 0.3.37 (Dec 25) and 0.3.46 (Dec 29). Their published numbers (model card, docs) lag the runtime — the 205 tok/s "top" CUDA claim was already exceeded by the time I measured 270.
- **Spec-head defaults differ between bench and serve** (bench on, serve off) — worth aligning or documenting.
- **Docs clarifications worth requesting:** `serve --device` says "cpu (default; reference path) or mps (experimental)" but Neutrino-2 runs on GPU automatically; bench `--yarn-*` help references max_pos 40,960 while serve auto-selects 131K ctx.
- **`--warmup` defaults to 1 token** — first-run prefill numbers are misleading without a warmup run.
- **Production-aware flags** in `serve --help`: `--stuck-detector`, `--tool-profile`, `--api-key`, `--cors`, `--parallel`, `--session-ctx`, `--adapter`, `--max-new-ceiling`. Good enterprise-deployment signals — and the stuck detector verifiably works.
- **Serve startup can silently stall for minutes:** with an incomplete weights cache, `serve` begins a 4.8 GB re-download with one log line and no progress display, and anything waiting on the server (Collider auto-spawn, health-polling loops) hangs indefinitely. `fermion doctor` surfaces the cause in seconds — worth a troubleshooting-doc pointer and/or a startup progress indicator. (Hit this three times during testing before spotting it.)

## Reproduce

`reproduce.sh` (exact commands, as run) · `spotcheck.py` (quality prompts) · `api-features-test.py` (API features) · `test-stuck-detector.py` (loop-breaker verification) · raw outputs in `results/`.