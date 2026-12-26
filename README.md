# Running Fermion Research's models on an RTX 5090 — independent notes

**Date:** 2026-12-26
**Hardware:** AMD Ryzen 9 9950X3D (16c/32t) · 125 GB RAM · NVIDIA GeForce RTX 5090 32 GB · Manjaro Linux (kernel 7.3.4)
**Software:** fermion-research 0.3.37 (released 2026-12-25) · torch 2.11.0+cu128 · Python 3.12.16
**Claims referenced:** fermionresearch.com + the FermionResearch/Neutrino-2 model card on Hugging Face

## TL;DR

- **Neutrino-2** (26.4B looped-architecture reasoning model, 4.80 GB weights): **191–208 tok/s** single-stream decode on an RTX 5090 — ~2× Fermion's claimed 102.1 tok/s sustained on a fanless MacBook Air M5. The speculative-decoding draft head adds little here (191.4 tok/s off vs 193.1–207.5 on), where the M5 numbers show a 2.3× gain — speculative decoding pays off when memory bandwidth is the binding constraint. Steady-state prefill reaches 3,272 tok/s (the first run's 447 tok/s was cold-start polluted). Their published NVIDIA numbers only covered T4/L4/H100 *batched* throughput, so this is an independent 50-series single-stream data point.
- **Phonon-2.5** (ASR, CPU-only): word-perfect on the JFK test clip; marginal decode throughput ≈508× real-time → ≈7 s of CPU decode per hour of audio — consistent with their 6–20 s/hr claim on a MacBook Air M5.
- **Quality:** 4/4 spot-checks pass (reasoning traps, generated code verified by execution, constraint-following); reasoning traces exposed via the API.
- **API surface works as advertised:** streaming (TTFT 4 ms, 41 chunks), tool calling (correct schema + finish_reason), JSON mode (valid JSON with the requested keys), reasoning-effort levels genuinely scale the thinking budget (66 → 105 reasoning tokens) — every call ~0.5–1.2 s.
- **Setup was smooth:** `fermion doctor` passed every check; weights auto-downloaded with SHA-256 verification; `fermion serve` ready in ~12–14 s with 131K context auto-sized to available VRAM.

## Setup

- Clean uv venv, Python 3.12; torch from the cu128 index (RTX 50-series needs CUDA 12.8 builds).
- `fermion doctor`: all checks pass. RTX 5090 detected (compute 12.0, CUDA 12.8), 30.0 GB free VRAM.
- Context sizing per doctor: 32K context → 11.2 GB; 131K → 14.5 GB (11.3 GB with 4-bit Fermion-KV). Headroom for up to 604K tokens (BF16 cache) or 1M tokens (4-bit KV).
- Weights auto-download from Hugging Face with SHA-256 verification (4.80 GB server weights + 131 MB speculative-decoding draft head).

## Neutrino-2 on RTX 5090

`fermion bench neutrino-2` — three runs (raw logs: `results/bench-neutrino-2*.log`), all 32K ctx, BF16 GPU, native runtime:

| Run | Prefill | Decode (single stream, greedy, 84 tok) | Notes |
|---|---|---|---|
| Default — spec head on | 2,287 tok / 5.12 s = 447 tok/s | 193.1 tok/s | cold start; loaded in 33.1 s |
| `--no-spec` | 2,287 tok / 0.70 s = **3,272 tok/s** | 191.4 tok/s | warm; loaded in 7.0 s |
| `--tokens 1024` — spec on | 2,287 tok / 1.81 s = 1,265 tok/s | **207.5 tok/s** | warm; loaded in 7.4 s |

Honest observations:

- **Decode ≈ 191–208 tok/s single stream.** The 84-token samples are small — order-of-magnitude, not precision.
- **Draft-head effect is marginal on this GPU** (191 off vs 193–208 on) vs the 2.3× gain they report on M5 Air (44.4 → 102.1). Plausible: speculative decoding pays off most when memory bandwidth is the binding constraint; a 5090 is already fast enough that verification passes dominate.
- **Prefill varies run-to-run** (447 → 3,272 → 1,265 tok/s); the first run absorbed cold-start kernel work, and `--warmup` defaults to just 1 token. Steady-state prefill is far higher than the first-run number suggests.
- Model load: 33.1 s cold → ~7 s warm.
- The bench prompt ends generation at 84 tokens (greedy); `--tokens` is a budget cap (default 256 for neutrino-2), so all three runs decoded the same sample.
- The serve banner's `· off ·` = **draft head off** (bench banners disambiguate: spec-on shows "draft head (chain)", `--no-spec` shows "off") — so `serve` runs without speculation by default while `bench` enables it. Worth flagging.

Comparison against published claims:

| Metric | Fermion's claim (hardware) | This machine (RTX 5090) |
|---|---|---|
| Decode, sustained | 102.1 tok/s, 150 burst (fanless MacBook Air M5, 16 GB) | **193.1–207.5 tok/s** single stream (spec on) |
| Decode, math workload | 80.5 tok/s (MacBook Air M5) | not measured separately |
| Decode, no spec head | 44.4 tok/s (MacBook Air M5) | **191.4 tok/s** |
| CPU-only | 17.3 tok/s (MacBook Air M5) | n/a — Neutrino-2 requires a GPU on Linux |
| Batched serving | 2,073 tok/s @ batch 288 (1× H100) | not tested (single-stream) |
| Prefill | — | 447–3,272 tok/s (run-to-run variance) |
| Context | 131K tokens in 6.3 GB RAM (Fermion-KV Compact, Air) | 131K ctx auto-selected on serve; 5.1 GB VRAM kept free |
| Accuracy | 98.8% retained vs. release, 9 benchmarks | 4/4 spot-checks pass (below) |

## Serving & API

`fermion serve neutrino-2` came up in ~12–14 s (warm page cache):
`Neutrino-2 ready · Fermion-KV 4-bit (GPU) · 131K ctx · off · 8 conversations at once · 5.1 GB of GPU memory kept free`.
Studio UI at http://127.0.0.1:8000/ · `/v1/models` reports model id `neutrino-2`, context_window 131072.

API feature tests (`api-features-test.py`) — **all pass** (raw: `results/api-features-output.txt`, `results/api-features.json`):

- **Streaming:** TTFT 0.004 s, 41 SSE chunks; count-1-to-20 completed in 0.824 s total.
- **Tool calling:** correct `get_weather` call with `{"city": "Paris"}`, `finish_reason: "tool_calls"`, 0.46 s.
- **JSON mode:** valid JSON with exactly the requested keys (`{"name": "Neutrino-2", "numbers": [2, 3, 4]}`), 1.16 s.
- **Reasoning effort:** low → 66 reasoning tokens (0.47 s); high → 105 (0.7 s); both correctly answer the chickens/cows problem (7) — effort levels genuinely scale the thinking budget.

## Phonon-2.5 on CPU

- **JFK clip (11.0 s, 16 kHz mono):** word-perfect transcript, 22/22 words (only punctuation style differs). Wall time 1.225 s including process start + model load; ~7.3 cores active.
- **110 s clip (same speech ×10 via ffmpeg stream_loop):** transcribed in 1.420 s wall; all 10 repetitions correct — segmentation + stitching works with no drift; ~9.7 cores active.
- **Derived:** fixed overhead ≈1.2 s; marginal decode throughput ≈508× real-time; ≈7 s per hour of audio extrapolated.
- **Verdict:** consistent with their claim of 6–20 s per hour on a MacBook Air M5 — verified here on x86 desktop CPU. Full details: `results/phonon-results.md`.

## Quality spot-checks (Neutrino-2)

Prompts in `results/spotcheck-prompts.md`; runner script `spotcheck.py` (via the OpenAI-compatible API):

Results — **all 4 PASS**:

1. **Bat-and-ball** → ✅ "The ball costs **$0.05** (5 cents). The bat costs **$1.05**." — correct; reasoning trace exposed (98 reasoning tokens).
2. **5 machines / 5 widgets** → ✅ "5 minutes" with correct rate-based explanation (146 reasoning tokens).
3. **Fibonacci(n)** → ✅ correct iterative code with an n<0 guard; extracted and executed: fib(0..10) = [0,1,1,2,3,5,8,13,21,34,55], ValueError on n=-1 (148 reasoning tokens).
4. **Vowel constraint** → ✅ exactly three sentences starting with A / E / I (220 reasoning tokens).

Timing: first request after server start took 11.9 s (warmup); subsequent requests ran 1.1–1.7 s for 183–281 completion tokens ≈ **165–171 tok/s end-to-end** — consistent with the bench decode. The API exposes `reasoning_content` and `usage.completion_tokens_details.reasoning_tokens` — clean observability for a reasoning model.

## DX observations

- **Smooth:** doctor → bench → serve all worked first try; downloads SHA-256-verified; context auto-sized to VRAM; no manual config needed.
- **Resolved ambiguity:** serve banner `· off ·` = draft head off (bench banners disambiguate). The bench-vs-serve default inconsistency (bench spec-on, serve spec-off) is worth a docs note — or a flag to align them.
- **Production-aware flags** in `serve --help`: `--stuck-detector {enforce,observe,off}` (thinking-loop circuit breaker), `--tool-profile {graded,vendor,vendor-thinking,antiloop}`, `--api-key`, `--cors`, `--parallel`, `--session-ctx`, `--adapter`, `--max-new-ceiling`. Good enterprise-deployment signals.
- **Docs clarifications worth requesting:** `serve --device` says "cpu (default; reference path) or mps (experimental)" but neutrino-2 ran on GPU automatically; bench `--yarn-*` help references max_pos 40,960 and experimental scaling "toward factor × 40,960" while serve auto-selects 131K ctx — relationship unclear.
- **Bench warmup:** `--warmup` defaults to 1 token; first-run prefill numbers are misleading without a warmup run.

## Reproduce

`reproduce.sh` (exact commands, as run) · `spotcheck.py` (quality prompts) · `api-features-test.py` (API features) · raw outputs in `results/`.