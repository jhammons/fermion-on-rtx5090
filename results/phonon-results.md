# Phonon-2.5 CPU benchmark — 2026-12-26

Model: phonon-2.5 (25 languages, ~156 MB), HF profile 'five-value-25'
Backend: CPU decode (Linux x86_64) on AMD Ryzen 9 9950X3D (16c/32t), Manjaro Linux
Env: Python 3.12.16 venv, fermion-research 0.3.37
Integrity: download SHA-256-verified against pinned hash (49da2dbe8301…), unpacked to
~/.cache/fermion/speech/FermionResearch__Phonon-2.5/model_phonon25_f25x1_48k_int6

## Test 1 — JFK clip (11.0 s, 16 kHz mono FLAC; OpenAI whisper test suite)
- Transcript: "And so, my fellow Americans, ask not what your country can do for you,
  ask what you can do for your country."
- Ground truth: "And so, my fellow Americans: ask not what your country can do for you —
  ask what you can do for your country."
- Word accuracy: 22/22 words (100%). Only punctuation style differs (commas vs colon/dash).
- Wall time: 1.225 s total (process start + model load + decode); 734% CPU (≈7.3 cores)

## Test 2 — 110 s clip (same speech repeated 10×, ffmpeg stream_loop → audio/jfk-long.wav)
- All 10 repetitions transcribed correctly — segmentation + stitching works, no drift.
- Wall time: 1.420 s total; 966% CPU (≈9.7 cores); 12.03 s user CPU

## Derived numbers
- Fixed overhead (start + model load): ≈1.2 s
- Marginal decode throughput: (110−11) s audio / (1.420−1.225) s wall ≈ **508× real-time**
- End-to-end RTF on Test 2: 110 / 1.420 ≈ 77× real-time
- Extrapolated 1 hr audio: ≈7 s decode — **consistent with their claim of 6–20 s/hr on a
  MacBook Air M5**, here verified on an x86 desktop CPU. (Caveat: delta method assumes
  fixed overhead; per-chunk overhead may scale slightly with length.)

## Observations
- CPU usage scales with audio length (7.3 → 9.7 cores) but does not saturate all 16
  physical cores; docs say threads = one per physical core, max 16, auto-detected.
- Unauthenticated HF download warning (no HF_TOKEN set) — cosmetic.
- First run compiles the runtime; later runs use the cached compile.