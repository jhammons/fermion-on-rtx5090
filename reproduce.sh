#!/usr/bin/env bash
# Reproduction steps for the Fermion Research benchmark notes.
# Environment: Manjaro Linux x86_64, NVIDIA RTX 5090 32GB, AMD Ryzen 9 9950X3D, 125 GB RAM.
# As run on 2026-12-26. Adjust the torch index for your GPU generation (see docs).
set -euo pipefail

# 1. Environment (uv-managed Python 3.12 venv)
uv venv --python 3.12 .venv
source .venv/bin/activate

# 2. PyTorch with CUDA 12.8 (required for RTX 50-series / compute 12.0)
uv pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. The package under test (0.3.37, released 2026-12-25)
uv pip install fermion-research

# 4. Sanity check — machine, runtime, weights, ports
fermion doctor

# 5. Neutrino-2 benchmark (downloads 4.80 GB weights + 131 MB draft head on first run)
fermion bench neutrino-2

# 6. Phonon speech recognition on CPU (no GPU needed)
#    Test clip: 11 s JFK speech, 16 kHz mono (OpenAI whisper test suite, MIT)
mkdir -p audio
curl -L -o audio/jfk.flac https://github.com/openai/whisper/raw/main/tests/jfk.flac
fermion transcribe phonon-2.5 audio/jfk.flac

#    Longer clip (110 s = 10x repetition) to measure steady-state throughput:
ffmpeg -stream_loop 9 -i audio/jfk.flac -ar 16000 -ac 1 audio/jfk-long.wav
fermion transcribe phonon-2.5 audio/jfk-long.wav