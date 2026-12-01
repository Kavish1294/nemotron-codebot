#!/usr/bin/env bash
# Launch Nemotron 3 Ultra behind vLLM's OpenAI-compatible API.
# Run this on a Linux GPU box: NVFP4 needs 4x B200/GB200 or 8x H100;
# BF16 needs 8x B200/H200 or 16x H100.
set -euo pipefail

MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4}"
TP="${TP:-8}"
PORT="${PORT:-8000}"

vllm serve "$MODEL" \
  --served-model-name nemotron-3-ultra \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --kv-cache-dtype fp8 \
  --max-num-seqs 16 \
  --port "$PORT"
