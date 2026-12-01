#!/usr/bin/env bash
# Launch a code model behind vLLM's OpenAI-compatible API.
#
#   ./serve.sh nemotron   Nemotron 3 Ultra (NVFP4: 4x B200/GB200 or 8x H100;
#                         BF16: 8x B200/H200 or 16x H100)
#   ./serve.sh gemma      Gemma 4 31B IT (1x 80GB GPU, or TP=2 on 2x A100/H100)
#
# MODEL, TP and PORT can be overridden from the environment.
set -euo pipefail

PRESET="${1:-nemotron}"
PORT="${PORT:-8000}"

case "$PRESET" in
  nemotron)
    MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4}"
    exec vllm serve "$MODEL" \
      --served-model-name nemotron-3-ultra \
      --trust-remote-code \
      --tensor-parallel-size "${TP:-8}" \
      --kv-cache-dtype fp8 \
      --max-num-seqs 16 \
      --reasoning-parser nemotron_v3 \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_coder \
      --port "$PORT"
    ;;
  gemma)
    MODEL="${MODEL:-google/gemma-4-31B-it}"
    exec vllm serve "$MODEL" \
      --served-model-name gemma-4-31b \
      --tensor-parallel-size "${TP:-1}" \
      --max-model-len "${MAX_LEN:-32768}" \
      --reasoning-parser gemma4 \
      --enable-auto-tool-choice \
      --tool-call-parser gemma4 \
      --port "$PORT"
    ;;
  *)
    echo "usage: $0 [nemotron|gemma]" >&2
    exit 1
    ;;
esac
