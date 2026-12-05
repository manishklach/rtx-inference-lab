#!/usr/bin/env bash
# Use inside a pinned Inkling-capable vLLM environment. Launch only when invoked.
set -euo pipefail
model=thinkingmachines/Inkling-2-Mini
case "${1:-}" in
  baseline|dspark)
    args=(--revision "${INKLING_REVISION:?Set the exact Hugging Face commit}"
          --tensor-parallel-size 1 --max-model-len 8192 --no-enable-prefix-caching
          --reasoning-parser inkling --host 127.0.0.1)
    if [[ "$1" == dspark ]]; then
      args+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
    fi
    exec vllm serve "$model" "${args[@]}"
    ;;
  bench)
    exec vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
      --model "$model" --dataset-name speed_bench --speed-bench-dataset-subset throughput_1k \
      --speed-bench-output-len 1024 --max-concurrency "${CONCURRENCY:-16}" --num-prompts 64 \
      --seed 0 --percentile-metrics ttft,itl --metric-percentiles 50,99 \
      --save-result --result-dir "${RESULT_DIR:?Choose a directory for this run}"
    ;;
  *) echo "Usage: bash inkling.sh baseline|dspark|bench" >&2; exit 2 ;;
esac
