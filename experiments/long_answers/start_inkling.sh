#!/usr/bin/env bash
set -eu
cd /tmp/long
export LD_LIBRARY_PATH="/tmp/long/app/lib:/tmp/long/app:${LD_LIBRARY_PATH:-}"
for feature in MK_GLUE MK_RELTAB MK_MOESCALE MK_PROJ MK_WOQ MK_QKV GEMV NO_MASK; do
    export "LLAMA_INKLING_${feature}=1"
done
case "${INKLING_BACKEND_SAMPLING:-1}" in
    1) sampling=(--backend-sampling) ;;
    0) sampling=() ;;
    *) echo "INKLING_BACKEND_SAMPLING must be 0 or 1" >&2; exit 2 ;;
esac
exec app/llama-server -m inkling.gguf --host 127.0.0.1 --port 8080 --alias inkling-2-mini \
    --jinja -ngl 999 -np 1 -c 10240 --fit off -b 2048 -ub 512 --reasoning-effort none \
    --temp 0 -fa on -ctk q8_0 -ctv q8_0 --ctx-checkpoints 8 --metrics "${sampling[@]}"
