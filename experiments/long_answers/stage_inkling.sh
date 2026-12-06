#!/usr/bin/env bash
# Extract the published sm_86 server layer into the CUDA 12.8 Ubuntu 24.04 pod.
set -eu
mkdir -p /tmp/long
cd /tmp/long
repo=prototux/llamacpp-inkling2mini
digest=7abd2fdc235cbb2a8bc902ae1d589f761f8344a9cc81835425570278240ecafa
token=$(curl -fsSL --retry 3 "https://ghcr.io/token?service=ghcr.io&scope=repository:$repo:pull" | python -c 'import json,sys;print(json.load(sys.stdin)["token"])')
curl -fsSL --retry 4 -H "Authorization: Bearer $token" "https://ghcr.io/v2/$repo/blobs/sha256:$digest" -o inkling-layer.tar.gz
echo "$digest  inkling-layer.tar.gz" | sha256sum -c -
tar -xzf inkling-layer.tar.gz app/
url=https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file
curl -fLsS --retry 5 -C - "$url" -o inkling.gguf
echo 'e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639  inkling.gguf' | sha256sum -c -
LD_LIBRARY_PATH="/tmp/long/app/lib:/tmp/long/app:${LD_LIBRARY_PATH:-}" app/llama-server --version
