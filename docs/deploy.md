# Deploy and benchmark RTX inference lab

This guide runs a Python client on your machine and an inference worker on one rented Linux GPU. The client starts a fresh worker over SSH for each trial, waits for model warmup, submits token IDs, and saves generated IDs and timestamps locally. Use the RTX path for our decoder and the MI300X path for AMD vLLM. The interface delivered by this repository is a benchmark client and worker. An application that needs an always-on HTTP endpoint would need a serving layer.

## 1. Prepare the client

The examples use Bash on Linux, macOS or WSL, Python 3.11+, Git, OpenSSH and NumPy. Run the following on the machine whose network delivery you want to measure. Choose the branch containing the concurrency runner and both GPU paths. Record its exact commit to reproduce the same code later.

~~~bash
git clone --branch codex/3090-concurrency https://github.com/manishklach/rtx-inference-lab.git
cd rtx-inference-lab
python3 -m venv .venv-client
source .venv-client/bin/activate
python -m pip install numpy
git rev-parse HEAD
python -m unittest discover -s tests -p test_prefix_wire.py
python experiments/comparison/smoke.py
~~~

## 2. Create one GPU pod

In the Runpod console, select **Pods**, choose one GPU from the table, and set the image. Use a pod with a public IP and expose **22/TCP** for direct SSH and port forwarding. Register your SSH public key. Record the pod ID, region, hourly rate, image tag and eventual IP/port. Each trial uses one GPU. The observed setups used 100 GB of container disk for RTX and 70 GB for MI300X.

| GPU | Image | Worker |
|---|---|---|
| RTX 3090, 24 GB | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` | Our Qwen3 decoder with FlashAttention |
| AMD Instinct MI300X, 192 GB | `rocm/vllm:rocm7.0.0_vllm_0.11.1_20251103` | vLLM included in the ROCm image |

The RTX image provides SSH startup. For the AMD image, use a template that runs an SSH daemon, or override the container entrypoint with `/bin/bash -c` and supply the script below as its **single command argument**. Set `PUBLIC_KEY` to your SSH **public** key in the pod environment. This is the startup used for the MI300X benchmark.

~~~bash
set -eu
if ! command -v sshd >/dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server
fi
mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh
printf '%s\n' "$PUBLIC_KEY" > /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A
exec /usr/sbin/sshd -D -e
~~~

On the **client**, set these values from the pod's Direct SSH connection details. Confirm the host key on first connect. Keep this shell open for the upload and benchmark commands.

~~~bash
HOST=root@YOUR_POD_IP
PORT=YOUR_MAPPED_SSH_PORT
KEY="$HOME/.ssh/id_ed25519"
KNOWN_HOSTS="$HOME/.ssh/known_hosts"
conn=(--host "$HOST" --port "$PORT" --key "$KEY" --known-hosts "$KNOWN_HOSTS")
ssh -p "$PORT" -i "$KEY" "$HOST"
~~~

## 3. Prepare the selected worker

Run **one** of the following blocks **inside the GPU pod**. The paths match those used by the SSH client.

### RTX 3090

~~~bash
set -e
nvidia-smi --query-gpu=name,driver_version,power.limit,memory.total --format=csv
mkdir -p /tmp/final
python -m venv --system-site-packages /tmp/final/.venv
PY=/tmp/final/.venv/bin/python
"$PY" -m pip install 'transformers==4.57.6' 'tokenizers==0.22.2'
"$PY" -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
"$PY" -c 'import torch, flash_attn; print(torch.__version__, torch.cuda.get_device_name(0), flash_attn.__version__); print(torch.zeros(1, device="cuda"))'
~~~

The wheel targets Linux x86-64, Python 3.12, CUDA 12 and Torch 2.8 with the C++11 ABI. The recorded stack used Torch 2.8.0+cu128 and FlashAttention 2.8.3. A successful one-element allocation verifies that the worker can actually use the GPU.

### MI300X

~~~bash
set -e
mkdir -p /tmp/final /tmp/vllm-venv/bin
ln -sf "$(command -v python)" /tmp/vllm-venv/bin/python
PY=/tmp/vllm-venv/bin/python
"$PY" -c 'import torch,vllm; print(vllm.__version__,torch.version.hip,torch.cuda.get_device_properties(0)); print(torch.zeros(1,device="cuda"))'
/opt/rocm/bin/rocm-smi --showproductname
~~~

The recorded pod exposed a gfx942 device with about 192 GiB and ROCm 7.0. PyTorch also uses the `cuda` device spelling on ROCm. A virtualized MI300X can return an empty marketing name; the device properties and Runpod GPU assignment identify the hardware.

### Both GPU paths: download the pinned checkpoint

In the same **pod shell**, with `PY` set by the block above:

~~~bash
HF_HUB_DISABLE_XET=1 "$PY" - <<'PYTHON'
from huggingface_hub import snapshot_download
print(snapshot_download(
    "Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
))
PYTHON
exit
~~~

Use the same remote account for downloading and running. Timed prefix trials open the local Hugging Face snapshot in offline mode.

## 4. Upload this checkout and run a trial

Back on the **client**, from the repository root:

~~~bash
scp -P "$PORT" -i "$KEY" \
  rtx_benchmark.py prefix_cache.py qwen_compact.py qwen_kernels.py \
  experiments/comparison/peak_vram.py experiments/v02/wire.py \
  experiments/v03/burst_policy.py "$HOST:/tmp/"
scp -P "$PORT" -i "$KEY" experiments/comparison/worker.py "$HOST:/tmp/comparison_worker.py"
OUT="results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"
~~~

**RTX smoke run.** This warms the engine, primes the shared prefix, sends a 100-request burst and uses the v0.7 prefix codec with raw SSH terminal return.

~~~bash
python experiments/v02/wire.py "${conn[@]}" \
  --prefix-trial warm-on --comparison-warmup --lanes 4 --group 4 \
  --bucket-step 8 --policies wave-prefix --interactive-return --out "$OUT/smoke"
~~~

For the six-block RTX comparison against the original cache-on and cache-off controls, or the four-block concurrency sweep, run the corresponding command:

~~~bash
python experiments/v07/confirm.py "${conn[@]}" --candidate wave-prefix \
  --interactive-return --out "$OUT/confirmation"
python experiments/concurrency/run.py "${conn[@]}" --blocks 4 --out "$OUT/scaling"
~~~

**MI300X.** Run the primed vLLM workload with literal or prefix uploads and pipe or raw PTY returns. Each block covers all four combinations. Use a separate output directory if you want a one-block smoke run first.

~~~bash
python experiments/mi300x/transport.py "${conn[@]}" --blocks 4 --out "$OUT/amd"
~~~

## 5. Verify traces and end billing

Run the report for the experiment you chose. Report mode reads client-side files and does not require a GPU. Keep the entire output directory, including the per-request traces, and the recorded commit.

~~~bash
python experiments/v07/confirm.py --report --candidate wave-prefix \
  --interactive-return --out "$OUT/confirmation"
python experiments/concurrency/run.py --report --blocks 4 --out "$OUT/scaling"
python experiments/mi300x/transport.py --report --blocks 4 --out "$OUT/amd"
~~~

The full RTX confirmation produces 18 trace files, each four-block sweep produces 16, and the RTX smoke run produces one. In the Runpod console select the **same pod ID** and choose **Terminate**. Verify the pod disappears. Model download and graph capture are outside the client timer. Remote-client gaps depend on your network and SSH setup. Worker and client measurements have separate clock origins.

## Common deployment problems

| Symptom | What to check |
|---|---|
| SSH connects, but the benchmark cannot open upload lanes | Use the mapped direct TCP port. The client opens multiple authenticated SSH forwarding connections. Verify TCP forwarding is enabled in the worker sshd configuration. |
| CUDA wheel import or GPU allocation fails | Check the RTX image tag, Python version, PyTorch version and wheel ABI. Run the allocation check in the exact interpreter under /tmp/final/.venv. |
| Checkpoint unavailable in offline mode | Run the pinned snapshot download as the same account and inspect its printed path before restarting the client. |
| Worker exits before READY in PTY mode | On the pod inspect /tmp/wire-pty.log. Check model files, GPU availability and installed packages. |
| A run is interrupted | Keep completed JSON files. Confirm the failed worker exited and released the GPU before resuming the runner with the same output path and pod. Start a new directory for a different pod or configuration. |

[RTX confirmation and methodology](../experiments/v07/README.md) · [AMD vLLM measurements](../experiments/mi300x/README.md) · [Earlier reference experiments](reproduce.md)
