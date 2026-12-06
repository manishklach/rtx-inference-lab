# Replaying and serving the RTX lab

## Recalculate a published result on CPU

From this checkout on Python 3.10 or later, install the package and replay the four v0.11 pairs. The wheel includes the eight trials and their reference. The installed command also works outside the checkout, offline, without CUDA or model weights.

~~~sh
python -m pip install .
rtx-lab replay
~~~

The JSON includes median final-1K rates, time to first token (TTFT), p99 inter-token gap and each pair. The archived result is 242.0 versus 646.4 tok/s, four exact pairs and one joint pass. A joint pass requires all IDs and decoded text to match the release answer, more than 300 final-1K client tok/s, and both latency measures at or below the paired control.

## Reproduce on a GPU

On a Linux x86-64 RTX 3090 worker with the Runpod image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, run the following command from the checkout.

~~~sh
bash scripts/reproduce-3090.sh --output runs/v011
~~~

The script applies the [measured Linux package versions](../constraints/rtx3090-http.txt), installs the ABI-matched FlashAttention wheel and package, starts a loopback server, runs four paired requests per policy, saves traces and shuts down its server. Initial setup needs internet access for packages and the pinned Qwen3-0.6B checkpoint. On a prepared machine use `rtx-lab reproduce-gpu --output runs/fresh`. Use a new output directory each time. Local HTTP, remote HTTP and the archived SSH client have different delivery paths.

## Serve chat completions

On the GPU host, start `.venv/bin/rtx-lab serve --port 8000`. The default bind address is loopback. On a remote client, forward the port with `ssh -N -L 8000:127.0.0.1:8000 -p "$PORT" root@"$HOST"`. The unauthenticated endpoint supports model discovery, text chat messages, greedy decoding, streaming SSE and non-streaming chat completions. Requests share one serial GPU worker. Supported fields include model, messages, max_tokens, temperature=0, stream and stream_options.include_usage. Unsupported options receive a validation error.

~~~python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
for chunk in client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Explain how a railway timetable handles midnight."}],
    max_tokens=128, temperature=0, stream=True,
):
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
~~~

The optional `--enable-suffix` flag exposes a second model ID, `Qwen/Qwen3-0.6B-suffix`. It starts drafting at output token 6,800. The scalar model remains available in the same process.

## Measure the remote HTTP path

Start the server with suffix enabled. Install the CPU package on the client and run against the forwarded address.

~~~sh
rtx-lab benchmark --url http://127.0.0.1:8000 --workload v011 --output runs/remote-v011
rtx-lab benchmark --url http://127.0.0.1:8000 --workload diverse --pairs 32 --hourly-rate 0.22 --output runs/remote-diverse
~~~

The diverse campaign rotates four authored tasks covering a parser, a railway planner, an archive story and an optics essay. Each gets eight pairs in a 32-pair campaign, with treatment order reversed on alternate appearances. Correctness checks hashes of every output ID and UTF-8 text plus the finish reason against the independent v0.12 natural scalar traces. The four reference fingerprints link to their source files. Run `rtx-lab analyze --results runs/remote-diverse` to re-score the saved HTTP traces offline. The benchmark client requests token IDs and saves each response's IDs, text, relative arrival times, finish reason, usage and worker window as gzipped JSON. A role-only opening chunk is excluded from TTFT. Ordinary API clients receive standard text deltas.

A request qualifies if its output is exact, client TTFT is at most 635 ms and client p99 gap is below 54 ms. Qualified requests per timed compute dollar uses each arm's summed HTTP durations at the supplied hourly rate. The report also records campaign wall time. Model download, setup, idle lease time, storage and client costs are outside this estimate.

Record board power on the GPU host during the runs.

~~~sh
TZ=UTC nvidia-smi --query-gpu=timestamp,power.draw --format=csv,noheader,nounits --loop-ms=200 > power.csv
~~~

Copy the readings to the client and run `rtx-lab energy --power power.csv --results runs/remote-diverse`. The command integrates watts over each server decode window using interpolated endpoints and reports joules, kWh, average board watts and joules per generated token. Host and facility energy require separate instruments.
## Public issue workload

The independent implementation check uses 32 public SWE-bench Lite test-set problem statements. It selects entries from Matplotlib, SymPy and scikit-learn with at most 4,000 characters, sorts by the SHA-256 of the instance ID and takes the first 32. Each request asks for a diagnosis and a regression test, up to 256 generated tokens. Only the issue description enters the prompt. There is no repository checkout, generated patch execution or SWE-bench resolution score. [Dataset card](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite)

From the CPU client, prepare the pinned inputs and collect scalar HTTP traces.

~~~sh
python -m pip install '.[issues]'
python -m rtx_lab.issues prepare --output prompts.json
python -m rtx_lab.issues bench --prompts prompts.json --url http://127.0.0.1:8000 --hourly-rate 0.22 --output runs/issues
~~~

The reference command runs on the GPU in the serving environment. Give it the same prompts.json and return reference.gz to the CPU client for analysis.

~~~sh
python -m rtx_lab.issues reference --prompts prompts.json --output reference.gz
python -m rtx_lab.issues analyze --results runs/issues --reference reference.gz
~~~

The reference uses Hugging Face Transformers greedy generation with BF16 weights and SDPA on the same checkpoint. Exactness requires all generated IDs, decoded UTF-8 text and finish reason to match. First differing positions are one-based. The public-issue qualification denominator uses the entire timed issue campaign at the specified hourly rate.
