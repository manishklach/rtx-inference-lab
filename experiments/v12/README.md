# v0.12.0 generalization test

## Results on one RTX 3090

The unit of comparison is one matched prompt pair. Rates and latencies in the tables are medians of the two arms across two paired blocks. Joint passes are scored within each pair. A direct numerical comparison of the two median latencies can hide a miss in one of the pairs. A dash means the answer had fewer than 1,001 output tokens.

### Natural stopping, released policy

| Prompt | Control / suffix output IDs (count) | Control repeated five-token sequences | Final 1K tok/s, control / suffix | TTFT ms, control / suffix | p99 gap ms, control / suffix | Verifier used | Exact | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parser | 8192 / 8192 | 100.0% | 244.8 / 644.1 | 498.6 / 362.2 | 32.0 / 25.8 | 2/2 | 2/2 | 1/2 |
| router | 2161 / 2161 | 63.8% | 346.1 / 321.2 | 481.1 / 421.2 | 28.9 / 25.4 | 0/2 | 2/2 | 0/2 |
| archive | 2058 / 2058 | 64.9% | 312.2 / 333.7 | 407.2 / 466.5 | 29.4 / 27.1 | 0/2 | 2/2 | 0/2 |
| optics | 2640 / 2640 | 51.6% | 315.5 / 320.4 | 485.9 / 444.7 | 29.7 / 22.1 | 0/2 | 2/2 | 0/2 |

### Forced 8K outputs, released policy

| Prompt | Control / suffix output IDs (count) | Control repeated five-token sequences | Final 1K tok/s, control / suffix | TTFT ms, control / suffix | p99 gap ms, control / suffix | Verifier used | Exact | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parser | 8192 / 8192 | 100.0% | 240.3 / 743.4 | 350.4 / 330.5 | 25.3 / 24.6 | 2/2 | 2/2 | 1/2 |
| router | 8192 / 8192 | 100.0% | 253.6 / 689.8 | 524.8 / 455.5 | 26.2 / 26.0 | 2/2 | 2/2 | 1/2 |
| archive | 8192 / 8192 | 100.0% | 257.3 / 832.5 | 384.2 / 475.3 | 38.4 / 27.1 | 2/2 | 2/2 | 0/2 |
| optics | 8192 / 8192 | 100.0% | 245.9 / 557.4 | 615.9 / 386.5 | 32.7 / 25.3 | 2/2 | 2/2 | 2/2 |

### Natural stopping, activation at 256

| Prompt | Control / suffix output IDs (count) | Control repeated five-token sequences | Final 1K tok/s, control / suffix | TTFT ms, control / suffix | p99 gap ms, control / suffix | Verifier used | Exact | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| router | 2161 / 2875 | 63.8% | 326.9 / 828.6 | 380.1 / 328.9 | 26.8 / 18.8 | 2/2 | 0/2 | 0/2 |
| archive | 2058 / 1865 | 64.9% | 321.0 / 407.0 | 347.2 / 353.6 | 24.1 / 22.3 | 2/2 | 0/2 | 0/2 |
| optics | 2640 / 3401 | 51.6% | 320.9 / 669.2 | 405.9 / 353.3 | 30.9 / 20.8 | 2/2 | 0/2 | 0/2 |

### Long source packet, activation at 256

| Prompt | Control / suffix output IDs (count) | Control repeated five-token sequences | Final 1K tok/s, control / suffix | TTFT ms, control / suffix | p99 gap ms, control / suffix | Verifier used | Exact | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 2932 / 3072 | 99.8% | 242.4 / 763.7 | 1,297.3 / 1,092.8 | 36.8 / 32.7 | 2/2 | 0/2 | 0/2 |
| prose | 522 / 504 | 46.5% | — / — | 2,050.2 / 939.6 | 26.0 / 29.8 | 2/2 | 0/2 | 0/2 |

The natural parser reached 8K twice and every five-token sequence in its final 1K had appeared earlier. It reproduced all IDs in both trials. Only one pair also cleared both latency gates. The other three primary prompts finished before token 6,800. Their client timings therefore compare two ordinary scalar decode paths.

With EOS suppressed, all eight pairs reached the output cap, matched the paired fixed-length baseline and exceeded 300 client tok/s in the final 1K. Four pairs passed both latency gates. Every baseline tail in that stress test had 100% repeated five-token sequences.

Starting verification at token 256 on the short natural prompts changed the railway-planner answer first at token 471, the archive answer at token 510 and the optics answer at token 365. Both blocks reproduced those first-divergence positions. Throughput for a divergent result describes a different continuation. The traces establish the mismatch but do not identify the kernel or numerical operation responsible.

In the long-input diagnostic, the code task received 6,712 input tokens and diverged at output token 448 in both blocks. The prose task received 6,717 input tokens and diverged at token 294 in both blocks. Its 522-token control and 504-token candidate were too short for a final-1K rate. For those short outputs the repetition percentage uses every available five-token sequence. Across all ten earlier-activation pairs (short and long input), none reproduced the scalar output.

![Natural and fixed-length matched trials](paired-prompts.png)

![Natural answers with earlier activation](early-paired-prompts.png)

![Long input and natural EOS](context-paired-prompts.png)

[Primary paired scores](pairs.csv) · [Early activation pairs](early-pairs.csv) · [Long-input pairs](context-pairs.csv) · [All 52 raw traces](results/)

## Protocol

Four new prompts request a Pratt parser, a railway journey planner, a fictional archive investigation, and an optics essay. The v0.11 code answer is excluded from model input and scoring. The frozen prompts request varied content. Realized repetitiveness is measured from each output as the fraction of its final 1,000 five-token sequences already seen earlier in that same answer.

One warmed Qwen3-0.6B worker serves one request at a time. The original scalar decoder and the width-four verifier run the same prompt, checkpoint and greedy settings. The verifier starts after token 6,800. Two blocks reverse treatment order (control/suffix, then suffix/control). Each condition starts a fresh worker. Natural EOS is the primary test. The separate fixed-length stress test suppresses the model's EOS IDs in both arms until the 8,192-token cap. Its paired baseline is the EOS-suppressed decoder. These outputs can become repetitive or continue beyond a natural ending.

The final-1K rate divides 1,000 by client time from receipt of token N-1000 to receipt of token N. A shorter-than-1,001 answer has no rate under that definition. Exactness requires all IDs, decoded text and finish reason to agree. A joint pass requires actual verification, exactness, above 300 final-1K client tok/s, and both client TTFT and per-answer p99 gap no higher than in the paired control. Results include every pair, including early stops and divergent answers.
## Early activation diagnostic

The first untreated natural run ended before token 6,800 on the journey planner, archive story and optics essay. For those three prompts only, repeat the natural-EOS comparison with width four starting at token 256. Use fresh controls and reverse treatment order in the second block. This answers whether the verifier helps on shorter completions in a smaller KV context. It is a separate policy and is scored separately. No output from a measured request is supplied as input.

## Reproduce

Use the v0.11 single-stream environment and stage the current worker.py, suffix_verify.py, qwen_compact.py, qwen_kernels.py and rtx_benchmark.py in /tmp/long. Pass the same SSH host and port to every invocation of experiments/long_answers/client.py. Run each arm once per block with --model qwen --prompt-file experiments/v12/prompts.json --repeats 1 and a new --output experiments/v12/results/MODE/ARM-BLOCK directory. For natural runs use the defaults. For fixed runs add --fixed-length to both arms. Add --suffix-width 4 only to suffix runs. For the early diagnostic use early-prompts.json and add --suffix-start 256 to its suffix arm. Run report.py for primary comparisons and report.py --early for the diagnostic. Both read local traces only.
## Long input, free response

The first fixed-length control outputs developed very high repetition. To separate long KV history from long forced output, a second diagnostic gives Qwen about 6,700 input tokens of source material from the repository, followed by a new code or prose task. One task requests a trace-analysis CLI and the other a magazine feature. Natural EOS stays enabled, the output cap is 3,072, and the diagnostic verifier activates at 256 generated tokens. Both arms receive identical source packets in the same two-block ordering. These results describe long input plus a shorter free response, a distinct workload from an 8,192-token generated answer. For reproduction use context-prompts.json, --max-tokens 3072 and report.py --context.
## Hardware and timing

All conditions ran sequentially on one Runpod Secure Cloud RTX 3090, 24,576 MiB and a 350 W power limit, on an AMD EPYC 7763 host with NVIDIA driver 595.112.07. The image used PyTorch 2.8.0+cu128, FlashAttention 2.8.3 and Transformers 4.57.6. The Qwen checkpoint revision was c1899de289a04d12100db370d81485cdf75e47ca. Greedy decoding, BF16 weights, a single 10,240-token slot and the SSH stream were common to both arms. The Windows client timed submission to first token, and timestamped each delivered token ID. A worker timestamp on each event supports independent decode-rate checks. Model setup and graph capture finished before the request timer started. These are two observations per prompt and arm on one network path.
