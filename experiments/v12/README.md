# v0.12.0 generalization test

Four new prompts request a Pratt parser, a railway journey planner, a fictional archive investigation, and an optics essay. The v0.11 code answer is excluded from model input and scoring. The frozen prompts request varied content. Realized repetitiveness is measured from each output as the fraction of its final 1,000 five-token sequences already seen earlier in that same answer.

One warmed Qwen3-0.6B worker serves one request at a time. The original scalar decoder and the width-four verifier run the same prompt, checkpoint and greedy settings. The verifier starts after token 6,800. Two blocks reverse treatment order (control/suffix, then suffix/control). Each condition starts a fresh worker. Natural EOS is the primary test. The separate fixed-length stress test suppresses the model's EOS IDs in both arms until the 8,192-token cap. Its paired baseline is the EOS-suppressed decoder. These outputs can become repetitive or continue beyond a natural ending.

The final-1K rate divides 1,000 by client time from receipt of token N-1000 to receipt of token N. A shorter-than-1,001 answer has no rate under that definition. Exactness requires all IDs, decoded text and finish reason to agree. A joint pass requires actual verification, exactness, above 300 final-1K client tok/s, and both client TTFT and per-answer p99 gap no higher than in the paired control. Results include every pair, including early stops and divergent answers.
## Early activation diagnostic

The first untreated natural run ended before token 6,800 on the journey planner, archive story and optics essay. For those three prompts only, repeat the natural-EOS comparison with width four starting at token 256. Use fresh controls and reverse treatment order in the second block. This answers whether the verifier helps on shorter completions in a smaller KV context. It is a separate policy and is scored separately. No output from a measured request is supplied as input.

## Reproduce

Use the v0.11 single-stream environment and stage the current worker.py, suffix_verify.py, qwen_compact.py, qwen_kernels.py and rtx_benchmark.py in /tmp/long. Pass the same SSH host and port to every invocation of experiments/long_answers/client.py. Run each arm once per block with --model qwen --prompt-file experiments/v12/prompts.json --repeats 1 and a new --output experiments/v12/results/MODE/ARM-BLOCK directory. For natural runs use the defaults. For fixed runs add --fixed-length to both arms. Add --suffix-width 4 only to suffix runs. For the early diagnostic use early-prompts.json and add --suffix-start 256 to its suffix arm. Run report.py for primary comparisons and report.py --early for the diagnostic. Both read local traces only.
