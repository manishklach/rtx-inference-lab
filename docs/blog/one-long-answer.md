# What happens between the first and eight-thousandth token?

A service can generate 3,000 tokens per second across a hundred requests while one person sees a much lower rate. We gave one RTX 3090 a different assignment. Run one request at a time, record each token when it reaches the remote client, and measure the rate again every thousand tokens. We used the same SVG, prose and Python prompts for Qwen3-0.6B and Inkling 2 Mini. Qwen used our BF16 decoder. Inkling used a quantized GGUF and llama.cpp. Each model could stop naturally or generate up to 8,192 tokens. [Setup, prompts and token traces](../../experiments/long_answers/README.md)

![Client decode throughput as each answer grows](../../experiments/long_answers/decode-by-segment.png)

## What did the user actually receive?

Qwen delivered 285–318 end-to-end tok/s across the three prompts. Inkling delivered 104–106. On the request for a 5,000-word article, Qwen stopped at 972 words while Inkling reached 5,155 whitespace-delimited words at the token cap. Inkling's Python answer parsed. Qwen hit the cap inside a string literal. Both SVG answers parsed as XML. These checks tell us something that speed leaves out, although syntax alone cannot establish whether a program works or a drawing resembles its subject. [Answers and static checks](../../experiments/long_answers/summary.csv)

The longest Qwen answer exposed a performance problem. On code it averaged 333 tok/s over the first thousand tokens and 248 over tokens 7,001–8,000. The worker slowed too. We timed the same captured decoder at three fixed cache positions. Between positions 512 and 8,192 the decoder grew from 2.875 to 3.959 ms per step. One layer of attention grew from 30.2 to 61.6 microseconds. Multiplying the isolated increase by 28 layers accounts for about 81% of the observed decoder slowdown. That estimate came from separate GPU timings. [CUDA event measurements](../../experiments/v11/gpu-profile.jsonl)

## Let Qwen check several likely continuations together

The code answer contained repeated sequences. After token 6,800 we looked for the same five-token suffix earlier in that answer. If we found one, its continuation supplied up to three guesses. Qwen checked those guesses and produced its own next prediction in one causal pass. A disagreement stopped acceptance at that position. The worker could overwrite the rejected cache positions on its next step.

Across the remainder of this answer, 390 verification calls delivered 1,390 tokens. In four paired runs the median client rate over the **actual final thousand tokens**, positions 7,193–8,192, rose from **242 to 646 tok/s**. Whole-answer throughput rose from 281 to 319 tok/s. All four candidate runs matched every one of the 8,192 reference IDs and the decoded text, including the original ending mid-string. [Verifier implementation](../../experiments/v11/suffix_verify.py) · [Paired results](../../experiments/v11/paired.csv)

![Each matched pair's throughput, first-token wait and p99 inter-token gap](../../experiments/v11/paired-client.png)

The remote client saw median first-token time rise from 411 to 434 ms and p99 gap fall from 30.1 to 22.3 ms. At the worker the p99 gap rose from 4.27 to 5.43 ms as verified tokens arrived in groups. Only one pair kept both client latency measures at or below its control. Drafting began thousands of tokens after the first token, so these observations leave the cause of the first-token differences unresolved. Four exact matches on this repetitive answer give us a reproducible result and a reason to test less predictable text. [Worker and client traces](../../experiments/v11/results/)

Inkling's own 8K prose experiment exposed another trade-off. With backend sampling enabled, its last thousand tokens arrived at 102.5 tok/s versus 98.5 with it disabled. All four answers matched the reference. Its client p99 gap moved from 46.3 to 71.2 ms even as the worker p99 gap fell. Two requests per setting on one network path give a baseline for the next trial. [Inkling sampler measurements](../../experiments/v11/README.md#inkling-2-mini-on-the-same-rtx)
