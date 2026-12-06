"""On-pod adapter. Both models stream committed IDs over the same SSH protocol."""
import json
import sys
import time
import urllib.request

MODEL = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
BASE = "http://127.0.0.1:8080"

def emit(event):
    print(json.dumps(event, ensure_ascii=True, separators=(",", ":")), flush=True)

def post(path, data):
    return urllib.request.urlopen(urllib.request.Request(BASE+path, json.dumps(data).encode(),
                                 {"Content-Type":"application/json"}), timeout=180)

def setup_qwen(fused_decode=False, decode_splits=0, suffix_width=0, fixed_length=False, suffix_start=6800):
    from transformers import AutoTokenizer
    from qwen_compact import CompactQwen
    from rtx_benchmark import Request
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    engine = CompactQwen(capacity=1, context=10240, prefill_budget=10240, fused=True,
                         capture_fused_decode=fused_decode, decode_splits=decode_splits, suppress_eos=fixed_length)
    engine.decode_fusion = fused_decode
    engine.single_upload = engine.fast_store = engine.fuse_updates = engine.tail_projection = True
    verifier = None
    if suffix_width:
        from suffix_verify import SuffixVerifier
        import torch
        with torch.inference_mode():
            verifier = SuffixVerifier(engine, width=suffix_width, start=suffix_start)
    def run(msg, limit, send):
        prompt = tokenizer.apply_chat_template([{"role":"user","content":msg}], tokenize=True,
                     add_generation_prompt=True, enable_thinking=False)
        if hasattr(prompt, "input_ids"):
            prompt = prompt.input_ids
        engine.add_request(Request(0, list(prompt), limit))
        tokens = []
        stop = "length"
        if verifier:
            verifier.begin()
        while engine.has_unfinished():
            group = verifier.advance(tokens) if verifier else []
            if not group:
                group = [e.token_id for e in engine.step()]
            for token in group:
                if token in engine.eos:
                    stop = "eos"
                else:
                    tokens.append(token)
                    send([token])
        return dict(text=tokenizer.decode(tokens, skip_special_tokens=True), finish=stop,
                    input_tokens=len(prompt), output_tokens=len(tokens),
                    **({"verification_steps":verifier.calls, "verified_output_tokens":verifier.accepted}
                       if verifier else {}))
    return run

def inkling(msg, limit, send):
    with post("/apply-template", {"messages":[{"role":"user","content":msg}],
                                "chat_template_kwargs":{"reasoning_effort":"none"}}) as response:
        prompt = json.load(response)["prompt"]
    pieces, count = [], 0
    with post("/completion", dict(prompt=prompt,n_predict=limit,temperature=0,seed=0,
                     stream=True,return_tokens=True,cache_prompt=False)) as stream:
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            payload=line[6:].strip()
            if payload==b"[DONE]":
                break
            event=json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"])
            ids = event.get("tokens",[])
            if ids:
                send(ids)
                count+=len(ids)
            pieces.append(event.get("content",""))
            if event.get("stop"):
                if abs(count-event["tokens_predicted"])>1 or not count:
                    raise ValueError(f"Stream IDs {count} disagree with prediction count {event['tokens_predicted']}")
                return dict(text="".join(pieces),finish=event.get("stop_type","stop"),
                            output_tokens=count,input_tokens=event["tokens_evaluated"],
                            server_timings=event.get("timings"),server_predicted=event["tokens_predicted"])
    raise RuntimeError("No terminal completion")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["qwen", "inkling"])
    parser.add_argument("--fused-decode", action="store_true")
    parser.add_argument("--decode-splits", type=int, default=0)
    parser.add_argument("--suffix-width", type=int, default=0)
    parser.add_argument("--suffix-start", type=int, default=6800)
    parser.add_argument("--fixed-length", action="store_true")
    args = parser.parse_args()
    run = setup_qwen(args.fused_decode, args.decode_splits, args.suffix_width, args.fixed_length, args.suffix_start) if args.model == "qwen" else inkling
    run("Write a greeting in one sentence.",8,lambda ids:None)
    emit({"ready":True})
    for line in sys.stdin:
        request=json.loads(line)
        start=time.perf_counter()
        def deliver(ids):
            emit({"ids":ids, "worker_s":time.perf_counter()-start})
        result=run(request["prompt"],request["limit"],deliver)
        emit({"done":result})

if __name__=="__main__":
    main()
