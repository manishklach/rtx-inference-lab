"""Remote-client trace recorder, with exactly one outstanding prompt."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--host",required=True)
    parser.add_argument("--port",required=True)
    parser.add_argument("--key",required=True)
    parser.add_argument("--known-hosts",required=True)
    parser.add_argument("--model",choices=["inkling","qwen"],required=True)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--prompt",type=str)
    parser.add_argument("--suffix-width",type=int,choices=[2,4,8])
    parser.add_argument("--decode-splits",type=int,choices=range(1,129),metavar="1..128")
    parser.add_argument("--fused-decode",action="store_true")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--max-tokens",type=int,default=8192)
    parser.add_argument("--prompt-file",type=Path)
    parser.add_argument("--suffix-start",type=int,default=6800)
    parser.add_argument("--fixed-length",action="store_true")
    args=parser.parse_args()
    if not 1 <= args.max_tokens <= 8192 or (args.max_tokens!=8192 and not args.output):
        parser.error("Use a 1..8192 token cap and a separate directory for a custom cap")
    if args.suffix_start != 6800 and (not args.suffix_width or args.suffix_start < 5):
        parser.error("Custom activation requires --suffix-width and a start of at least 5")
    if (args.prompt_file or args.fixed_length) and not args.output:
        parser.error("Custom workloads require a separate output directory")
    if args.fixed_length and args.model != "qwen":
        parser.error("--fixed-length requires Qwen")
    if (args.fused_decode or args.decode_splits or args.suffix_width) and (args.model != "qwen" or not args.output):
        parser.error("Qwen decoder experiments need --model qwen and a separate --output directory")
    prompts=json.loads((args.prompt_file or HERE/"prompts.json").read_text(encoding="utf-8"))
    if args.prompt:
        prompts={args.prompt: prompts[args.prompt]}
    folder=args.output or HERE/"results"/args.model
    folder.mkdir(parents=True,exist_ok=True)
    with subprocess.Popen(["ssh","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=accept-new","-o",
            "UserKnownHostsFile="+args.known_hosts,"-i",args.key,"-p",args.port,args.host,
            "cd /tmp/long && HF_HUB_OFFLINE=1 /tmp/final/.venv/bin/python -u worker.py "+args.model+(" --fused-decode" if args.fused_decode else "")
            +(f" --decode-splits {args.decode_splits}" if args.decode_splits else "")
            +(f" --suffix-width {args.suffix_width}" if args.suffix_width else "")
            +(" --fixed-length" if args.fixed_length else "")
            +(f" --suffix-start {args.suffix_start}" if args.suffix_start != 6800 else "")],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            while True:
                line=proc.stdout.readline()
                if not line:
                    raise RuntimeError("Worker exited before becoming ready")
                if line.startswith(b'{"ready":true}'):
                    break
            for rep in range(1,args.repeats+1):
                for kind in (list(prompts) if rep%2 else list(reversed(prompts))):
                    path=folder/f"{kind}-{rep}.json"
                    if path.exists():
                        continue
                    payload=(json.dumps({"prompt":prompts[kind],"limit":args.max_tokens})+"\n").encode()
                    start=time.perf_counter()
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    chunks=[]
                    while True:
                        line=proc.stdout.readline()
                        now=time.perf_counter()-start
                        if not line:
                            raise RuntimeError("Worker exited during response")
                        e=json.loads(line)
                        if "done" in e:
                            break
                        chunks.append([now,e["worker_s"],e["ids"]])
                    n=sum(len(c[2]) for c in chunks)
                    if not (n==e["done"]["output_tokens"] and 0<n<=args.max_tokens):
                        raise ValueError("Invalid output length")
                    result=dict(model=args.model,prompt=kind,repeat=rep,cap=args.max_tokens,chunks=chunks,
                                prompt_sha256=hashlib.sha256(prompts[kind].encode()).hexdigest(),
                                completion_receipt_s=now,**e["done"])
                    if args.fixed_length:
                        result["eos_suppressed"] = True
                    if args.model == "qwen" and args.output:
                        result["decoder_options"] = dict(fused_decode=args.fused_decode,
                                                        decode_splits=args.decode_splits or 0,
                                                        suffix_width=args.suffix_width or 0,
                                                        suffix_start=args.suffix_start)
                    tmp=path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(result,ensure_ascii=True),encoding="utf-8")
                    tmp.replace(path)
                    print(args.model,kind,rep,n,result["finish"],round(chunks[-1][0],2),flush=True)
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.terminate()
if __name__=="__main__":
    main()
