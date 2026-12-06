import argparse
import json


def main():
    parser = argparse.ArgumentParser(prog="rtx-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "replay", help="Recalculate the published v0.11 four-pair result on CPU"
    )
    analyze = commands.add_parser(
        "analyze", help="Re-score saved HTTP trials against released references"
    )
    analyze.add_argument("--results", required=True)
    power = commands.add_parser(
        "energy", help="Integrate UTC nvidia-smi samples over HTTP trials"
    )
    power.add_argument("--results", required=True)
    power.add_argument("--power", required=True)
    serve = commands.add_parser("serve", help="Serve Qwen3 on a CUDA GPU")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--enable-suffix", action="store_true")
    for name, help_text in [
        ("benchmark", "Measure an existing HTTP endpoint"),
        ("reproduce-gpu", "Start a local GPU server, benchmark it and shut it down"),
    ]:
        bench = commands.add_parser(name, help=help_text)
        if name == "benchmark":
            bench.add_argument("--url", default="http://127.0.0.1:8000")
        bench.add_argument("--workload", choices=("v011", "diverse"), default="v011")
        bench.add_argument("--pairs", type=int)
        bench.add_argument("--output", required=True)
        bench.add_argument("--hourly-rate", type=float)
    args = parser.parse_args()
    if args.command == "replay":
        from .replay import replay

        print(json.dumps(replay(), indent=2))
    elif args.command == "analyze":
        from .benchmark import analyze as analyze_results

        print(json.dumps(analyze_results(args.results), indent=2))
    elif args.command == "energy":
        from .energy import run

        run(args.results, args.power)
    elif args.command == "serve":
        import uvicorn
        from .serving import create_app
        from .gpu import Decoder

        uvicorn.run(
            create_app(lambda: Decoder(args.enable_suffix), args.enable_suffix),
            host=args.host,
            port=args.port,
        )
    elif args.command == "reproduce-gpu":
        from .reproduce import reproduce

        reproduce(args)
    else:
        from .benchmark import run

        run(args)
