"""Print all client SLIs and aligned worker gaps from the saved burst traces."""
import json
from pathlib import Path
from statistics import median
from confirm import ROOT, summary

def main():
    trials = Path(__file__).resolve().parent / "results"
    paths = list(sorted((ROOT / "experiments/concurrency/results").glob("*/c100/*.json")))
    paths.extend(sorted(trials.rglob("*.json")))
    print("trace,tok_s,ttft_p50_ms,ttft_p99_ms,gap_p99_ms,worker_p99_ms,worker_median_at_client_tail_ms")
    for path in paths:
        print(path.parent.relative_to(ROOT).as_posix(), *(f"{x:.2f}" for x in summary(path)), sep=",")
    print("\nSingle-connection TCP samples near the first flight limit")
    for path in sorted(trials.glob("screen/compact-tls-*/*.json")):
        data = json.loads(path.read_text())
        stats = data["cache_stats"]
        samples = stats["tcp_unacked_rtt_us_cwnd_retrans"]
        # Match consecutive records for requests in both worker event frames.
        times = {r["req_id"]: iter(r["token_times"]) for r in data["records"]}
        frames = [{rid: next(times[rid]) for rid in ids} for _, ids in stats["emission_steps"]]
        for i in range(8, min(12, len(frames))):
            common = frames[i].keys() & frames[i-1].keys()
            if common:
                elapsed = median((frames[i][rid]-frames[i-1][rid])*1000 for rid in common)
                print(path.parent.name, "frame", i+1, "gap_ms", round(elapsed, 1),
                      "unacked/rtt_us/cwnd/retrans", samples[i])

if __name__ == "__main__":
    main()
