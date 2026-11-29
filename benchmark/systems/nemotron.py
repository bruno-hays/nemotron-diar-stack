"""Nemotron 3 Diarization alone, or two stacked copies, on a benchmark set (this repository's package).

    python benchmark/systems/nemotron.py <set> --latency 1.04s [--single] [--min-speakers 9] [--shard 0/4]

Writes benchmark/runs/<set>/<system>/<id>.rttm and timing.jsonl; system = nemotron_<latency> or
stack_<latency>. Resumable.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RUNS, manifest, shard, write_rttm

from nemotron_diar_stack import LATENCIES, StackedDiarizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--latency", default="1.04s", choices=sorted(LATENCIES))
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--min-speakers", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    system = f"{'nemotron' if args.single else 'stack'}_{args.latency}"
    out = RUNS / args.set / system
    out.mkdir(parents=True, exist_ok=True)
    d = StackedDiarizer(latency=args.latency, device=args.device, stack=not args.single)
    for r in shard(manifest(args.set, args.min_speakers), args.shard):
        dst = out / f"{r['id']}.rttm"
        if dst.exists():
            continue
        x, _sr = sf.read(r["audio"], dtype="float32")
        info, t0 = {}, time.time()
        write_rttm(dst, r["id"], d.diarize(x, info))
        wall = time.time() - t0
        with (out / "timing.jsonl").open("a") as f:
            f.write(json.dumps({"id": r["id"], "duration": r["duration"], "wall": round(wall, 2), **info}) + "\n")
        print(f"{r['id']} {r['duration']:.0f}s in {wall:.0f}s {info}", flush=True)


if __name__ == "__main__":
    main()
