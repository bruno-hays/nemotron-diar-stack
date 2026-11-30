"""nemotron-diar-stack audio.wav [...] --out-dir rttm/ [--latency 4.64s] [--single]"""

import argparse
import time
from pathlib import Path

from nemotron_diar_stack.diarizer import StackedDiarizer, write_rttm
from nemotron_diar_stack.latency import LATENCIES


def main() -> None:
    ap = argparse.ArgumentParser(description="Speaker diarization with two stacked copies of Nemotron 3 Diarization")
    ap.add_argument("audio", nargs="+", help="16 kHz audio files")
    ap.add_argument("--out-dir", default=".", help="one <name>.rttm per input")
    ap.add_argument("--latency", default="4.64s", choices=sorted(LATENCIES))
    ap.add_argument("--single", action="store_true", help="plain model, 8 speakers at most")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = StackedDiarizer(latency=args.latency, device=args.device, stack=not args.single)
    for path in args.audio:
        t0, info = time.time(), {}
        segs = d.diarize(path, info)
        name = Path(path).stem
        write_rttm(out / f"{name}.rttm", name, segs)
        print(f"{path}: {len({k for *_, k in segs})} speakers, {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
