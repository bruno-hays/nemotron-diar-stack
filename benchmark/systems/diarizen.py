"""DiariZen (BUT-FIT/diarizen-wavlm-large-s80-md-v2, default VBx clustering) on a benchmark set. Offline.

    git clone https://github.com/BUTSpeechFIT/DiariZen ../DiariZen && git -C ../DiariZen checkout 844f555
    # install as in its README, in its own virtualenv
    ../DiariZen/.venv/bin/python benchmark/systems/diarizen.py <set>

The weights are CC BY-NC 4.0 (non-commercial). Writes benchmark/runs/<set>/diarizen/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RUNS, manifest

MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--min-speakers", type=int, default=0)
    args = ap.parse_args()
    from diarizen.pipelines.inference import DiariZenPipeline

    pipe = DiariZenPipeline.from_pretrained(MODEL)
    out = RUNS / args.set / "diarizen"
    out.mkdir(parents=True, exist_ok=True)
    for r in manifest(args.set, args.min_speakers):
        dst = out / f"{r['id']}.rttm"
        if dst.exists():
            continue
        t0 = time.time()
        ann = pipe(r["audio"])
        dst.write_text("".join(f"SPEAKER {r['id']} 1 {seg.start:.3f} {seg.duration:.3f} <NA> <NA> {spk} <NA> <NA>\n"
                               for seg, _, spk in ann.itertracks(yield_label=True)))
        with (out / "timing.jsonl").open("a") as f:
            f.write(json.dumps({"id": r["id"], "duration": r["duration"], "wall": round(time.time() - t0, 2)}) + "\n")
        print(r["id"], flush=True)


if __name__ == "__main__":
    main()
