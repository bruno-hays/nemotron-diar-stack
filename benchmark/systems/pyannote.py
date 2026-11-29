"""pyannote speaker-diarization-community-1 on a benchmark set. Offline.

    pip install "pyannote.audio==4.1.1"   # its own virtualenv; accept the model's terms on Hugging Face first
    python benchmark/systems/pyannote.py <set>

Audio is read with soundfile and passed as a waveform. The regular (not "exclusive") output is written.
Writes benchmark/runs/<set>/pyannote_c1/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RUNS, manifest

MODEL = "pyannote/speaker-diarization-community-1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--min-speakers", type=int, default=0)
    ap.add_argument("--model", default=MODEL, help="hub id or local folder")
    args = ap.parse_args()
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained(args.model).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    out = RUNS / args.set / "pyannote_c1"
    out.mkdir(parents=True, exist_ok=True)
    for r in manifest(args.set, args.min_speakers):
        dst = out / f"{r['id']}.rttm"
        if dst.exists():
            continue
        x, sr = sf.read(r["audio"], dtype="float32")
        t0 = time.time()
        res = pipe({"waveform": torch.from_numpy(x)[None], "sample_rate": sr})
        ann = getattr(res, "speaker_diarization", res)
        dst.write_text("".join(f"SPEAKER {r['id']} 1 {seg.start:.3f} {seg.duration:.3f} <NA> <NA> {spk} <NA> <NA>\n"
                               for seg, _, spk in ann.itertracks(yield_label=True)))
        with (out / "timing.jsonl").open("a") as f:
            f.write(json.dumps({"id": r["id"], "duration": r["duration"], "wall": round(time.time() - t0, 2)}) + "\n")
        print(r["id"], flush=True)


if __name__ == "__main__":
    main()
