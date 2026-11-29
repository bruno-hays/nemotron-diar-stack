"""eDIAR (arXiv 2611.18529) on a benchmark set, with the authors' default settings.

    git clone https://github.com/KyuDan1/eDIAR ../eDIAR && git -C ../eDIAR checkout dd98ae3
    # install its requirements in its own virtualenv; torchaudio must match torch (2.8.0 with torch 2.8.0)
    ../eDIAR/.venv/bin/python benchmark/systems/ediar.py <set> --ediar ../eDIAR [--min-speakers 9] [--shard 0/4]

Nemotron 3 Diarization at its 1.04 s setting plus WeSpeaker ResNet34-LM embeddings, 90 s window, labels revisable
for 10 s. The RTTM written is the final labelling. Writes benchmark/runs/<set>/ediar_1.04s/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RUNS, manifest, shard, write_rttm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--ediar", required=True, help="path to the eDIAR checkout")
    ap.add_argument("--min-speakers", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.ediar).resolve()))
    from emeans_diar import SlotEMeansDiarizer

    out = RUNS / args.set / "ediar_1.04s"
    out.mkdir(parents=True, exist_ok=True)
    dia = SlotEMeansDiarizer(device="cuda", latency="low_latency", streaming=True)
    for r in shard(manifest(args.set, args.min_speakers), args.shard):
        dst = out / f"{r['id']}.rttm"
        if dst.exists():
            continue
        wav, sr = sf.read(r["audio"], dtype="float32")
        t0 = time.time()
        segs = dia.diarize(wav, sr)
        write_rttm(dst, r["id"], [(s, e, f"spk{k}") for s, e, k in segs])
        wall = time.time() - t0
        with (out / "timing.jsonl").open("a") as f:
            f.write(json.dumps({"id": r["id"], "duration": r["duration"], "wall": round(wall, 1)}) + "\n")
        print(f"{r['id']} {r['duration']:.0f}s in {wall:.0f}s", flush=True)


if __name__ == "__main__":
    main()
