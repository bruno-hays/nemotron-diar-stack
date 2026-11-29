"""Score a system's RTTMs on a set, one row per file: benchmark/results/<set>__<system>.csv

    python benchmark/score.py <set> <system>

DER with overlapped speech scored (pyannote.metrics), at collar 0 and 0.25 s each side (pyannote's `collar` is
the total width, hence 0.5). Components are shares of reference speech. n_hyp counts output speakers with at
least 1 s of speech.
"""

import argparse
import csv
import sys
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, RUNS, manifest, read_rttm


def annotation(segs, uri: str) -> Annotation:
    ann = Annotation(uri=uri)
    for i, (s, e, k) in enumerate(segs):
        ann[Segment(s, e), i] = k
    return ann


def score_file(ref, hyp, uri: str) -> dict:
    r, h = annotation(ref, uri), annotation(hyp, uri)
    row: dict = {}
    for name, collar in (("c0", 0.0), ("c25", 0.5)):
        d = DiarizationErrorRate(collar=collar, skip_overlap=False)(r, h, detailed=True)
        total = d["total"] or 1e-9
        row[f"der_{name}"] = 100 * d["diarization error rate"]
        row[f"miss_{name}"] = 100 * d["missed detection"] / total
        row[f"fa_{name}"] = 100 * d["false alarm"] / total
        row[f"conf_{name}"] = 100 * d["confusion"] / total
        row[f"ref_s_{name}"] = total
    hyp_s: dict[str, float] = {}
    for s, e, k in hyp:
        hyp_s[k] = hyp_s.get(k, 0.0) + e - s
    row["n_ref"] = len({k for *_, k in ref})
    row["n_hyp"] = sum(v >= 1.0 for v in hyp_s.values())
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("system")
    args = ap.parse_args()
    rows = []
    for rec in manifest(args.set):
        hyp = RUNS / args.set / args.system / f"{rec['id']}.rttm"
        if hyp.exists():
            rows.append({"id": rec["id"], "duration": round(rec["duration"], 1),
                         **score_file(read_rttm(rec["rttm"]), read_rttm(hyp), rec["id"])})
    RESULTS.mkdir(parents=True, exist_ok=True)
    dst = RESULTS / f"{args.set}__{args.system}.csv"
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"{len(rows)} files -> {dst}")


if __name__ == "__main__":
    main()
