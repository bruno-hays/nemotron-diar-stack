"""Manifest and RTTM helpers shared by the benchmark scripts (no dependency on any diarization system)."""

import json
from pathlib import Path

DATA = Path("benchmark/data")
RUNS = Path("benchmark/runs")
RESULTS = Path("benchmark/results")

Seg = tuple[float, float, str]


def manifest(set_name: str, min_speakers: int = 0) -> list[dict]:
    root = DATA / set_name
    recs = [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines() if x.strip()]
    for r in recs:
        r["audio"], r["rttm"] = str(root / r["audio"]), str(root / r["rttm"])
    return [r for r in recs if r["n_speakers"] >= min_speakers]


def read_rttm(path: str | Path) -> list[Seg]:
    out: list[Seg] = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER" and float(p[4]) > 0:
            out.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return out


def write_rttm(path: str | Path, uri: str, segs: list[Seg]) -> None:
    Path(path).write_text("".join(f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n"
                                  for s, e, k in sorted(segs) if e > s))


def shard(recs: list[dict], spec: str) -> list[dict]:
    """'i/n': every n-th file (longest first) starting at i, to run several processes on one GPU."""
    i, n = map(int, spec.split("/"))
    return sorted(recs, key=lambda r: -r["duration"])[i::n]
