"""Does each speaker get a channel of their own, and how much of the late speakers' speech leaks into copy A?

    python benchmark/leak.py <set> <system> [--split 7]

Only frames where exactly one reference speaker talks are counted (10 ms grid). Reference speakers and output
channels are paired one to one, maximising shared time (Hungarian algorithm). Each frame of a speaker is then:
own (their channel is active), merged (their channel is silent, a channel paired with someone else is active),
split (a channel paired with nobody is active) or missed (no channel active).

`--split 7` on stacked output (channels spk0..spk6 from copy A, spk7.. from copy B): for the speakers paired
with a copy-B channel or with no channel, the share of their speech during which a copy-A channel is active
instead ("late -> A").
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, manifest, read_rttm

FR = 0.01


def grid(segs, names, n):
    m = np.zeros((n, len(names)), dtype=bool)
    for s, e, k in segs:
        m[round(s / FR) : round(e / FR), names.index(k)] = True
    return m


def analyse(ref, hyp, split: int | None) -> dict:
    n = int(max(e for _, e, _ in ref + hyp) / FR) + 2
    rn = sorted({k for *_, k in ref})
    hn = sorted({k for *_, k in hyp}, key=lambda x: int(x[3:]) if x[3:].isdigit() else 0)
    R, H = grid(ref, rn, n), grid(hyp, hn, n)
    solo = R.sum(1) == 1
    M = (R & solo[:, None]).astype(np.int32).T @ H.astype(np.int32)
    ri, hi = linear_sum_assignment(-M)
    pair = {int(r): int(h) for r, h in zip(ri, hi, strict=True) if M[r, h] > 0}
    paired = np.zeros(len(hn), dtype=bool)
    paired[list(pair.values())] = True
    first = np.array([split is not None and x[3:].isdigit() and int(x[3:]) < split for x in hn])
    t = defaultdict(int)
    for r in range(len(rn)):
        f = R[:, r] & solo
        if not f.any():
            continue
        own = H[:, pair[r]] & f if r in pair else np.zeros(n, dtype=bool)
        rest = f & ~own
        mg = rest & H[:, paired].any(1)
        t["own"] += own.sum()
        t["merged"] += mg.sum()
        t["split"] += (rest & ~mg & H.any(1)).sum()
        t["missed"] += (rest & ~H.any(1)).sum()
        t["speech"] += f.sum()
        if split is not None and (r not in pair or not first[pair[r]]):
            t["late"] += f.sum()
            t["late_in_a"] += (rest & H[:, first].any(1)).sum() if first.any() else 0
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("system")
    ap.add_argument("--split", type=int, default=None)
    ap.add_argument("--by", default="n_speakers", help="manifest field to group by")
    args = ap.parse_args()
    groups = defaultdict(lambda: defaultdict(int))
    for rec in manifest(args.set):
        hyp = RUNS / args.set / args.system / f"{rec['id']}.rttm"
        if hyp.exists():
            for k, v in analyse(read_rttm(rec["rttm"]), read_rttm(hyp), args.split).items():
                groups[str(rec.get(args.by, ""))][k] += v
    print(f"{args.set} / {args.system}: shares of single-speaker speech, %")
    for g, t in sorted(groups.items()):
        line = " ".join(f"{k} {100 * t[k] / t['speech']:5.1f}" for k in ("own", "merged", "split", "missed"))
        if args.split is not None and t["late"]:
            line += f"  late->A {100 * t['late_in_a'] / t['late']:5.1f} (late speakers: {100 * t['late'] / t['speech']:.0f}% of speech)"
        print(f"{args.by}={g:16s} {line}")


if __name__ == "__main__":
    main()
