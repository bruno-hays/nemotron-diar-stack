"""Print the result tables of the write-up from benchmark/results/*.csv (pooled over reference speech time).

    python benchmark/tables.py
"""

import json
from pathlib import Path

import pandas as pd

RES = Path("benchmark/results")
SETS = [("earnings21", "Earnings-21, 9 to 20 speakers", 9), ("notsofar_joined", "Joined NOTSOFAR-1, 9 to 10", 0),
        ("synth", "Synthetic, 10 to 14", 0)]
SYSTEMS = [("nemotron_1.04s", "Nemotron alone, 1.04 s"), ("ediar_1.04s", "eDIAR, 1.04 s"),
           ("stack_1.04s", "Two copies, 1.04 s"), ("nemotron_4.64s", "Nemotron alone, 4.64 s"),
           ("stack_4.64s", "Two copies, 4.64 s"), ("pyannote_c1", "pyannote community-1, offline"),
           ("diarizen", "DiariZen, offline")]


def load(s: str, sysname: str, min_spk: int) -> pd.DataFrame | None:
    f = RES / f"{s}__{sysname}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return d[d.n_ref >= min_spk]


def pooled(d: pd.DataFrame, col: str = "der_c0") -> float:
    return float((d[col] * d.ref_s_c0).sum() / d.ref_s_c0.sum())


def main() -> None:
    print("DER %, collar 0, overlap scored, pooled over speech time")
    print(f"{'':32s}" + "".join(f"{lab:>32s}" for _, lab, _ in SETS))
    for key, lab in SYSTEMS:
        cells = []
        for s, _, m in SETS:
            d = load(s, key, m)
            cells.append(f"{pooled(d):.1f} ({len(d)} files)" if d is not None and len(d) else "-")
        print(f"{lab:32s}" + "".join(f"{c:>32s}" for c in cells))
    print("\nComponents (confusion / miss / false alarm) and mean output speakers")
    for s, name, m in SETS:
        print(name)
        for key, lab in SYSTEMS:
            d = load(s, key, m)
            if d is None or not len(d):
                continue
            c = " / ".join(f"{pooled(d, k):.1f}" for k in ("conf_c0", "miss_c0", "fa_c0"))
            print(f"  {lab:32s} {pooled(d):5.1f}   {c:18s} speakers {d.n_hyp.mean():.1f} of {d.n_ref.mean():.1f}")
    man = Path("benchmark/data/synth/manifest.jsonl")
    if man.exists():
        cond = {json.loads(x)["id"]: json.loads(x)["cond"] for x in man.read_text().splitlines()}
        print("\nSynthetic, by condition (pooled)")
        for key, lab in SYSTEMS:
            d = load("synth", key, 0)
            if d is None:
                continue
            d = d.assign(cond=d.id.map(cond))
            print(f"  {lab:32s} " + "  ".join(f"{c} {pooled(g):5.1f}" for c, g in d.groupby("cond")))


if __name__ == "__main__":
    main()
