"""How the joined NOTSOFAR-1 set was built (published as a Hugging Face dataset, see benchmark/README.md).

    python benchmark/build/notsofar_joined.py download   # NOTSOFAR-1 eval set, one far-field channel per meeting
    python benchmark/build/notsofar_joined.py build      # -> benchmark/data/notsofar_joined

NOTSOFAR-1 (Microsoft, CC BY 4.0) has real meetings of about 6 minutes with 3 to 7 people; no public meeting
set has 9 or more people talking. Meetings whose speaker sets are disjoint (speaker ids are global in
NOTSOFAR-1, so this is checked) are put end to end with 2 s of silence until the file has at least 9 people.
Each meeting is used once; at most 30 files. The eval split is not in Nemotron 3 Diarization's training data
(only train and dev are).

Audio: the first single-channel device (`sc_*`, ch0) of each meeting in name order, 16 kHz mono. References:
segment times of `gt_transcription.json` (segment-level, so they include short pauses inside a segment).
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

REPO = "microsoft/NOTSOFAR"
ROOT = "benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG"
RAW = Path("benchmark/data/raw/notsofar")
OUT = Path("benchmark/data/notsofar_joined")
GAP_S, SR, MIN_SPEAKERS, MAX_FILES = 2.0, 16000, 9, 30


def download() -> None:
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith(ROOT)]
    for m in sorted({f.split("/")[4] for f in files}):
        mine = [f for f in files if f.split("/")[4] == m]
        sc = sorted(f for f in mine if f.split("/")[5].startswith("sc_") and f.endswith("ch0.wav"))
        for f in sc[:1] + [f for f in mine if f.endswith("gt_transcription.json")]:
            hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)


def meetings() -> dict:
    out = {}
    for mdir in sorted((RAW / ROOT).iterdir()):
        wavs, gt = sorted(mdir.glob("sc_*/ch0.wav")), mdir / "gt_transcription.json"
        if wavs and gt.exists():
            segs = [(float(s["start_time"]), float(s["end_time"]), str(s["speaker_id"])) for s in json.loads(gt.read_text())]
            out[mdir.name] = (wavs[0], segs)
    return out


def build() -> None:
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    (OUT / "rttm").mkdir(parents=True, exist_ok=True)
    mt = meetings()
    spk = {i: {k for *_, k in segs} for i, (_, segs) in mt.items()}
    free = sorted(spk, key=lambda i: (-len(spk[i]), i))
    made = []
    while free and len(made) < MAX_FILES:
        group = [free.pop(0)]
        have = set(spk[group[0]])
        while len(have) < MIN_SPEAKERS and len(group) < 3:
            cand = [i for i in free if not (spk[i] & have)]
            if not cand:
                break
            nxt = max(cand, key=lambda i: (len(spk[i]), i))
            free.remove(nxt)
            group.append(nxt)
            have |= spk[nxt]
        if len(have) < MIN_SPEAKERS:
            continue
        audio, segs, t = [], [], 0.0
        for i in group:
            x, sr = sf.read(mt[i][0], always_2d=True)
            x = x.mean(1)
            if sr != SR:
                x = ss.resample_poly(x, SR, sr)
            x = x.astype(np.float32)
            segs += [(s + t, e + t, k) for s, e, k in mt[i][1] if e > s]
            audio += [x, np.zeros(int(GAP_S * SR), dtype=np.float32)]
            t += len(x) / SR + GAP_S
        x = np.concatenate(audio[:-1])
        fid = "join_" + "_".join(i.replace("MTG_", "") for i in group)
        sf.write(OUT / "audio" / f"{fid}.flac", x, SR, subtype="PCM_16")
        (OUT / "rttm" / f"{fid}.rttm").write_text("".join(
            f"SPEAKER {fid} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n" for s, e, k in sorted(segs)))
        made.append({"id": fid, "audio": f"audio/{fid}.flac", "rttm": f"rttm/{fid}.rttm", "duration": len(x) / SR,
                     "n_speakers": len(have), "meetings": group})
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made))
    print(f"{len(made)} files, {sum(r['duration'] for r in made) / 3600:.1f} h -> {OUT}")


if __name__ == "__main__":
    {"download": download, "build": build}[sys.argv[1]]()
