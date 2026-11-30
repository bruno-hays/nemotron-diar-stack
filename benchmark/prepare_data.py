"""Fetch the three benchmark sets into benchmark/data/<set>/{audio, rttm, manifest.jsonl}.

    python benchmark/prepare_data.py earnings21        # from Rev's public repository (needs git and ffmpeg)
    python benchmark/prepare_data.py notsofar_joined   # from Hugging Face
    python benchmark/prepare_data.py synth             # from Hugging Face

Manifest rows: id, audio, rttm (paths relative to the set folder), duration, n_speakers, and per set fields.
"""

import json
import subprocess
import sys
from pathlib import Path

import soundfile as sf

DATA = Path("benchmark/data")
HF_SETS = {"notsofar_joined": "BrunoHays/notsofar1-joined-9-10-speakers",
           "synth": "BrunoHays/librispeech-10-14-speakers-synthetic"}
EARNINGS21_GIT = "https://github.com/revdotcom/speech-datasets.git"
EARNINGS21_COMMIT = "c05ab6fd8b4b627d123c922a22a39e993dd37635"  # revdotcom/speech-datasets, 2026-05-29


def earnings21() -> None:
    """Earnings-21 (Rev.com, CC BY-SA 4.0): 44 earnings calls, 39 h, 2 to 20 speakers. Not in the model's
    training data. References come from Rev's transcripts (speaker turns, little overlap annotated)."""
    raw, out = DATA / "raw/speech-datasets", DATA / "earnings21"
    if not raw.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", EARNINGS21_GIT, str(raw)], check=True)
        subprocess.run(["git", "-C", str(raw), "sparse-checkout", "set", "earnings21/rttms", "earnings21/media"], check=True)
        subprocess.run(["git", "-C", str(raw), "checkout", EARNINGS21_COMMIT or "HEAD"], check=True)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "rttm").mkdir(parents=True, exist_ok=True)
    recs = []
    for src in sorted((raw / "earnings21/rttms").glob("*.rttm")):
        fid, mp3 = f"e21_{src.stem}", raw / "earnings21/media" / f"{src.stem}.mp3"
        wav = out / "audio" / f"{fid}.wav"
        if not wav.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp3), "-ac", "1", "-ar", "16000",
                            "-c:a", "pcm_s16le", str(wav)], check=True)
        spk: dict[str, float] = {}
        lines = []
        for line in src.read_text().splitlines():
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER" and float(p[4]) > 0:
                s, d, k = float(p[3]), float(p[4]), p[7]
                spk[k] = spk.get(k, 0.0) + d
                lines.append((s, s + d, k))
        (out / "rttm" / f"{fid}.rttm").write_text("".join(
            f"SPEAKER {fid} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n" for s, e, k in sorted(lines)))
        recs.append({"id": fid, "audio": f"audio/{fid}.wav", "rttm": f"rttm/{fid}.rttm",
                     "duration": sf.info(wav).duration, "n_speakers": len(spk)})
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"{len(recs)} files, {sum(r['duration'] for r in recs) / 3600:.1f} h -> {out}")


def from_hub(name: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(HF_SETS[name], repo_type="dataset", local_dir=DATA / name)
    print(f"{HF_SETS[name]} -> {DATA / name}")


if __name__ == "__main__":
    name = sys.argv[1]
    earnings21() if name == "earnings21" else from_hub(name)
