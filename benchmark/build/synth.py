"""How the synthetic set was built (published as a Hugging Face dataset, see benchmark/README.md).

    curl -L https://www.openslr.org/resources/12/test-clean.tar.gz | tar xz -C benchmark/data/raw/librispeech
    python benchmark/build/synth.py   # -> benchmark/data/synth

Conversations of 10, 12 or 14 LibriSpeech test-clean readers (CC BY 4.0) with equal shares of speech, 5 min of
audio per 4 speakers (12.5 to 17.5 min), 3 draws each, in three conditions (27 files, 6.8 h):

- `long_clean`: one utterance per turn, 0.3 s pauses, no overlap, clean;
- `long_room`: the same turns in a harsh simulated room (exponentially decaying noise impulse response,
  T60 0.5 s) with white noise at 15 dB SNR;
- `short_ovl_room`: turns cut to 1 to 3 s, 0.2 s pauses, 30% of turns start 0.5 to 1.5 s before the previous
  one ends, same room and noise.

The room is a stress test, not a model of meeting audio. References are utterance extents trimmed by an energy
gate (pauses over 0.3 s are not speech); short turns are whole crops. Speaker order and turns are seeded, so the
script rebuilds the same files from the same LibriSpeech copy.
"""

import json
import random
import zlib
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

LIBRI = Path("benchmark/data/raw/librispeech/LibriSpeech/test-clean")
OUT = Path("benchmark/data/synth")
SR = 16000
CONDS = {
    "long_clean": {"short": False, "ovl": 0.0, "reverb": False, "noise": False},
    "long_room": {"short": False, "ovl": 0.0, "reverb": True, "noise": True},
    "short_ovl_room": {"short": True, "ovl": 0.3, "reverb": True, "noise": True},
}
SPEAKERS = (10, 12, 14)
SEEDS, DUR_PER_4_S = 3, 300.0


class Voices:
    def __init__(self) -> None:
        self.utts = {d.name: sorted(d.glob("*/*.flac")) for d in sorted(LIBRI.iterdir()) if d.is_dir()}
        self.cursor: dict[str, int] = {}

    def next(self, spk: str) -> np.ndarray:
        i = self.cursor.get(spk, 0)
        self.cursor[spk] = i + 1
        x, sr = sf.read(self.utts[spk][i % len(self.utts[spk])], dtype="float32")
        assert sr == SR
        return x


def speech_spans(x: np.ndarray, min_pause_s: float = 0.3) -> list[tuple[float, float]]:
    """Energy gate on 20 ms frames, 35 dB under the utterance's loudest frame; pauses under min_pause_s kept."""
    hop = int(0.02 * SR)
    n = len(x) // hop
    if n == 0:
        return []
    e = 10 * np.log10((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10)
    act = e > e.max() - 35
    spans, start = [], None
    for i, a in enumerate(np.append(act, False)):
        if a and start is None:
            start = i
        elif not a and start is not None:
            spans.append([start * 0.02, i * 0.02])
            start = None
    merged: list[list[float]] = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < min_pause_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged]


def piece(voices: Voices, spk: str, rng: random.Random, short: bool):
    x = voices.next(spk)
    spans = speech_spans(x)
    if not short or not spans:
        return x, spans
    a, b = max(spans, key=lambda s: s[1] - s[0])
    want = rng.uniform(1.0, 3.0)
    if b - a <= want:
        seg = x[int(a * SR) : int(b * SR)]
    else:
        st = rng.uniform(a, b - want)
        seg = x[int(st * SR) : int((st + want) * SR)]
    fade = int(0.01 * SR)
    seg = seg.copy()
    seg[:fade] *= np.linspace(0, 1, fade)
    seg[-fade:] *= np.linspace(1, 0, fade)
    return seg, [(0.0, len(seg) / SR)]


def degrade(x, rng, reverb: bool, noise: bool, t60=0.5, snr_db=15.0):
    y = x
    if reverb:
        n = int(t60 * SR)
        rir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        rir[0] = 4.0
        y = ss.fftconvolve(x, rir)[: len(x)]
    y = y / (np.abs(y).max() + 1e-9)
    if noise:
        y = y + rng.standard_normal(len(y)) * np.sqrt((y**2).mean() / 10 ** (snr_db / 10))
    return (0.9 * y / np.abs(y).max()).astype(np.float32)


def conversation(spk, cond, dur_s, rng, voices, buf, segs):
    t, last, first = 0.0, None, True
    pause = 0.2 if cond["short"] else 0.3
    while t < dur_s:
        s = rng.choice([k for k in spk if k != last])
        last = s
        x, spans = piece(voices, s, rng, cond["short"])
        start = t + pause
        if not first and rng.random() < cond["ovl"]:
            start = max(0.0, t - rng.uniform(0.5, 1.5))
        first = False
        i = int(start * SR)
        buf[i : i + len(x)] += x
        segs += [(start + a, start + b, s) for a, b in spans]
        t = max(t, start + len(x) / SR)
    return t


def main() -> None:
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    (OUT / "rttm").mkdir(parents=True, exist_ok=True)
    voices, recs = Voices(), []
    for cname, cond in CONDS.items():
        for n in SPEAKERS:
            for seed in range(SEEDS):
                rng = random.Random(f"s{seed}")
                pool = list(voices.utts)
                rng.shuffle(pool)  # the same people, in the same order, for every condition of a seed
                voices.cursor = {}
                dur = DUR_PER_4_S * n / 4
                buf = np.zeros(int((dur + 60) * SR), dtype=np.float32)
                segs: list = []
                t = conversation(pool[:n], cond, dur, rng, voices, buf, segs)
                x = degrade(buf[: int(t * SR)], np.random.default_rng(zlib.crc32(f"s{seed}".encode())),
                            cond["reverb"], cond["noise"])
                fid = f"{cname}_dense{n}_s{seed}"
                sf.write(OUT / "audio" / f"{fid}.flac", np.clip(x, -1, 1), SR, subtype="PCM_16")
                (OUT / "rttm" / f"{fid}.rttm").write_text("".join(
                    f"SPEAKER {fid} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n" for s, e, k in sorted(segs)))
                recs.append({"id": fid, "audio": f"audio/{fid}.flac", "rttm": f"rttm/{fid}.rttm",
                             "duration": len(x) / SR, "n_speakers": n, "cond": cname, "seed": seed})
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"{len(recs)} files, {sum(r['duration'] for r in recs) / 3600:.1f} h -> {OUT}")


if __name__ == "__main__":
    main()
