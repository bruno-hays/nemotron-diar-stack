"""Public entry point: `StackedDiarizer`."""

from pathlib import Path

import numpy as np
import soundfile as sf

from nemotron_diar_stack.latency import LATENCIES
from nemotron_diar_stack.stack import OUT_S, single_walk, stacked_walk

MODEL_REPO = "nvidia/Nemotron-3-Diarization"
MODEL_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"  # the weights all published numbers were run with
MODEL_FILE = "Nemotron-3-Diarization.nemo"
SR = 16000

Segment = tuple[float, float, str]  # start s, end s, speaker label


def pick_device(name: str | None) -> str:
    import torch

    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(device: str | None = None, path: str | None = None):
    """Nemotron 3 Diarization at the pinned revision (or a local .nemo file)."""
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import SortformerEncLabelModel

    path = path or hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION)
    return SortformerEncLabelModel.restore_from(path, map_location=pick_device(device)).eval()


def probs_to_segments(probs: np.ndarray, frame_s: float = OUT_S, threshold: float = 0.5) -> list[Segment]:
    """(frames, channels) probabilities -> segments; a channel is active above `threshold`, no smoothing."""
    segs: list[Segment] = []
    active = probs > threshold
    for k in range(active.shape[1]):
        col = np.concatenate([[False], active[:, k], [False]])
        edges = np.flatnonzero(col[1:] != col[:-1])
        for s, e in zip(edges[::2], edges[1::2], strict=True):
            segs.append((round(s * frame_s, 3), round(e * frame_s, 3), f"spk{k}"))
    return sorted(segs)


def write_rttm(path: str | Path, uri: str, segs: list[Segment]) -> None:
    lines = [f"SPEAKER {uri} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>" for s, e, k in sorted(segs)]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


class StackedDiarizer:
    """Nemotron 3 Diarization, streamed, with a second copy for speakers 8 to 14.

    >>> d = StackedDiarizer(latency="4.64s")
    >>> d.diarize("meeting.wav")  # [(start, end, "spk0"), ...]

    `stack=False` gives the plain model (8 speakers at most), streamed the same way.
    The whole file is given at once, but every output frame depends only on the audio up to its chunk plus
    the right context: this is how NeMo itself simulates streaming.
    """

    def __init__(self, latency: str = "4.64s", device: str | None = None, stack: bool = True, model=None):
        if latency not in LATENCIES:
            raise ValueError(f"latency must be one of {sorted(LATENCIES)}")
        self.model = model if model is not None else load_model(device)
        LATENCIES[latency].apply(self.model)
        self.latency, self.stack = latency, stack

    def probabilities(self, audio: np.ndarray, info: dict | None = None) -> np.ndarray:
        """Speaker probabilities, (10 ms frames, 14 channels) or (frames, 8) with stack=False. 16 kHz mono."""
        return stacked_walk(self.model, audio, info) if self.stack else single_walk(self.model, audio)

    def diarize(self, audio: str | Path | np.ndarray, info: dict | None = None) -> list[Segment]:
        if not isinstance(audio, np.ndarray):
            audio, sr = sf.read(str(audio), dtype="float32", always_2d=True)
            if sr != SR:
                raise ValueError(f"expected {SR} Hz audio, got {sr} (resample first, e.g. ffmpeg -ar 16000)")
            audio = audio.mean(1)
        return probs_to_segments(self.probabilities(audio, info))
