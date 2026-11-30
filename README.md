# nemotron-diar-stack

Speaker diarization for more than 8 speakers in real time, with two copies of NVIDIA's
[Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization). No training, no extra model, and
labels are never revised once given.

Nemotron 3 Diarization has 8 output channels, sorted by order of arrival. It keeps no speaker identity: a channel
is the position of a voice in its speaker cache, so editing the cache edits the labels. When an 8th speaker
appears, the streaming state is copied. Copy A keeps speakers 1 to 7 and erases from its memory, after every
step, what it gives to channel 8, so that channel keeps catching voices it does not hold. Copy B keeps speakers 8
to 14 and forgets speakers 1 to 7. When both claim the same speech, the more confident copy keeps it.

Write-up: [You can stack Nemotron Diarization models to increase the number of speakers](https://bruno-hays.github.io/posts/more-than-8-speakers-realtime/).

## Results

DER %, collar 0, overlapped speech scored.

| | Earnings-21, 9 to 20 speakers | Joined NOTSOFAR-1, 9 to 10 | Synthetic, 10 to 14 |
|---|---|---|---|
| Nemotron 3 Diarization alone, 4.64 s | 21.4 | 26.5 | 40.3 |
| **Two copies (this repository), 4.64 s** | **20.6** | **22.7** | **32.4** |
| eDIAR (authors' defaults), labels final after about 11 s | 21.9 | 28.0 | 46.0 |
| pyannote community-1, offline | 10.2 | 28.7 | 42.2 |
| DiariZen, offline | 11.8 | 17.0 | 36.4 |

The gain is large when the late speakers talk a lot and the audio is clean (synthetic clean: 31.5 -> 10.0), and
small in hard audio, where the base model already merges voices with 8 speakers. At 1.04 s the two copies still
win on the joined meetings (27.4 -> 24.2) and the synthetic set (40.5 -> 37.0) but lose on Earnings-21
(21.5 -> 24.3); the write-up explains why. Per-file results are in [`benchmark/results`](benchmark/results); to
reproduce them, see [`benchmark/README.md`](benchmark/README.md).

## Install

Python 3.11 or 3.12, a CUDA GPU recommended.

```bash
pip install "nemotron-diar-stack @ git+https://github.com/bruno-hays/nemotron-diar-stack"
```

This pulls NeMo at the commit the results were produced with.

## Use

```python
from nemotron_diar_stack import StackedDiarizer

d = StackedDiarizer(latency="4.64s")          # downloads the model at a pinned revision
segments = d.diarize("meeting.wav")           # 16 kHz audio -> [(start_s, end_s, "spk0"), ...]
probs = d.probabilities(audio_array)          # (10 ms frames, 14) speaker probabilities
```

```bash
nemotron-diar-stack meeting.wav --out-dir rttm/ --latency 4.64s
```

- `latency`: `0.32s`, `0.64s`, `1.04s` (the model card's settings), `4.64s` (default), `12.64s`, `30.4s`.
- `stack=False` (`--single`): the plain model, streamed the same way, 8 speakers at most.
- Up to 14 speakers. Channels `spk0` to `spk6` come from the first copy, `spk7` to `spk13` from the second.
- The whole file is passed at once, but each output frame only depends on the audio up to its chunk and the
  lookahead, as in NeMo's own streaming simulation. One stream at a time.
- Once an 8th speaker has appeared, each step runs the model twice.

## Repository layout

- `src/nemotron_diar_stack/`: the method (`stack.py`), the public API (`diarizer.py`), latency settings and CLI.
  Depends only on NeMo, torch, numpy, soundfile and huggingface_hub.
- `benchmark/`: everything needed to reproduce the results (data preparation, runners for every system compared,
  scoring, tables). Not needed to use the method.

## License

Code: Apache-2.0. The model weights are NVIDIA's, under the
[OpenMDW-1.1 license](https://huggingface.co/nvidia/Nemotron-3-Diarization). The benchmark datasets have their
own licenses (see `benchmark/README.md`).
