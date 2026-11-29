---
license: cc-by-4.0
language:
- en
task_categories:
- voice-activity-detection
tags:
- speaker-diarization
- synthetic
- many-speakers
pretty_name: LibriSpeech conversations, 10 to 14 speakers
size_categories:
- n<1K
configs:
- config_name: default
  data_dir: audio
---

# LibriSpeech conversations, 10 to 14 speakers

27 synthetic conversations (6.8 h) between 10, 12 or 14 LibriSpeech readers who all talk equally from start to
end, in three acoustic conditions. Built to test speaker diarization systems on more than 8 speakers, the limit of
NVIDIA's [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), in a setting where every
speaker matters.

## Why

In real recordings with many people, a few usually do most of the talking. Here every speaker has the same share
of speech and keeps coming back, which is the hardest case for a system with a fixed number of outputs. The
three conditions separate what comes from the number of speakers from what comes from the audio.

## How it was built

Script: [`benchmark/build/synth.py`](https://github.com/bruno-hays/nemotron-diar-stack/blob/main/benchmark/build/synth.py).
It rebuilds these exact files from LibriSpeech test-clean.

- Speakers: 10, 12 or 14 of the 40 readers of LibriSpeech test-clean, drawn with a fixed seed (3 draws per size).
- Length: 5 minutes per 4 speakers (12.5, 15 and 17.5 minutes).
- Turns: speakers take turns in random order, never twice in a row.
- Conditions:
  - `long_clean`: one utterance per turn, 0.3 s pauses, no overlap, clean audio.
  - `long_room`: the same turns in a harsh simulated room (exponentially decaying noise impulse response,
    T60 0.5 s) plus white noise at 15 dB SNR. A stress test, not a model of a real room.
  - `short_ovl_room`: turns cut to 1 to 3 s, 0.2 s pauses, 30% of turns start 0.5 to 1.5 s before the previous
    one ends; same room and noise.
- References: utterance extents trimmed by an energy gate (35 dB under the loudest 20 ms frame, pauses over
  0.3 s are not speech); short turns are whole crops.

## Files

- `audio/<id>.flac`: 16 kHz mono, 16 bit. Ids are `<condition>_dense<speakers>_s<draw>`.
- `rttm/<id>.rttm`: reference speaker segments (LibriSpeech speaker ids).
- `manifest.jsonl`: `id`, `audio`, `rttm`, `duration` (s), `n_speakers`, `cond`, `seed`.

## Caveats

- Read speech with no interaction: easier than meetings in clean audio, harder in the simulated room.
- When a reader runs out of utterances, their utterances are reused in order (same voice, repeated text).

## License and attribution

CC BY 4.0, as LibriSpeech (Panayotov et al., "LibriSpeech: an ASR corpus based on public domain audio books",
ICASSP 2015, [OpenSLR 12](https://www.openslr.org/12)).
