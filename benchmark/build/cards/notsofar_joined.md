---
license: cc-by-4.0
language:
- en
task_categories:
- voice-activity-detection
tags:
- speaker-diarization
- meetings
- many-speakers
pretty_name: NOTSOFAR-1 joined meetings, 9 to 10 speakers
size_categories:
- n<1K
configs:
- config_name: default
  data_dir: audio
---

# NOTSOFAR-1 joined meetings, 9 to 10 speakers

28 recordings of 12 to 18 minutes (5.6 h in all) with 9 or 10 different people, made by putting real meetings
from the [NOTSOFAR-1](https://huggingface.co/datasets/microsoft/NOTSOFAR) evaluation set end to end. Built to test
speaker diarization systems on more than 8 speakers, the limit of NVIDIA's
[Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization).

## Why

No public meeting set has 9 or more people talking in the same recording with each of them well represented.
NOTSOFAR-1 meetings have 3 to 7 participants and its speaker ids are global across meetings, so meetings with
disjoint participants can be joined into one recording with more people, with real audio and real turn-taking.
The evaluation split is not in the training data of Nemotron 3 Diarization (its model card lists NOTSOFAR-1 train
and dev only).

## How it was built

Script: [`benchmark/build/notsofar_joined.py`](https://github.com/bruno-hays/nemotron-diar-stack/blob/main/benchmark/build/notsofar_joined.py).

1. NOTSOFAR-1 eval set `240825.1_eval_full_with_GT`: for each meeting, the first single-channel far-field device
   (`sc_*`, channel 0) in name order, downmixed and resampled to 16 kHz mono.
2. References from `gt_transcription.json` segment times.
3. Meetings are sorted by number of speakers. Starting from the largest one still unused, the largest meeting
   whose participants are all different is appended (2 s of silence in between), up to 3 meetings, until the
   recording has at least 9 people. Each meeting is used once. 28 recordings result: 2 meetings each.

## Files

- `audio/<id>.flac`: 16 kHz mono, 16 bit.
- `rttm/<id>.rttm`: reference speaker segments.
- `manifest.jsonl`: `id`, `audio`, `rttm`, `duration` (s), `n_speakers`, `meetings` (the NOTSOFAR-1 meeting ids,
  in order).

## Caveats

- The groups never talk together: the first meeting's people stop before the second meeting's start, and the
  room and device may change at the join. A system that can forget old speakers is favoured.
- References are segment-level, so they include short pauses inside a segment: missed speech is overstated for
  every system compared with forced-aligned references. Confusion and speaker counts are not affected.

## License and attribution

CC BY 4.0, as NOTSOFAR-1. Audio and annotations come from NOTSOFAR-1 (Vinnikov et al., "NOTSOFAR-1 Challenge:
New Datasets, Baseline, and Tasks for Distant Meeting Transcription", Interspeech 2024,
[arXiv 2401.08887](https://arxiv.org/abs/2401.08887)); this set only cuts and joins them.
