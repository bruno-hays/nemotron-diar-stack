# Reproducing the results

Everything runs from the repository root. Outputs: `benchmark/data/` (audio), `benchmark/runs/` (system RTTMs),
`benchmark/results/` (one CSV per set and system, already filled with our runs).

Our runs: one V100S (32 GB), NeMo 3.1.0 (commit in `pyproject.toml`), torch 2.14.1+cu126, Nemotron 3 Diarization
revision `52a43267`.

## 1. Environment

```bash
uv venv && uv pip install -e ".[benchmark]"
```

eDIAR, DiariZen and pyannote each need their own virtualenv (versions in the scripts' docstrings).

## 2. Data

```bash
python benchmark/prepare_data.py earnings21        # 44 calls, 39 h, from Rev's public repository (git, ffmpeg)
python benchmark/prepare_data.py notsofar_joined   # 28 recordings, 5.6 h, from Hugging Face
python benchmark/prepare_data.py synth             # 27 recordings, 6.8 h, from Hugging Face
```

| Set | Source | License | Speakers |
|---|---|---|---|
| `earnings21` | [Earnings-21](https://github.com/revdotcom/speech-datasets) (Rev.com), read directly | CC BY-SA 4.0 | 2 to 20; results use the 31 calls with 9 or more |
| `notsofar_joined` | [BrunoHays/notsofar1-joined-9-10-speakers](https://huggingface.co/datasets/BrunoHays/notsofar1-joined-9-10-speakers), built from NOTSOFAR-1 eval | CC BY 4.0 | 9 to 10 |
| `synth` | [BrunoHays/librispeech-10-14-speakers-synthetic](https://huggingface.co/datasets/BrunoHays/librispeech-10-14-speakers-synthetic), built from LibriSpeech test-clean | CC BY 4.0 | 10, 12, 14 |

How the two published sets were made, and why: their dataset cards, and the scripts in `benchmark/build/`, which
rebuild them byte for byte from NOTSOFAR-1 and LibriSpeech.

## 3. Systems

```bash
# Nemotron alone and two copies (this package), at the two latencies of the write-up
for lat in 1.04s 4.64s; do
  for s in earnings21 notsofar_joined synth; do
    python benchmark/systems/nemotron.py $s --latency $lat --single
    python benchmark/systems/nemotron.py $s --latency $lat
  done
done
# eDIAR (on Earnings-21 only the calls with 9+ speakers were run)
../eDIAR/.venv/bin/python benchmark/systems/ediar.py earnings21 --ediar ../eDIAR --min-speakers 9
../eDIAR/.venv/bin/python benchmark/systems/ediar.py notsofar_joined --ediar ../eDIAR
../eDIAR/.venv/bin/python benchmark/systems/ediar.py synth --ediar ../eDIAR
# offline references
../DiariZen/.venv/bin/python benchmark/systems/diarizen.py <set>
<pyannote venv>/bin/python benchmark/systems/pyannote.py <set>
```

All runners take `--shard i/n` or are resumable, so several processes can share one GPU. At 1.04 s, Nemotron
alone runs at about 0.1 x real time on a V100S, two copies about twice that once the second copy has started,
eDIAR about 0.2 to 0.3 x.

## 4. Scores

```bash
for s in earnings21 notsofar_joined synth; do for sys in nemotron_1.04s stack_1.04s ediar_1.04s diarizen pyannote_c1; do
  python benchmark/score.py $s $sys; done; done
python benchmark/tables.py                              # the tables of the write-up
python benchmark/leak.py synth stack_1.04s --split 7 --by cond   # late speakers' speech taken by copy A
```

DER is pooled over reference speech time (a long file weighs more), collar 0, overlapped speech scored
(pyannote.metrics). Earnings-21 tables keep the calls with 9 or more reference speakers.

## Notes

- Earnings-21 references come from Rev's transcripts: speaker turns, little overlap annotated.
- NOTSOFAR-1 references are segment-level (they include short pauses), which inflates missed speech for every
  system alike.
- eDIAR was run with the authors' defaults (`low_latency`, streaming) and not tuned.
- DiariZen weights are CC BY-NC 4.0 (non-commercial); pyannote community-1 is gated on Hugging Face.
