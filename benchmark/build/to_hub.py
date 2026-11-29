"""Package a built set with its card and upload it to the Hugging Face Hub (private by default).

    python benchmark/build/to_hub.py <set> <src_dir> <repo_id> [--public]

<src_dir> holds manifest.jsonl, audio/ (wav or flac) and rttm/. Audio is written as 16-bit FLAC (lossless).
"""

import argparse
import json
import shutil
from pathlib import Path

import soundfile as sf
from huggingface_hub import HfApi

CARDS = Path(__file__).parent / "cards"
KEEP = {"notsofar_joined": ["meetings"], "synth": ["cond", "seed"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=sorted(KEEP))
    ap.add_argument("src")
    ap.add_argument("repo")
    ap.add_argument("--stage", default="benchmark/data/hub_stage")
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()
    src, st = Path(args.src), Path(args.stage) / args.set
    shutil.rmtree(st, ignore_errors=True)
    (st / "audio").mkdir(parents=True)
    (st / "rttm").mkdir()
    rows, meta = [], []
    for line in (src / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        a = src / "audio" / Path(r["audio"]).name
        x, sr = sf.read(a, dtype="int16")
        assert sr == 16000 and x.ndim == 1
        sf.write(st / "audio" / f"{r['id']}.flac", x, sr, subtype="PCM_16")
        shutil.copy(src / "rttm" / f"{r['id']}.rttm", st / "rttm" / f"{r['id']}.rttm")
        row = {"id": r["id"], "audio": f"audio/{r['id']}.flac", "rttm": f"rttm/{r['id']}.rttm",
               "duration": round(len(x) / sr, 3), "n_speakers": r["n_speakers"], **{k: r[k] for k in KEEP[args.set]}}
        rows.append(row)
        meta.append({"file_name": f"{r['id']}.flac", **{k: v for k, v in row.items() if k not in ("audio",)},
                     "rttm_text": (st / row["rttm"]).read_text()})
    (st / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (st / "audio" / "metadata.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    shutil.copy(CARDS / f"{args.set}.md", st / "README.md")
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=st, commit_message="Initial upload")
    print(f"{len(rows)} files, {sum(r['duration'] for r in rows) / 3600:.1f} h -> https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
