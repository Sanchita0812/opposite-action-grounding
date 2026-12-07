import argparse
import importlib.metadata as md
import json
import os
import random
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor

from evaluation.utils import GroundingDataset
from timelens.dataset.timelens_data import DATASET_DICT
from timelens.utils import extract_time

ROOT = os.environ["TR_ROOT"]  # holds TimeLens/, rarft/, logs/ and runs/
parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True)
parser.add_argument("--model_tag", required=True)
parser.add_argument("--model_revision", required=True)
parser.add_argument("--dataset", default="charades-timelens")
parser.add_argument("--out_dir", default=f"{ROOT}/runs")
parser.add_argument("--hf_repo", required=True)
parser.add_argument("--upload_every", type=int, default=180, help="seconds between pushes")
parser.add_argument("--min_tokens", type=int, default=64)
parser.add_argument("--total_tokens", type=int, default=14336)
parser.add_argument("--fps", type=int, default=2)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_workers", type=int, default=10)
parser.add_argument("--attn", default="sdpa", help="TimeLens used flash_attention_2; our GPU host ships only flash-attn 4")
args = parser.parse_args()
args.split = "test"

run_name = f"{args.model_tag}/{args.dataset}"
out_path = Path(args.out_dir) / f"{run_name}.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)
api = HfApi()


def push(path, repo_path):
    api.upload_file(path_or_fileobj=str(path), path_in_repo=repo_path, repo_id=args.hf_repo,
                    repo_type="dataset", commit_message=f"{run_name}: {repo_path}")


# Resume: the local file wins; if the sandbox was replaced, start from the pushed copy.
if not out_path.exists():
    try:
        got = hf_hub_download(args.hf_repo, f"runs/{run_name}.jsonl", repo_type="dataset",
                              local_dir=Path(args.out_dir).parent)
        assert Path(got) == out_path, f"downloaded to {got}, expected {out_path}"
        print(f"resumed from Hugging Face copy: {out_path}")
    except EntryNotFoundError:
        print("no earlier run on Hugging Face; starting fresh")
done = set()
if out_path.exists():
    with open(out_path, encoding="utf-8") as f:
        done = {next(iter(json.loads(line))) for line in f if line.strip()}

manifest = {
    "run": run_name, "model_path": args.model_path, "model_revision": args.model_revision,
    "dataset": args.dataset, "split": args.split, "fps": args.fps, "min_tokens": args.min_tokens,
    "total_tokens": args.total_tokens, "seed": args.seed, "decoding": "greedy, max_new_tokens=512",
    "attn_implementation": args.attn,
    "timelens_commit": Path(ROOT, "logs/timelens_commit.txt").read_text().strip(),
    "versions": {p: md.version(p) for p in ("transformers", "torch", "qwen-vl-utils", "decord", "accelerate")},
    "note": "nncore (TimeLens's seed and progress-bar helper) does not build on Python 3.13; seeds set directly. Decoding is greedy, so the seed does not change outputs.",
    "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname(),
    "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
manifest_path = out_path.with_suffix(".manifest.json")
manifest_path.write_text(json.dumps(manifest, indent=1))
push(manifest_path, f"runs/{args.model_tag}/{args.dataset}.manifest.json")
print(json.dumps(manifest, indent=1))

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
model = AutoModelForImageTextToText.from_pretrained(
    args.model_path, dtype=torch.bfloat16, attn_implementation=args.attn, device_map="auto"
).eval()
processor = AutoProcessor.from_pretrained(
    args.model_path, padding_side="left", do_resize=False, trust_remote_code=True
)
video_pad_id = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
assert video_pad_id != processor.tokenizer.unk_token_id, "no <|video_pad|> token in this tokenizer"
dataset_class = DATASET_DICT[args.dataset]
annos = dataset_class.load_annos(split=args.split)
n_all = len(annos)
missing = [a["video_path"] for a in annos if not os.path.exists(a["video_path"])]
assert not missing, f"{len(missing)} videos missing, e.g. {missing[:3]}"
annos.sort(key=lambda x: x["duration"], reverse=True)


def key_of(anno):
    span = anno["span"][0] if isinstance(anno["span"][0], (list, tuple)) else anno["span"]
    return f"{os.path.basename(anno['video_path'])}>>>{anno['query']}>>>{span}"


keys = [key_of(a) for a in annos]
assert len(set(keys)) == n_all, f"duplicate keys: {n_all - len(set(keys))}"
annos = [a for a, k in zip(annos, keys) if k not in done]
print(f"{n_all} queries in {args.dataset}; {len(done)} already done; {len(annos)} to run")

loader = DataLoader(GroundingDataset(annos, processor, args), batch_size=1, shuffle=False,
                    num_workers=args.num_workers, prefetch_factor=2, pin_memory=True,
                    collate_fn=lambda x: x[0])
unit = getattr(dataset_class, "UNIT", 1.0)
last_push, n_new, n_fail, t0 = time.time(), 0, 0, time.time()
with open(out_path, "a", encoding="utf-8") as fout:
    for data in loader:
        inputs = data["inputs"].to("cuda", non_blocking=True)
        anno = data["anno"]
        output_ids = model.generate(**inputs, do_sample=False, temperature=None, top_p=None,
                                    top_k=None, max_new_tokens=512)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, output_ids)]
        answer = processor.batch_decode(trimmed, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)[0]
        raw = extract_time(answer)
        parse_ok = len(raw) != 0
        sentinel = [[anno["duration"] + 10, anno["duration"] + 20]]
        rounded = [[round(s / unit) * unit, round(e / unit) * unit] for s, e in (raw if parse_ok else sentinel)]
        fout.write(json.dumps({key_of(anno): {
            "timestamps": rounded, "answers": answer, "duration": anno["duration"],
            "parse_ok": parse_ok, "raw_timestamps": raw,
            "n_visual_tokens": int((inputs["input_ids"] == video_pad_id).sum()),
        }}) + "\n")
        n_new += 1
        n_fail += not parse_ok
        if time.time() - last_push > args.upload_every:
            fout.flush()
            push(out_path, f"runs/{run_name}.jsonl")
            rate = n_new / (time.time() - t0)
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {len(done) + n_new}/{n_all} done, "
                  f"{n_fail} parse failures, {rate:.2f} queries/s, pushed", flush=True)
            last_push = time.time()
push(out_path, f"runs/{run_name}.jsonl")
print(f"finished {run_name}: {len(done) + n_new}/{n_all} rows, {n_fail} new parse failures", flush=True)
