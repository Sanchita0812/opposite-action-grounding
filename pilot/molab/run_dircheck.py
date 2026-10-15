import argparse
import importlib.metadata as md
import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor

from vision_process import process_vision_info, process_vision_info_v3

SYSTEM_PROMPT = "You are a video analysis expert."  # as in run_rarft.py
QUESTION = "Which of these happens in this video clip?\nA. {A}\nB. {B}\nAnswer with the letter only."
QUESTION_YN = "Does this video clip show the following action: {action}?\nAnswer yes or no."

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True)
parser.add_argument("--model_tag", required=True)
parser.add_argument("--model_revision", required=True)
parser.add_argument("--items", required=True)
parser.add_argument("--dataset", default="charades-vneg-dircheck")
parser.add_argument("--video_dir", default="/home/marimo/tr/TimeLens/data/TimeLens-Bench/videos/charades")
parser.add_argument("--out_dir", default="/home/marimo/tr/runs")
parser.add_argument("--hf_repo", default="xbastille/tr-runs")
parser.add_argument("--upload_every", type=int, default=180)
parser.add_argument("--total_pixels", type=int, default=3584 * 28 * 28)
parser.add_argument("--min_pixels", type=int, default=16 * 28 * 28)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--num_workers", type=int, default=2)
parser.add_argument("--attn", default="sdpa")
parser.add_argument("--reverse_frames", action="store_true", help="show every clip played backwards")
parser.add_argument("--question", choices=("two_way", "yes_no"), default="two_way")
args = parser.parse_args()
QWEN3 = "qwen3" in args.model_path.lower()
YES_NO = args.question == "yes_no"
if QWEN3:
    from qwen_vl_utils import process_vision_info as qwen_vision_info

run_name = f"{args.model_tag}/{args.dataset}"
out_path = Path(args.out_dir) / f"{run_name}.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)
api = HfApi()


def push(path, repo_path):
    api.upload_file(path_or_fileobj=str(path), path_in_repo=repo_path, repo_id=args.hf_repo,
                    repo_type="dataset", commit_message=f"{run_name}: {repo_path}")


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

items = json.loads(Path(args.items).read_text(encoding="utf-8"))
keys = sorted(items)[:args.limit] if args.limit else sorted(items)
missing = sorted({items[k]["shown"] for k in keys if not (Path(args.video_dir) / items[k]["shown"]).exists()})
assert not missing, f"{len(missing)} videos missing, e.g. {missing[:3]}"
if all(k in done for k in keys):
    print(f"all {len(keys)} items already done in {out_path}; nothing to run, manifest left as it is")
    raise SystemExit(0)
manifest = {
    "run": run_name, "model_path": args.model_path, "model_revision": args.model_revision, "items": args.items,
    "n_items": len(keys), "question": QUESTION_YN if YES_NO else QUESTION, "system_prompt": SYSTEM_PROMPT,
    "frame_loader": "qwen-vl-utils, image_patch_size 16" if QWEN3 else
                    "RA-RFT vision_process.py, process_vision_info_v3 for clips, process_vision_info for whole videos",
    "fps": "2.0", "total_pixels": args.total_pixels, "min_pixels": args.min_pixels, "dtype": "bfloat16",
    "batch_size": args.batch_size, "attn_implementation": args.attn,
    "scoring": "log-sum-exp of next-token logits of 'Yes', 'yes' against 'No', 'no'" if YES_NO
               else "next-token logits of 'A' and 'B'",
    "reverse_frames": args.reverse_frames,
    "frame_size": "per item, from the item list" if any("resized_height" in items[k] for k in keys) else "from the pixel budget",
    "versions": {p: md.version(p) for p in ("transformers", "torch", "torchvision", "decord", "accelerate")},
    "gpu": torch.cuda.get_device_name(0), "host": f"molab {socket.gethostname()}",
    "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
manifest_path = out_path.with_suffix(".manifest.json")
manifest_path.write_text(json.dumps(manifest, indent=1))
push(manifest_path, f"runs/{args.model_tag}/{args.dataset}.manifest.json")
print(json.dumps(manifest, indent=1))

model = AutoModelForImageTextToText.from_pretrained(
    args.model_path, dtype=torch.bfloat16, attn_implementation=args.attn, device_map="auto").eval()
processor = AutoProcessor.from_pretrained(args.model_path, padding_side="left", do_resize=False)
tok = processor.tokenizer
letter_ids = [tok.convert_tokens_to_ids(x) for x in ("A", "B")]
assert tok.unk_token_id not in letter_ids and len(set(letter_ids)) == 2, f"letter tokens {letter_ids}"
if YES_NO:
    yes_ids, no_ids = ([tok.convert_tokens_to_ids(x) for x in w] for w in (("Yes", "yes"), ("No", "no")))
    assert tok.unk_token_id not in yes_ids + no_ids and len(set(yes_ids + no_ids)) == 4, f"yes/no tokens {yes_ids} {no_ids}"
video_pad_id = tok.convert_tokens_to_ids("<|video_pad|>")
PATCH = 32 if QWEN3 else 28

todo = [k for k in keys if k not in done]
batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
print(f"{len(done)} already done; {len(todo)} to run in {len(batches)} batches")


class Batches(Dataset):
    def __len__(self):
        return len(batches)

    def __getitem__(self, b):
        texts, videos, fps, metas, kws = [], [], [], [], []
        for key in batches[b]:
            it = items[key]
            ele = {"type": "video", "video": str(Path(args.video_dir) / it["shown"]),
                   "total_pixels": args.total_pixels, "min_pixels": args.min_pixels}
            if it["clip"] is not None:
                ele.update(video_start=it["clip"][0], video_end=it["clip"][1])
            ele.update({k: it[k] for k in ("resized_height", "resized_width") if k in it})  # round 5b: a fixed frame size
            if QWEN3:
                _, v, kw = qwen_vision_info([{"role": "user", "content": [ele]}], image_patch_size=16,
                                            return_video_kwargs=True, return_video_metadata=True)
                tensor, meta = v[0]
                f = len(meta["frames_indices"]) * meta["fps"] / meta["total_num_frames"]
            else:
                read = process_vision_info_v3 if it["clip"] is not None else process_vision_info
                _, v, kw = read([[{"role": "user", "content": [ele]}]], return_video_kwargs=True)
                tensor, meta, f = v[0], None, kw["fps"][0]
            if args.reverse_frames:
                tensor = tensor.flip(0)
            messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                        {"role": "user", "content": [{"type": "video"},
                                                     {"type": "text", "text": QUESTION_YN.format(action=it["action"]) if YES_NO
                                                      else QUESTION.format(A=it["A"], B=it["B"])}]}]
            texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            videos.append(tensor)
            fps.append(f)
            metas.append(meta)
            kws.append(kw)
        if QWEN3:
            assert all(k == kws[0] for k in kws), f"frame loader settings differ inside a batch: {kws}"
            inputs = processor(text=texts, videos=videos, video_metadata=metas, padding=True, return_tensors="pt", **kws[0])
        else:
            inputs = processor(text=texts, videos=videos, fps=fps, padding=True, return_tensors="pt")
        return {"inputs": inputs, "keys": batches[b], "shapes": [list(v.shape) for v in videos]}


loader = DataLoader(Batches(), batch_size=1, shuffle=False, num_workers=args.num_workers,
                    prefetch_factor=2 if args.num_workers else None, collate_fn=lambda x: x[0])
last_push, n_new, n_target, t0 = time.time(), 0, 0, time.time()
with open(out_path, "a", encoding="utf-8") as fout, torch.no_grad():
    for data in loader:
        inputs = data["inputs"].to("cuda", non_blocking=True)
        n_vis = (inputs["input_ids"] == video_pad_id).sum(1).tolist()
        want = [t // 2 * (h // PATCH) * (w // PATCH) for t, _, h, w in data["shapes"]]
        assert n_vis == want, f"visual tokens {n_vis} != expected {want}"
        logits = model(**inputs, logits_to_keep=1).logits[:, -1, :].float()  # left padding: last position is the prompt end
        if YES_NO:
            pair = torch.stack([logits[:, yes_ids].logsumexp(1), logits[:, no_ids].logsumexp(1)], 1).tolist()
        else:
            pair = logits[:, letter_ids].tolist()
        for key, (s1, s2), nv, shape in zip(data["keys"], pair, n_vis, data["shapes"]):
            it = items[key]
            if YES_NO:
                choice = "yes" if s1 >= s2 else "no"
                says_target = choice == "yes"
                row = {**it, "logit_yes": s1, "logit_no": s2, "choice": choice, "says_target": says_target}
                answer = f"{it['action']!r}? -> {choice}"
            else:
                choice = "A" if s1 >= s2 else "B"
                says_target = choice == it["target_letter"]
                row = {**it, "logit_A": s1, "logit_B": s2, "choice": choice, "says_target": says_target}
                answer = (f"{it['A']!r} vs {it['B']!r} -> {it[choice]!r} "
                          f"({'the queried action' if says_target else 'the OPPOSITE'})")
            fout.write(json.dumps({key: {**row, "n_visual_tokens": nv, "frames_tchw": shape}}) + "\n")
            n_new += 1
            n_target += says_target
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {len(done) + n_new}/{len(done) + len(todo)} | {it['shown']} "
                  f"({it['tier']}) clip {it['clip'] or 'whole video'} | {answer}"
                  f"{' | clip played backwards' if args.reverse_frames else ''}", flush=True)
        if time.time() - last_push > args.upload_every:
            fout.flush()
            push(out_path, f"runs/{run_name}.jsonl")
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {len(done) + n_new}/{len(done) + len(todo)} done, "
                  f"{n_target}/{n_new} {'said yes' if YES_NO else 'picked the queried action'}, "
                  f"{n_new / (time.time() - t0):.2f} items/s, pushed", flush=True)
            last_push = time.time()
push(out_path, f"runs/{run_name}.jsonl")
print(f"finished {run_name}: {len(done) + n_new} rows, {n_target}/{n_new} new rows "
      f"{'said yes' if YES_NO else 'picked the queried action'}", flush=True)
