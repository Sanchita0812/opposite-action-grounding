import argparse
import hashlib
import importlib.metadata as md
import json
import os
import random
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor

import tai_hooks
from run_env import code_hashes, environment
from vision_process import process_vision_info

SYSTEM_PROMPT = "You are a video analysis expert."

QUESTION_TEMPLATE = """Given a video and a query "[EVENT]", determine whether the video contains a segment that is relevant to the query.

**If a relevant segment exists**, output your thought process within the <think> </think> tags, including analysis with specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.
Then, provide the start and end times (in seconds, precise to two decimal places) within the <answer> </answer> tags.
For example: <answer>12.54 to 17.83</answer>. Finally, provide "<correction>NIL</correction>".

**If no relevant segment exists**, output your thought process within the <think> </think> tags, including analysis with specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.
Then, state explicitly that the video does not contain a relevant segment and explain why you think so within the <answer> </answer> tags.
Finally, based on the given video and query, output a corrected query that is likely to be relevant query to the video within the <correction> </correction> tags.
"""

# "plain": the short prompt fixed in the log of 2026-11-11 (pre-registration), for Qwen3-VL's supplementary run
PROMPTS = {"rarft": lambda q: QUESTION_TEMPLATE.replace("[EVENT]", q),
           "plain": lambda q: (f'When does the event "{q}" happen in the video? Answer with the start and end time in '
                               'seconds, like "12.5 to 17.0". If it does not happen in the video, answer "not present".')}

STOP_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>, as in RA-RFT's vllm_infer.py

ROOT = os.environ["TR_ROOT"]  # holds TimeLens/, rarft/, logs/ and runs/
parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True)
parser.add_argument("--model_tag", required=True)
parser.add_argument("--model_revision", required=True)
parser.add_argument("--dataset", default="hi-charades", help="run name; hi-charades-smoke for checks")
parser.add_argument("--anno", default=f"{ROOT}/rarft/hi_vtg_charades.json")
parser.add_argument("--video_dir", default=f"{ROOT}/TimeLens/data/TimeLens-Bench/videos/charades")
parser.add_argument("--out_dir", default=f"{ROOT}/runs")
parser.add_argument("--hf_repo", required=True)
parser.add_argument("--upload_every", type=int, default=180, help="seconds between pushes")
parser.add_argument("--total_pixels", type=int, default=3584 * 28 * 28)
parser.add_argument("--min_pixels", type=int, default=16 * 28 * 28)
parser.add_argument("--max_new_tokens", type=int, default=512)
parser.add_argument("--batch_size", type=int, default=8, help="RA-RFT's own; it may change spans slightly")
parser.add_argument("--limit", type=int, default=0, help="first N items only, for a check run")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_workers", type=int, default=4)
parser.add_argument("--attn", default="sdpa", help="RA-RFT used vLLM; our GPU host ships only flash-attn 4")
parser.add_argument("--video_map", default="", help="item key -> video file to show instead (control run)")
parser.add_argument("--reverse_frames", action="store_true", help="show every video played backwards")
parser.add_argument("--tai_profile", default="", help="TAI profile json: inject the forward-minus-reversed state")
parser.add_argument("--tai_beta", type=float, default=None)
parser.add_argument("--prompt", choices=sorted(PROMPTS), default="rarft")
parser.add_argument("--keys", default="", help="json list of item keys: run only these (whole batches of an earlier run)")
args = parser.parse_args()
TAI = bool(args.tai_profile)
assert not (TAI and args.reverse_frames), "TAI reverses the frames itself; --reverse_frames would flip tau's sign"
assert TAI == (args.tai_beta is not None), "--tai_profile and --tai_beta go together"
QWEN3 = "qwen3" in args.model_path.lower()
if QWEN3:
    from qwen_vl_utils import process_vision_info as qwen_vision_info

run_name = f"{args.model_tag}/{args.dataset}"
out_path = Path(args.out_dir) / f"{run_name}.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)
api = HfApi()


def push(path, repo_path):
    api.upload_file(path_or_fileobj=str(path), path_in_repo=repo_path, repo_id=args.hf_repo,
                    repo_type="dataset", commit_message=f"{run_name}: {repo_path}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
tai_sha = sha256(args.tai_profile) if TAI else None
if out_path.exists():
    with open(out_path, encoding="utf-8") as f:
        old = [json.loads(line) for line in f if line.strip()]
    done = {next(iter(r)) for r in old}
    settings = {(v.get("tai_beta"), v.get("tai_profile_sha256")) for r in old for v in r.values()}
    assert settings <= {(args.tai_beta, tai_sha)}, f"{out_path} holds rows made with other TAI settings: {settings}"

# One item per (sample, query): HI-Charades pairs each original query with one edited query.
samples = json.loads(Path(args.anno).read_text(encoding="utf-8"))
items = []
for i, s in enumerate(samples):
    for j, q in enumerate(s["GRPO"]):
        items.append({"key": f"{i}:{j}", "video": os.path.basename(s["video"]), "query": q["q"],
                      "relevant": q["r"], "difficulty": q["difficulty"], "categories": q.get("c", []),
                      "gt_timestamp": s["timestamp"] if q["r"] else None, "duration": s["duration"]})
n_rel = sum(it["relevant"] for it in items)
print(f"{len(samples)} samples, {len(items)} items ({n_rel} relevant, {len(items) - n_rel} edited)")
missing = sorted({it["video"] for it in items if not (Path(args.video_dir) / it["video"]).exists()})
items = [it for it in items if it["video"] not in missing]
print(f"{len(missing)} videos missing from {args.video_dir}: {missing}; {len(items)} items have video")
if args.keys:
    wanted = set(json.loads(Path(args.keys).read_text(encoding="utf-8")))
    absent = wanted - {it["key"] for it in items}
    assert not absent, f"{len(absent)} listed keys are not items with video, e.g. {sorted(absent)[:3]}"
    items = [it for it in items if it["key"] in wanted]
    print(f"--keys: {len(items)} items")
if args.limit:
    items = items[:args.limit]
shown = json.loads(Path(args.video_map).read_text(encoding="utf-8")) if args.video_map else {}
for it in items:
    it["shown"] = shown[it["key"]] if args.video_map else it["video"]
missing_shown = sorted({it["shown"] for it in items if not (Path(args.video_dir) / it["shown"]).exists()})
assert not missing_shown, f"{len(missing_shown)} mapped videos missing, e.g. {missing_shown[:3]}"
if all(it["key"] in done for it in items):
    print(f"all {len(items)} items already done in {out_path}; nothing to run, manifest left as it is")
    raise SystemExit(0)
if TAI:
    tai_src, tai_weights, tai_clipped = tai_hooks.load_profile(args.tai_profile, args.model_tag, args.model_revision)
env, pip_freeze = environment()
manifest_path = out_path.with_suffix(".manifest.json")
if not manifest_path.exists():  # a resumed run keeps the record of the sessions before this one
    try:
        hf_hub_download(args.hf_repo, f"runs/{run_name}.manifest.json", repo_type="dataset",
                        local_dir=Path(args.out_dir).parent)
    except EntryNotFoundError:
        pass
earlier = []
if manifest_path.exists() and done:
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    earlier = old_manifest.get("earlier_sessions", []) + [
        {**{k: old_manifest.get(k) for k in ("started_utc", "host", "code_sha256", "n_done_at_start")},
         "gpus": old_manifest.get("environment", {}).get("gpus"),
         "pip_freeze_sha256": old_manifest.get("environment", {}).get("pip_freeze_sha256")}]

manifest = {
    "run": run_name, "model_path": args.model_path, "model_revision": args.model_revision,
    "anno": args.anno, "anno_sha256": sha256(args.anno),
    "rarft_commit": Path(ROOT, "logs/rarft_commit.txt").read_text().strip(),
    "vision_process_sha256": sha256(Path(__file__).with_name("vision_process.py")),
    "video_dir": args.video_dir, "missing_videos": missing, "n_items": len(items), "limit": args.limit,
    "keys": args.keys, "keys_sha256": sha256(args.keys) if args.keys else None,
    "n_done_at_start": len(done), "earlier_sessions": earlier,
    "video_map": args.video_map, "video_map_sha256": sha256(args.video_map) if args.video_map else None,
    "reverse_frames": args.reverse_frames, "prompt": args.prompt, "prompt_text": PROMPTS[args.prompt]("[EVENT]"),
    "total_pixels": args.total_pixels, "min_pixels": args.min_pixels,
    "fps": "2.0 (qwen-vl-utils default)" if QWEN3 else "2.0 (vision_process.py default)",
    "frame_loader": "qwen-vl-utils, image_patch_size 16" if QWEN3 else "RA-RFT vision_process.py",
    "decoding": f"greedy, max_new_tokens={args.max_new_tokens}, repetition_penalty=1.0, stop ids {STOP_IDS}",
    "dtype": "bfloat16", "batch_size": args.batch_size, "attn_implementation": args.attn, "seed": args.seed,
    "versions": {p: md.version(p) for p in ("transformers", "torch", "torchvision", "decord", "accelerate")},
    "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname(),
    "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "environment": env,
    "code_sha256": code_hashes(__file__, Path(__file__).with_name("tai_hooks.py"), Path(__file__).with_name("run_env.py"),
                               Path(__file__).with_name("vision_process.py")),
    "tai": None if not TAI else {
        "method": "our extension of Temporal Activation Injection (Before It Fades, github.com/Youngwoo-git/Before-It-Fades, "
                  f"commit {tai_hooks.TAI_COMMIT}) to free-form generation, which the released code does not cover: "
                  "injected at the prompt's last token in the prefill only, reaching the answer through the cache",
        "profile": args.tai_profile, "profile_sha256": tai_sha, "src_layer": tai_src, "beta": args.tai_beta,
        "last_layer_clipped": tai_clipped,
        "injected_layers": [l for l in range(tai_src + 1, len(tai_weights)) if tai_weights[l] > 1e-6],
        "tau": "h(frames as shown) - h(frames reversed), last prompt token"},
}
manifest_path.write_text(json.dumps(manifest, indent=1))
push(manifest_path, f"runs/{args.model_tag}/{args.dataset}.manifest.json")
freeze_path = out_path.with_suffix(".pip_freeze.txt")
freeze_path.write_text(pip_freeze)
push(freeze_path, f"runs/{args.model_tag}/{args.dataset}.pip_freeze.txt")
print(json.dumps(manifest, indent=1))

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
model = AutoModelForImageTextToText.from_pretrained(
    args.model_path, dtype=torch.bfloat16, attn_implementation=args.attn, device_map="auto"
).eval()
# Frames arrive already resized by vision_process.py; vLLM's processor would leave them as they are.
processor = AutoProcessor.from_pretrained(args.model_path, padding_side="left", do_resize=False)
video_pad_id = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
assert video_pad_id != processor.tokenizer.unk_token_id, "no <|video_pad|> token in this tokenizer"
assert [processor.tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")] == STOP_IDS, \
    "this tokenizer's stop tokens differ from RA-RFT's ids"
PATCH = 32 if QWEN3 else 28  # pixels per visual token side after merging: 16 x 2 for Qwen3-VL, 14 x 2 for Qwen2.5-VL
# use_cache: both checkpoints ship use_cache=false from training, which would recompute every step.
GENERATE = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                max_new_tokens=args.max_new_tokens, eos_token_id=STOP_IDS,
                pad_token_id=processor.tokenizer.pad_token_id, use_cache=True)
assert getattr(model.generation_config, "prefill_chunk_size", None) is None, "TAI injects at a single prefill pass"
if TAI:
    assert len(tai_weights) == len(tai_hooks.decoder_layers(model)), "profile and model differ in layer count"

items = [it for it in items if it["key"] not in done]
items.sort(key=lambda it: (it["shown"], it["key"]))  # a video's queries share a batch where they can
batches = [items[k:k + args.batch_size] for k in range(0, len(items), args.batch_size)]
print(f"{len(done)} already done; {len(items)} to run in {len(batches)} batches")


class Batches(Dataset):
    def __len__(self):
        return len(batches)

    def __getitem__(self, b):
        frames = {}
        texts, videos, fps, metas, kws = [], [], [], [], []
        for it in batches[b]:
            if it["shown"] not in frames:
                ele = {"type": "video", "video": str(Path(args.video_dir) / it["shown"]),
                       "total_pixels": args.total_pixels, "min_pixels": args.min_pixels}
                if QWEN3:
                    _, v, kw = qwen_vision_info([{"role": "user", "content": [ele]}], image_patch_size=16,
                                                return_video_kwargs=True, return_video_metadata=True)
                    tensor, meta = v[0]
                    sample_fps = len(meta["frames_indices"]) * meta["fps"] / meta["total_num_frames"]
                    frames[it["shown"]] = (tensor.flip(0) if args.reverse_frames else tensor, sample_fps, meta, kw)
                else:
                    _, v, kw = process_vision_info([[{"role": "user", "content": [ele]}]], return_video_kwargs=True)
                    frames[it["shown"]] = (v[0].flip(0) if args.reverse_frames else v[0], kw["fps"][0], None, None)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "video"},
                    {"type": "text", "text": PROMPTS[args.prompt](it["query"])},
                ]},
            ]
            texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            tensor, f, meta, kw = frames[it["shown"]]
            videos.append(tensor)
            fps.append(f)
            metas.append(meta)
            kws.append(kw)
        def encode(clips):
            if QWEN3:
                assert all(k == kws[0] for k in kws), f"frame loader settings differ inside a batch: {kws}"
                return processor(text=texts, videos=clips, video_metadata=metas, padding=True, return_tensors="pt",
                                 **kws[0])
            return processor(text=texts, videos=clips, fps=fps, padding=True, return_tensors="pt")
        inputs = encode(videos)
        rev = None
        if TAI:  # the same batch with every clip played backwards; only the pixels may differ
            rev = encode([v.flip(0) for v in videos])
            tai_hooks.aligned(inputs, rev)
        return {"inputs": inputs, "items": batches[b], "shapes": [list(v.shape) for v in videos], "fps": fps,
                "pixel_rev": None if rev is None else rev["pixel_values_videos"], "batch": b}


# With TAI each batch also carries the reversed pixels, so fewer batches wait in memory.
loader = DataLoader(Batches(), batch_size=1, shuffle=False, num_workers=args.num_workers,
                    prefetch_factor=(1 if TAI else 2) if args.num_workers else None, collate_fn=lambda x: x[0])
last_push, n_new, n_cut, t0 = time.time(), 0, 0, time.time()
with open(out_path, "a", encoding="utf-8") as fout:
    for data in loader:
        inputs = data["inputs"].to("cuda", non_blocking=True)
        n_vis = (inputs["input_ids"] == video_pad_id).sum(1).tolist()
        # One token per 2 frames x PATCH x PATCH pixels. A mismatch means the processor resized.
        want = [t // 2 * (h // PATCH) * (w // PATCH) for t, _, h, w in data["shapes"]]
        assert n_vis == want, f"visual tokens {n_vis} != expected {want}"
        tau_rel = [None] * len(data["items"])
        if TAI:
            rev_inputs = {**inputs, "pixel_values_videos": data["pixel_rev"].to("cuda", non_blocking=True)}
            h_rev = tai_hooks.reverse_states(model, rev_inputs, tai_src)
            with tai_hooks.inject(model, tai_src, h_rev, tai_weights, args.tai_beta) as st:
                out = model.generate(**inputs, **GENERATE)
            tau_rel = st["tau_rel"]
        else:
            out = model.generate(**inputs, **GENERATE)
        new = out[:, inputs["input_ids"].shape[1]:]
        texts = processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        is_stop = torch.isin(new, torch.tensor(STOP_IDS, device=new.device))
        stopped = is_stop.any(1).tolist()
        n_tok = torch.where(is_stop.any(1), is_stop.int().argmax(1) + 1, new.shape[1]).tolist()
        for it, text, nv, shape, f, ok, nt, tr in zip(data["items"], texts, n_vis, data["shapes"], data["fps"],
                                                      stopped, n_tok, tau_rel):
            fout.write(json.dumps({it["key"]: {
                **{k: it[k] for k in ("video", "shown", "query", "relevant", "difficulty", "categories",
                                      "gt_timestamp", "duration")},
                "output": text, "n_new_tokens": nt, "hit_max_tokens": not ok,
                "n_visual_tokens": nv, "frames_tchw": shape, "sample_fps": f,
                "batch": [manifest["started_utc"], data["batch"]],  # rows sharing this pair shared a forward pass
                **({"tai_tau_rel": tr, "tai_beta": args.tai_beta, "tai_profile_sha256": tai_sha} if TAI else {}),
            }}) + "\n")
            n_new += 1
            n_cut += not ok
            answer = re.search(r"<answer>(.*?)</answer>", text, re.S)
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {len(done) + n_new}/{len(done) + len(items)} | "
                  f"{it['shown']} ({it['difficulty']}) | {it['query']!r} -> "
                  f"{' '.join((answer.group(1) if answer else text).split())[:110]}", flush=True)
        if time.time() - last_push > args.upload_every:
            fout.flush()
            push(out_path, f"runs/{run_name}.jsonl")
            rate = n_new / (time.time() - t0)
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {len(done) + n_new}/{len(done) + len(items)} done, "
                  f"{n_cut} hit the token limit, {rate:.2f} items/s, pushed", flush=True)
            last_push = time.time()
push(out_path, f"runs/{run_name}.jsonl")
print(f"finished {run_name}: {len(done) + n_new} rows, {n_cut} new rows hit the token limit", flush=True)
