import argparse
import hashlib
import importlib.metadata as md
import json
import os
import random
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import decord
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.video_utils import VideoMetadata

from run_env import code_hashes, environment
from vision_process import smart_nframes

SYSTEM_PROMPT = "You are a video analysis expert."  # as in run_rarft.py; Molmo2's template has no system role
# verbatim from run_rarft.py, so the grounding protocol matches the other four models
QUESTION_TEMPLATE = """Given a video and a query "[EVENT]", determine whether the video contains a segment that is relevant to the query.

**If a relevant segment exists**, output your thought process within the <think> </think> tags, including analysis with specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.
Then, provide the start and end times (in seconds, precise to two decimal places) within the <answer> </answer> tags.
For example: <answer>12.54 to 17.83</answer>. Finally, provide "<correction>NIL</correction>".

**If no relevant segment exists**, output your thought process within the <think> </think> tags, including analysis with specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.
Then, state explicitly that the video does not contain a relevant segment and explain why you think so within the <answer> </answer> tags.
Finally, based on the given video and query, output a corrected query that is likely to be relevant query to the video within the <correction> </correction> tags.
"""
QUESTION_YN = "Does this video clip show the following action: {action}?\nAnswer yes or no."  # as in run_dircheck.py
PROMPTS = {
    "rarft": lambda q: f"{SYSTEM_PROMPT}\n{QUESTION_TEMPLATE.replace('[EVENT]', q)}",
    "native": lambda q: f"Point the start and end of the event described by the sentence {q}.",  # TimeLens2's, for Molmo2
    "plain": lambda q: (f'When does the event "{q}" happen in the video? Answer with the start and end time in seconds, '
                        'like "12.5 to 17.0". If it does not happen in the video, answer "not present".'),
}

ROOT = os.environ["TR_ROOT"]  # holds TimeLens/, rarft/, logs/ and runs/
parser = argparse.ArgumentParser()
parser.add_argument("--model_path", required=True)
parser.add_argument("--model_tag", required=True)
parser.add_argument("--model_revision", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--task", choices=("ground", "yes_no"), required=True)
parser.add_argument("--prompt", choices=sorted(PROMPTS), help="grounding prompt")
parser.add_argument("--anno", help="grounding: vneg_anno.json")
parser.add_argument("--video_map", help="grounding: item key -> video shown")
parser.add_argument("--items", help="yes/no: cx item list")
parser.add_argument("--difficulties", nargs="+", default=["pos", "reverse"], help="grounding: which items to run")
parser.add_argument("--sample", type=int, default=0, help="run only this many queries, drawn with --seed")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--video_dir", default=f"{ROOT}/TimeLens/data/TimeLens-Bench/videos/charades")
parser.add_argument("--out_dir", default=f"{ROOT}/runs")
parser.add_argument("--hf_repo", required=True)
parser.add_argument("--upload_every", type=int, default=180)
parser.add_argument("--max_new_tokens", type=int, default=512)
parser.add_argument("--attn", default="sdpa")
parser.add_argument("--reverse_frames", action="store_true", help="frames played backwards, timestamps kept forward")
parser.add_argument("--reverse_positions", action="store_true",
                    help="frames and token order forward; frame f's image tokens take frame F-1-f's positions")
parser.add_argument("--no_push", action="store_true", help="local check run: write rows, push nothing")
args = parser.parse_args()
GROUND = args.task == "ground"
assert GROUND == (args.prompt is not None) == bool(args.anno and args.video_map), "grounding needs --prompt, --anno, --video_map"
assert GROUND != bool(args.items), "yes/no needs --items, grounding does not"
assert not (args.reverse_frames and args.reverse_positions), "one reversal at a time"
assert not (GROUND and args.reverse_positions), "position-only reversal is for the single yes/no forward pass"
CONDITION = "reverse_frames" if args.reverse_frames else "reverse_positions" if args.reverse_positions else "forward"

run_name = f"{args.model_tag}/{args.dataset}"
out_path = Path(args.out_dir) / f"{run_name}.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)
api = None if args.no_push else HfApi()


def push(path, repo_path):
    if api is not None:
        api.upload_file(path_or_fileobj=str(path), path_in_repo=repo_path, repo_id=args.hf_repo,
                        repo_type="dataset", commit_message=f"{run_name}: {repo_path}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if not out_path.exists() and api is not None:
    try:
        got = hf_hub_download(args.hf_repo, f"runs/{run_name}.jsonl", repo_type="dataset", local_dir=Path(args.out_dir).parent)
        assert Path(got) == out_path, f"downloaded to {got}, expected {out_path}"
        print(f"resumed from Hugging Face copy: {out_path}")
    except EntryNotFoundError:
        print("no earlier run on Hugging Face; starting fresh")
done = set()
if out_path.exists():
    with open(out_path, encoding="utf-8") as f:
        old = [json.loads(line) for line in f if line.strip()]
    done = {next(iter(r)) for r in old}
    settings = {(v.get("prompt"), v["condition"]) for r in old for v in r.values()}
    assert settings <= {(args.prompt, CONDITION)}, f"{out_path} holds rows made with other settings: {settings}"

if GROUND:  # one item per (sample, query), keyed as in run_rarft.py
    samples = json.loads(Path(args.anno).read_text(encoding="utf-8"))
    shown = json.loads(Path(args.video_map).read_text(encoding="utf-8"))
    items = {}
    for i, s in enumerate(samples):
        for j, q in enumerate(s["GRPO"]):
            if q["difficulty"] in args.difficulties:
                items[f"{i}:{j}"] = {"video": s["video"], "shown": shown[f"{i}:{j}"], "query": q["q"], "relevant": q["r"],
                                     "difficulty": q["difficulty"], "gt_timestamp": s["timestamp"] if q["r"] else None,
                                     "duration": s["duration"]}
else:
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    assert all(it["clip"] is None for it in items.values()), "clips are not supported here; whole videos only"
queries = sorted({int(k.split(":")[0]) for k in items})
if args.sample:
    picked = set(random.Random(args.seed).sample(queries, args.sample))
    items = {k: v for k, v in items.items() if int(k.split(":")[0]) in picked}
keys = sorted(items, key=lambda k: tuple(map(int, k.split(":"))))
missing = sorted({items[k]["shown"] for k in keys if not (Path(args.video_dir) / items[k]["shown"]).exists()})
assert not missing, f"{len(missing)} videos missing, e.g. {missing[:3]}"
print(f"{len(keys)} items from {len({k.split(':')[0] for k in keys})} queries; condition {CONDITION}")
if all(k in done for k in keys):
    print(f"all {len(keys)} items already done in {out_path}; nothing to run, manifest left as it is")
    raise SystemExit(0)

env, pip_freeze = environment()
here = Path(__file__).parent
manifest = {
    "run": run_name, "model_path": args.model_path, "model_revision": args.model_revision, "task": args.task,
    "prompt": args.prompt, "prompt_text": PROMPTS[args.prompt]("[EVENT]") if GROUND else f"{SYSTEM_PROMPT}\n{QUESTION_YN}",
    "condition": CONDITION, "anno": args.anno, "video_map": args.video_map, "items": args.items,
    "inputs_sha256": {p: sha256(p) for p in (args.anno, args.video_map, args.items) if p},
    "sample": args.sample, "seed": args.seed, "n_items": len(keys),
    "frame_loader": "decord at native size, frame indices of RA-RFT vision_process.py (smart_nframes, 2 fps, "
                    "linspace(0, total-1, n).round()); Molmo2's processor resizes each frame to 378 x 378",
    "timestamps": "frame index / video fps, seconds; kept forward when frames are reversed",
    "decoding": f"greedy, max_new_tokens={args.max_new_tokens}" if GROUND else "next-token logits",
    "scoring": None if GROUND else "log-sum-exp of next-token logits of 'Yes', 'yes' against 'No', 'no'",
    "dtype": "bfloat16", "batch_size": 1, "attn_implementation": args.attn,
    "versions": {p: md.version(p) for p in ("transformers", "torch", "torchvision", "decord", "accelerate", "einops")},
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "host": socket.gethostname(),
    "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "environment": env,
    "code_sha256": code_hashes(__file__, here / "run_env.py", here / "vision_process.py",
                               *sorted(Path(args.model_path).glob("*.py"))),
}
manifest_path = out_path.with_suffix(".manifest.json")
manifest_path.write_text(json.dumps(manifest, indent=1))
push(manifest_path, f"runs/{args.model_tag}/{args.dataset}.manifest.json")
freeze_path = out_path.with_suffix(".pip_freeze.txt")
freeze_path.write_text(pip_freeze)
push(freeze_path, f"runs/{args.model_tag}/{args.dataset}.pip_freeze.txt")
print(json.dumps(manifest, indent=1))

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForImageTextToText.from_pretrained(
    args.model_path, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation=args.attn,
    device_map=device).eval()
processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
tok = processor.tokenizer
START, END, PATCH = (tok.convert_tokens_to_ids(t) for t in ("<im_start>", "<im_end>", "<im_patch>"))
assert (START, END, PATCH) == (model.config.image_start_token_id, model.config.image_end_token_id,
                               model.config.image_patch_id), "image token ids differ between tokenizer and config"
STOP_IDS = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
yes_ids, no_ids = ([tok.convert_tokens_to_ids(x) for x in w] for w in (("Yes", "yes"), ("No", "no")))
# this tokenizer's unknown token is <|endoftext|>, so check that each id maps back to its own token instead
assert tok.convert_ids_to_tokens(yes_ids + no_ids + STOP_IDS) == ["Yes", "yes", "No", "no", "<|im_end|>", "<|endoftext|>"], \
    f"yes/no tokens {yes_ids} {no_ids}, stop {STOP_IDS}"


def read_frames(path):
    vr = decord.VideoReader(str(path))
    total, video_fps = len(vr), vr.get_avg_fps()
    idx = torch.linspace(0, total - 1, smart_nframes({}, total_frames=total, video_fps=video_fps)).round().long().tolist()
    frames = vr.get_batch(idx).asnumpy()
    return frames, VideoMetadata(total_num_frames=total, fps=video_fps, width=frames.shape[2], height=frames.shape[1],
                                 duration=total / video_fps, video_backend="decord", frames_indices=idx)


def encode(text, frames, meta):
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=prompt, videos=[frames], video_metadata=[meta], do_sample_frames=False, return_tensors="pt")
    n_frames, h, w = inputs["video_grids"][0].tolist()
    ids = inputs["input_ids"][0]
    # every frame is "<im_start>", h x w patches, "<im_end>", and those are exactly the tokens that attend both ways
    assert n_frames == len(frames) and (ids == START).sum() == (ids == END).sum() == n_frames, "frame markers"
    assert (ids == PATCH).sum() == n_frames * h * w, f"{(ids == PATCH).sum()} patch tokens, grid {n_frames} x {h} x {w}"
    assert inputs["token_type_ids"][0].sum() == n_frames * (h * w + 2), "image-token mask does not cover the frames"
    return inputs.to(device), n_frames * h * w


def reversed_positions(input_ids):
    """Positions 0..L-1, except that frame f's image tokens take the positions of frame F-1-f's image tokens."""
    ids = input_ids[0]
    starts, ends = (ids == START).nonzero().flatten(), (ids == END).nonzero().flatten()
    assert len(set((ends - starts).tolist())) == 1, "frames differ in token count"
    pos = torch.arange(len(ids), device=ids.device)
    new = pos.clone()
    for f, g in zip(range(len(starts)), reversed(range(len(starts)))):
        new[starts[f]:ends[f] + 1] = pos[starts[g]:ends[g] + 1]
    assert sorted(new.tolist()) == pos.tolist()
    return new[None]


todo = [k for k in keys if k not in done]
print(f"{len(done)} already done; {len(todo)} to run")
last_push, n_new, t0, checked = time.time(), 0, time.time(), False
cache = {}
with open(out_path, "a", encoding="utf-8") as fout, torch.inference_mode():
    for key in todo:
        it = items[key]
        if it["shown"] not in cache:
            cache = {it["shown"]: read_frames(Path(args.video_dir) / it["shown"])}  # items are grouped by query, not video
        frames, meta = cache[it["shown"]]
        if args.reverse_frames:
            frames = frames[::-1].copy()
        text = PROMPTS[args.prompt](it["query"]) if GROUND else f"{SYSTEM_PROMPT}\n{QUESTION_YN.format(action=it['action'])}"
        inputs, n_vis = encode(text, frames, meta)
        row = {**it, "prompt": args.prompt, "condition": CONDITION, "n_visual_tokens": n_vis,
               "frames_tchw": [len(frames), 3, *frames.shape[1:3]], "timestamps": [meta.timestamps[0], meta.timestamps[-1]],
               "sample_fps": len(frames) / meta.duration}
        if GROUND:
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, eos_token_id=STOP_IDS,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
            new = out[0, inputs["input_ids"].shape[1]:]
            stop = torch.isin(new, torch.tensor(STOP_IDS, device=new.device))
            row.update(output=tok.decode(new, skip_special_tokens=True), hit_max_tokens=not bool(stop.any()),
                       n_new_tokens=int(stop.int().argmax()) + 1 if stop.any() else len(new))
            shown_answer = " ".join(row["output"].split())[-110:]
        else:
            if not checked:  # once: explicit positions 0..L-1 must reproduce the model's own numbering exactly
                plain = model(**inputs, logits_to_keep=1).logits[:, -1]
                own = model(**inputs, position_ids=torch.arange(inputs["input_ids"].shape[1], device=device)[None],
                            logits_to_keep=1).logits[:, -1]
                assert torch.equal(plain, own), "explicit positions differ from the model's default positions"
                checked = True
            pos = reversed_positions(inputs["input_ids"]) if args.reverse_positions else None
            logits = model(**inputs, position_ids=pos, logits_to_keep=1).logits[0, -1].float()
            s1, s2 = logits[yes_ids].logsumexp(0).item(), logits[no_ids].logsumexp(0).item()
            row.update(logit_yes=s1, logit_no=s2, choice="yes" if s1 >= s2 else "no", says_target=s1 >= s2,
                       yes_no_mass=logits.softmax(0)[yes_ids + no_ids].sum().item(),
                       top_token=tok.decode(logits.argmax().item()))
            shown_answer = f"{it['action']!r}? -> {row['choice']} (yes/no mass {row['yes_no_mass']:.2f}, top {row['top_token']!r})"
        fout.write(json.dumps({key: row}) + "\n")
        n_new += 1
        print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {len(done) + n_new}/{len(keys)} | {it['shown']} "
              f"({it.get('difficulty') or it.get('tier')}) | {it.get('query') or ''} | {shown_answer}", flush=True)
        if time.time() - last_push > args.upload_every:
            fout.flush()
            push(out_path, f"runs/{run_name}.jsonl")
            print(f"{n_new / (time.time() - t0):.2f} items/s, pushed", flush=True)
            last_push = time.time()
push(out_path, f"runs/{run_name}.jsonl")
print(f"finished {run_name}: {len(done) + n_new} rows", flush=True)
