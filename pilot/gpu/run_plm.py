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

from run_env import code_hashes, environment

SYSTEM_PROMPT = "You are a video analysis expert."  # as in run_rarft.py; PLM's template takes it as the system turn
# verbatim from run_rarft.py, so the grounding protocol matches the other models
QUESTION_TEMPLATE = """Given a video and a query "[EVENT]", determine whether the video contains a segment that is relevant to the query.

**If a relevant segment exists**, output your thought process within the <think> </think> tags, including analysis with specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.
Then, provide the start and end times (in seconds, precise to two decimal places) within the <answer> </answer> tags.
For example: <answer>12.54 to 17.83</answer>. Finally, provide "<correction>NIL</correction>".

**If no relevant segment exists**, output your thought process within the <think> </think> tags, including analysis with specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.
Then, state explicitly that the video does not contain a relevant segment and explain why you think so within the <answer> </answer> tags.
Finally, based on the given video and query, output a corrected query that is likely to be relevant query to the video within the <correction> </correction> tags.
"""
QUESTION_YN = "Does this video clip show the following action: {action}?\nAnswer yes or no."  # as in run_dircheck.py
# PLM's frames carry no time, so every grounding prompt states the length of the video first (a stated deviation)
LENGTH = "The video is {length:.1f} seconds long, shown as {n} frames evenly spaced from start to end.\n"
PROMPTS = {
    "rarft": lambda q: QUESTION_TEMPLATE.replace("[EVENT]", q),
    "plain": lambda q: (f'When does the event "{q}" happen in the video? Answer with the start and end time in seconds, '
                        'like "12.5 to 17.0". If it does not happen in the video, answer "not present".'),
    # PLM's own grounding task (lmms-eval plm_videobench/rtloc_test.yaml) without its red-rectangle clause, plus a way to
    # decline; frame numbers, not seconds, and no length sentence (log 2026-11-15)
    "plm": lambda q: (f"Please provide the start and end frame of when '{q.strip().rstrip('.').strip()}' happens. Use the "
                      f"format [start, end] where start and end are frame numbers between 0 and {N_FRAMES - 1} in this "
                      f'{N_FRAMES} frame video. If it does not happen in the video, answer "not present".'),
    # the same frame-number answer, asked as a question; candidates chosen between on development (log 2026-11-16)
    "plm_when": lambda q: (f"When does '{q.strip().rstrip('.').strip()}' happen in this {N_FRAMES} frame video? If it "
                           f"happens, give its start and end frame in the format [start, end], where start and end are "
                           f'frame numbers between 0 and {N_FRAMES - 1}. If it does not happen in the video, answer "not present".'),
    "plm_does": lambda q: (f"Does '{q.strip().rstrip('.').strip()}' happen in this {N_FRAMES} frame video? If it does not "
                           f'happen, answer "not present". If it happens, give its start and end frame in the format '
                           f"[start, end], where start and end are frame numbers between 0 and {N_FRAMES - 1}."),
}
OWN_FORMAT = {"plm", "plm_when", "plm_does"}  # no system turn and no length sentence: PLM's chat template supplies its default system message
N_FRAMES = 32  # PLM's own video setting (lmms-eval plm.py, max_video_frames); 32 x 256 tokens fit its 11,520-token limit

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
parser.add_argument("--queries", help="run only these queries: a JSON list of query numbers")
parser.add_argument("--reverse_frames", action="store_true", help="show the sampled frames in reverse order")
parser.add_argument("--shuffle_frames", action="store_true",
                    help="show the sampled frames in a random order, seeded per item as in run_dircheck.py")
parser.add_argument("--video_dir", default=f"{ROOT}/TimeLens/data/TimeLens-Bench/videos/charades")
parser.add_argument("--out_dir", default=f"{ROOT}/runs")
parser.add_argument("--hf_repo", required=True)
parser.add_argument("--upload_every", type=int, default=180)
parser.add_argument("--max_new_tokens", type=int, default=512)
args = parser.parse_args()
GROUND = args.task == "ground"
assert GROUND == (args.prompt is not None) == bool(args.anno and args.video_map), "grounding needs --prompt, --anno, --video_map"
assert GROUND != bool(args.items), "yes/no needs --items, grounding does not"
assert not (args.sample and args.queries), "--sample and --queries both pick queries"
assert not (args.reverse_frames and args.shuffle_frames), "reverse or shuffle, not both"
OWN = args.prompt in OWN_FORMAT

run_name = f"{args.model_tag}/{args.dataset}"
out_path = Path(args.out_dir) / f"{run_name}.jsonl"
out_path.parent.mkdir(parents=True, exist_ok=True)
api = HfApi()


def push(path, repo_path):
    api.upload_file(path_or_fileobj=str(path), path_in_repo=repo_path, repo_id=args.hf_repo,
                    repo_type="dataset", commit_message=f"{run_name}: {repo_path}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if not out_path.exists():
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
    assert {v.get("prompt") for r in old for v in r.values()} <= {args.prompt}, f"{out_path} holds rows of another prompt"
    assert {v.get("shuffle_frames", False) for r in old for v in r.values()} <= {args.shuffle_frames}, f"{out_path} mixes frame orders"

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
if args.queries:
    picked = set(json.loads(Path(args.queries).read_text(encoding="utf-8")))
    assert picked <= set(queries), f"queries not in the item list: {sorted(picked - set(queries))}"
    items = {k: v for k, v in items.items() if int(k.split(":")[0]) in picked}
keys = sorted(items, key=lambda k: tuple(map(int, k.split(":"))))
missing = sorted({items[k]["shown"] for k in keys if not (Path(args.video_dir) / items[k]["shown"]).exists()})
assert not missing, f"{len(missing)} videos missing, e.g. {missing[:3]}"
print(f"{len(keys)} items from {len({k.split(':')[0] for k in keys})} queries")
if all(k in done for k in keys):
    print(f"all {len(keys)} items already done in {out_path}; nothing to run, manifest left as it is")
    raise SystemExit(0)

env, pip_freeze = environment()
here = Path(__file__).parent
manifest = {
    "run": run_name, "model_path": args.model_path, "model_revision": args.model_revision, "task": args.task,
    "prompt": args.prompt, "system_prompt": "PLM's chat-template default" if OWN else SYSTEM_PROMPT,
    "prompt_text": (PROMPTS[args.prompt]("[EVENT]") if OWN else LENGTH + PROMPTS[args.prompt]("[EVENT]")) if GROUND else QUESTION_YN,
    "anno": args.anno, "video_map": args.video_map, "items": args.items, "queries": args.queries,
    "inputs_sha256": {p: sha256(p) for p in (args.anno, args.video_map, args.items, args.queries) if p},
    "sample": args.sample, "seed": args.seed, "n_items": len(keys), "reverse_frames": args.reverse_frames,
    "shuffle_frames": args.shuffle_frames,
    "shuffle_seed": "per item: int(sha256(item key)[:8], 16) seeds torch.randperm, as run_dircheck.py" if args.shuffle_frames else None,
    "frame_loader": f"decord at native size, {N_FRAMES} frames at linspace(0, total-1, {N_FRAMES}).round(); "
                    "PLM's video processor resizes each frame to 448 x 448",
    "decoding": f"greedy, max_new_tokens={args.max_new_tokens}" if GROUND else "next-token logits",
    "scoring": None if GROUND else "log-sum-exp of next-token logits of 'Yes', 'yes' against 'No', 'no'",
    "dtype": "bfloat16", "batch_size": 1,
    "attn_implementation": "sdpa for the language model (asserted); the timm vision tower has no sdpa path and takes "
                           "transformers' default fallback, eager",
    "versions": {p: md.version(p) for p in ("transformers", "torch", "torchvision", "decord", "accelerate")},
    "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname(),
    "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "environment": env,
    "code_sha256": code_hashes(__file__, here / "run_env.py"),
}
manifest_path = out_path.with_suffix(".manifest.json")
manifest_path.write_text(json.dumps(manifest, indent=1))
push(manifest_path, f"runs/{args.model_tag}/{args.dataset}.manifest.json")
freeze_path = out_path.with_suffix(".pip_freeze.txt")
freeze_path.write_text(pip_freeze)
push(freeze_path, f"runs/{args.model_tag}/{args.dataset}.pip_freeze.txt")
print(json.dumps(manifest, indent=1))

# No attn_implementation is forced: asking for sdpa everywhere fails on the timm vision tower, and the default picks
# sdpa wherever it exists, as the other models use.
model = AutoModelForImageTextToText.from_pretrained(args.model_path, dtype=torch.bfloat16, device_map="cuda").eval()
attn = {"language": model.model.language_model.config._attn_implementation,
        "vision": model.model.vision_tower.config._attn_implementation}
print("attention implementations:", attn, flush=True)
assert attn["language"] == "sdpa", f"the language model did not get sdpa: {attn}"
processor = AutoProcessor.from_pretrained(args.model_path)
tok = processor.tokenizer
VIDEO = processor.video_token_id
TOKENS_PER_FRAME = (448 // processor.patch_size // processor.pooling_ratio) ** 2
STOP_IDS = [tok.convert_tokens_to_ids("<|eot_id|>"), tok.convert_tokens_to_ids("<|end_of_text|>")]
yes_ids, no_ids = ([tok.convert_tokens_to_ids(x) for x in w] for w in (("Yes", "yes"), ("No", "no")))
assert tok.convert_ids_to_tokens(yes_ids + no_ids + STOP_IDS) == ["Yes", "yes", "No", "no", "<|eot_id|>", "<|end_of_text|>"], \
    f"yes/no tokens {yes_ids} {no_ids}, stop {STOP_IDS}"


def read_frames(path):
    vr = decord.VideoReader(str(path))
    total, video_fps = len(vr), vr.get_avg_fps()
    idx = torch.linspace(0, total - 1, N_FRAMES).round().long().tolist()
    return vr.get_batch(idx).asnumpy(), total / video_fps


def encode(text, frames):
    messages = ([] if OWN else [{"role": "system", "content": SYSTEM_PROMPT}]) + [
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=prompt, videos=[frames], do_sample_frames=False, return_tensors="pt")
    n_vis = int((inputs["input_ids"][0] == VIDEO).sum())
    assert inputs["pixel_values_videos"].shape[1] == len(frames), f"processor kept {inputs['pixel_values_videos'].shape[1]} frames"
    assert n_vis == len(frames) * TOKENS_PER_FRAME, f"{n_vis} video tokens for {len(frames)} frames"
    assert inputs["input_ids"].shape[1] + args.max_new_tokens <= tok.model_max_length, "prompt and answer exceed PLM's limit"
    return inputs.to("cuda"), n_vis


todo = [k for k in keys if k not in done]
print(f"{len(done)} already done; {len(todo)} to run")
last_push, n_new, t0 = time.time(), 0, time.time()
cache = {}
with open(out_path, "a", encoding="utf-8") as fout, torch.inference_mode():
    for key in todo:
        it = items[key]
        if it["shown"] not in cache:
            cache = {it["shown"]: read_frames(Path(args.video_dir) / it["shown"])}  # items are grouped by query, not video
        frames, length = cache[it["shown"]]
        if args.reverse_frames:
            frames = frames[::-1].copy()
        order = None
        if args.shuffle_frames:
            g = torch.Generator().manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
            order = torch.randperm(len(frames), generator=g).tolist()
            frames = frames[order].copy()
        if GROUND:
            text = PROMPTS[args.prompt](it["query"]) if OWN else LENGTH.format(length=length, n=len(frames)) + PROMPTS[args.prompt](it["query"])
        else:
            text = QUESTION_YN.format(action=it["action"])
        inputs, n_vis = encode(text, frames)
        row = {**it, "prompt": args.prompt, "n_visual_tokens": n_vis, "frames_tchw": [len(frames), 3, *frames.shape[1:3]],
               "shown_length": length, "sample_fps": len(frames) / length, "reverse_frames": args.reverse_frames,
               "shuffle_frames": args.shuffle_frames, "shuffle_order": order}
        if GROUND:
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, eos_token_id=STOP_IDS,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
            new = out[0, inputs["input_ids"].shape[1]:]
            stop = torch.isin(new, torch.tensor(STOP_IDS, device=new.device))
            row.update(output=tok.decode(new, skip_special_tokens=True), hit_max_tokens=not bool(stop.any()),
                       n_new_tokens=int(stop.int().argmax()) + 1 if stop.any() else len(new))
            shown_answer = " ".join(row["output"].split())[-110:]
        else:
            logits = model(**inputs, logits_to_keep=1).logits[0, -1].float()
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
