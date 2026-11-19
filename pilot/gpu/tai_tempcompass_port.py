import argparse
import hashlib
import importlib.metadata as md
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

import tai_hooks
from run_env import code_hashes, environment

FORMATS = ("yes_no", "caption_matching", "multi-choice")

parser = argparse.ArgumentParser()
parser.add_argument("--tai_repo", required=True, help="Before-It-Fades checked out at tai_hooks.TAI_COMMIT")
parser.add_argument("--model_name", required=True, help="their hub id; run from a folder where it names the local copy")
parser.add_argument("--model_tag", required=True)
parser.add_argument("--model_revision", required=True)
parser.add_argument("--data_dir", required=True, help="TempCompass: the three question files and videos/")
parser.add_argument("--profile", required=True, help="their tau_norm_<model>.json")
parser.add_argument("--beta", type=float, required=True)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--n_frames", type=int, default=16)
parser.add_argument("--attn", default="sdpa")
parser.add_argument("--compare_theirs", action="store_true", help="also score each question with their forward functions")
parser.add_argument("--profile_pairs", type=int, default=0, help="measure our profile on their first N pairs instead")
args = parser.parse_args()
assert not args.compare_theirs or args.batch_size == 1, "their forward functions take one question at a time"

repo = Path(args.tai_repo)
sys.path[:0] = [str(repo), str(repo / "evaluations"), str(repo / "tau_profile")]
from tai.tai_core import (ModelAdapter, baseline_forward, load_tau_profile, prepare_input,  # noqa: E402
                          prepare_reverse_input, tai_forward)
from eval_tempcompass import ANSWER_PROMPTS, classify, get_yn_token_ids  # noqa: E402

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
data_dir, video_dir = Path(args.data_dir), Path(args.data_dir) / "videos"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Their profile, with the two fields tai_hooks.load_profile checks; their own loader must agree on source and weights.
their_profile = json.loads(Path(args.profile).read_text())
ours_profile = out / "profile_for_tai_hooks.json"
ours_profile.write_text(json.dumps({**their_profile, "model_tag": args.model_tag, "model_revision": args.model_revision}))
src, weights, clipped = tai_hooks.load_profile(ours_profile, args.model_tag, args.model_revision)
their_weights, their_src = load_tau_profile(args.profile)
assert src == their_src and not clipped, f"source layer {src} (clipped {clipped}) against theirs {their_src}"
assert max(abs(a - b) for a, b in zip(weights, their_weights)) < 1e-6, "profile weights differ from their loader's"

from qwen_vl_utils.vision_process import get_video_reader_backend  # noqa: E402

env, pip_freeze = environment()
here = Path(__file__).parent
manifest = {
    "run": f"{args.model_tag}/tempcompass-port", "args": vars(args), "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "tai_commit": tai_hooks.TAI_COMMIT, "source_layer": src, "beta": args.beta,
    "injected_layers": [l for l in range(src + 1, len(weights)) if weights[l] > 1e-6],
    "video_reader": get_video_reader_backend(), "environment": env,
    "versions": {p: md.version(p) for p in ("transformers", "torch", "torchvision", "qwen-vl-utils", "accelerate")},
    "code_sha256": code_hashes(__file__, here / "tai_hooks.py", here / "run_env.py", repo / "tai" / "tai_core.py",
                               repo / "evaluations" / "eval_tempcompass.py"),
    "data_sha256": {**{f: sha(data_dir / f"{f}.json") for f in FORMATS}, "profile": sha(args.profile)},
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
(out / "pip_freeze.txt").write_text(pip_freeze)

model = AutoModelForImageTextToText.from_pretrained(
    args.model_name, dtype=torch.bfloat16, attn_implementation=args.attn, device_map="auto").eval()
assert type(model).__name__ in ("Qwen2_5_VLForConditionalGeneration", "Qwen3VLForConditionalGeneration"), type(model)
assert len(weights) == len(tai_hooks.decoder_layers(model)), "profile and model differ in layer count"
processor = AutoProcessor.from_pretrained(args.model_name, padding_side="left")
adapter = ModelAdapter(model, processor, processor.tokenizer, args.model_name, "qwen")  # what their input code reads

if args.profile_pairs:  # tau_norm_multi_model.py's measurement, with tai_hooks.all_layer_states
    from tau_norm_multi_model import load_direction_pairs
    pairs = load_direction_pairs(data_dir / "yes_no.json", video_dir)[:args.profile_pairs]
    assert len(pairs) == args.profile_pairs, f"{len(pairs)} pairs"
    rel = []
    for p in pairs:
        prompt = f"{p['forward']['questions'][0]['question']} Answer with only one word: yes or no."
        fwd = tai_hooks.all_layer_states(model, prepare_input(adapter, p["forward"]["path"], prompt, n_frames=args.n_frames)[0])
        bwd = tai_hooks.all_layer_states(model, prepare_input(adapter, p["reverse"]["path"], prompt, n_frames=args.n_frames)[0])
        rel.append(((fwd - bwd).norm(dim=-1) / fwd.norm(dim=-1))[0].tolist())
    mean = torch.tensor(rel).mean(0).tolist()
    (out / "profile_ours.json").write_text(json.dumps(
        {"rel_tau_mean_per_layer": mean, "n_pairs": len(rel), "pairs": [p["name"] for p in pairs], "manifest": manifest}, indent=1))
    print(f"our profile on {len(rel)} pairs peaks at layer {max(range(len(mean)), key=mean.__getitem__)}; "
          f"the --profile file at {their_src}", flush=True)
    raise SystemExit(0)

tids = get_yn_token_ids(processor.tokenizer)
questions = []
for fmt in FORMATS:
    for vid, cats in json.loads((data_dir / f"{fmt}.json").read_text(encoding="utf-8")).items():
        for cat, qas in cats.items():
            questions += [{"key": f"{fmt}|{vid}|{cat}|{i}", "fmt": fmt, "video": vid, "category": cat,
                           "question": qa["question"], "answer": qa["answer"]} for i, qa in enumerate(qas)]
missing = sorted({q["video"] for q in questions if not (video_dir / f"{q['video']}.mp4").exists()})
assert not missing, f"{len(missing)} videos missing, e.g. {missing[:3]}"
rows_path = out / "rows.jsonl"
done = {json.loads(l)["key"] for l in open(rows_path, encoding="utf-8") if l.strip()} if rows_path.exists() else set()
todo = [q for q in questions if q["key"] not in done]
print(f"{len(questions)} questions, {len(done)} already done, {len(todo)} to run; source layer {src}, beta {args.beta}", flush=True)


def encode(texts, clips, fps):
    return processor(text=texts, images=None, videos=clips, fps=fps, do_sample_frames=False, padding=True, return_tensors="pt")


def same_as_theirs(batch, singles):
    """Each batched row must hold exactly the tokens, frame grid and pixels of their single-question input."""
    off = 0
    for j, s in enumerate(singles):
        ids = batch["input_ids"][j][batch["attention_mask"][j].bool()]
        assert torch.equal(ids, s["input_ids"][0].cpu()), f"row {j}: token ids differ from their input"
        assert torch.equal(batch["video_grid_thw"][j], s["video_grid_thw"][0].cpu()), f"row {j}: frame grid differs"
        n = int(batch["video_grid_thw"][j].prod())
        assert torch.equal(batch["pixel_values_videos"][off:off + n], s["pixel_values_videos"].cpu()), f"row {j}: pixels differ"
        if "second_per_grid_ts" in s:
            assert float(torch.as_tensor(batch["second_per_grid_ts"])[j]) == float(torch.as_tensor(s["second_per_grid_ts"])[0])
        off += n
    assert off == batch["pixel_values_videos"].shape[0]


with open(rows_path, "a", encoding="utf-8") as fout, torch.no_grad():
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b:b + args.batch_size]
        singles, texts, clips, fps, prompts, kws = [], [], [], [], [], []
        for q in batch:
            path, prompt = str(video_dir / f"{q['video']}.mp4"), q["question"] + ANSWER_PROMPTS[q["fmt"]]
            inp, vids, kw = prepare_input(adapter, path, prompt, n_frames=args.n_frames)
            assert len(vids) == 1 and set(kw) == {"do_sample_frames", "fps"} and kw["do_sample_frames"] is False, kw
            singles.append(inp)
            clips.append(vids[0])
            fps.append(kw["fps"])
            prompts.append(prompt)
            kws.append(kw)
            texts.append(processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "video", "video": path}, {"type": "text", "text": prompt}]}],
                tokenize=False, add_generation_prompt=True))
        inputs = encode(texts, clips, fps)
        rev = encode(texts, [c.flip(0) for c in clips], fps)
        tai_hooks.aligned(inputs, rev)
        same_as_theirs(inputs, singles)
        inputs = inputs.to(model.device)
        plain = model(**inputs, logits_to_keep=1).logits[:, -1, :]  # bf16, as their classify sees it
        h_rev = tai_hooks.reverse_states(model, {**inputs, "pixel_values_videos": rev["pixel_values_videos"].to(model.device)}, src)
        with tai_hooks.inject(model, src, h_rev, weights, args.beta) as st:
            tai = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        if args.compare_theirs:  # our hooks with their weights (they divide by peak + 1e-8): must equal their code exactly
            with tai_hooks.inject(model, src, h_rev, their_weights, args.beta):
                tai_their_weights = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        for j, q in enumerate(batch):
            row = {**q, "plain": classify(plain[j], tids, q["question"], q["fmt"]),
                   "tai": classify(tai[j], tids, q["question"], q["fmt"]), "tau_rel": st["tau_rel"][j]}
            if args.compare_theirs:
                theirs_plain = baseline_forward(adapter, singles[j])
                theirs_tai = tai_forward(adapter, singles[j], prepare_reverse_input(adapter, [clips[j]], prompts[j], kws[j], args.n_frames),
                                         their_src, -1, args.beta, tau_profile=their_weights)
                row.update(theirs_plain=classify(theirs_plain, tids, q["question"], q["fmt"]),
                           theirs_tai=classify(theirs_tai, tids, q["question"], q["fmt"]),
                           plain_bit_identical=torch.equal(plain[j], theirs_plain),
                           tai_max_abs_diff=(tai[j].float() - theirs_tai.float()).abs().max().item(),
                           tai_their_weights_bit_identical=torch.equal(tai_their_weights[j], theirs_tai))
            fout.write(json.dumps(row) + "\n")
        fout.flush()
        print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {len(done) + b + len(batch)}/{len(questions)}", flush=True)

rows = {}
for line in open(rows_path, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        rows[r["key"]] = r
assert set(rows) == {q["key"] for q in questions}, f"{len(rows)} rows for {len(questions)} questions"
for method in ("plain", "tai"):  # their output layout, so one reader scores both
    for fmt in FORMATS:
        preds = {}
        for q in questions:
            if q["fmt"] == fmt:
                preds.setdefault(q["video"], {}).setdefault(q["category"], []).append(
                    {"question": q["question"], "answer": q["answer"], "prediction": rows[q["key"]][method]})
        (out / method).mkdir(exist_ok=True)
        (out / method / f"{fmt}.json").write_text(json.dumps(preds, indent=1))
print(f"finished: {len(rows)} questions; predictions in {out / 'plain'} and {out / 'tai'}", flush=True)
