import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from qwen_vl_utils.vision_process import (FRAME_FACTOR, VIDEO_MAX_TOKEN_NUM, smart_nframes,
                                          smart_resize)
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from transformers import AutoModelForImageTextToText, AutoProcessor

PILOT = Path(__file__).parent
VIDEO_CFG = {"fps": 2.0, "max_frames": 64, "min_pixels": 32 * 32, "max_pixels": 256 * 256,
             "total_pixels": 20480 * 32 * 32}
FACTOR = 32  # Qwen3-VL: 16-pixel patches merged 2x2
GROUND = ('Given the query: "{q}", return ALL time spans (in seconds) where the query is relevant.\n'
          "Output format MUST be a JSON array of [start, end] pairs.\n")
GROUND_PERM = GROUND + "If the query does not happen anywhere in the video, output [].\n"
EXISTS = 'Does the following event happen anywhere in this video?\nEvent: "{q}"\nAnswer with yes or no.'
NUM = r"(\d+(?:\.\d+)?)"

model_id, out_name = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "all" else None
query_file = sys.argv[4] if len(sys.argv) > 4 else "probe_queries.jsonl"
torch.set_num_threads(6)


def parse_spans(text):
    """Return (status, spans): status is ok, empty or fail. Never maps fail to empty."""
    body = text.strip()
    start, end = body.find("["), body.rfind("]")
    if start != -1 and end > start:
        try:
            value = json.loads(body[start:end + 1])
        except json.JSONDecodeError:
            value = None
        if value == []:
            return "empty", []
        if isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            value = [value]
        if isinstance(value, list) and all(isinstance(v, list) and len(v) == 2 for v in value):
            try:
                return "ok", [[float(a), float(b)] for a, b in value]
            except (TypeError, ValueError):
                pass
    pairs = re.findall(NUM + r"\s*(?:-|–|to|,)\s*" + NUM, body)
    if pairs:
        return "ok", [[float(a), float(b)] for a, b in pairs]
    return "fail", []


def read_frames(path, total, fps):
    nframes = smart_nframes(VIDEO_CFG, total_frames=total, video_fps=fps)
    idx = torch.linspace(0, total - 1, nframes).round().long().tolist()
    wanted, frames, seen = set(idx), {}, 0
    cap = cv2.VideoCapture(path)
    while cap.grab():
        if seen in wanted:
            ok, frame = cap.retrieve()
            assert ok, f"retrieve failed at frame {seen} of {path}"
            frames[seen] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        seen += 1
    cap.release()
    return idx, frames, seen


def load_video(path):
    cap = cv2.VideoCapture(path)
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert total > 0 and fps > 0, f"cannot read {path}"
    idx, frames, seen = read_frames(path, total, fps)
    if seen != total:  # the container's frame count was wrong; resample on the real count
        total = seen
        idx, frames, seen = read_frames(path, total, fps)
    video = torch.from_numpy(np.stack([frames[i] for i in idx])).permute(0, 3, 1, 2)
    nframes, _, height, width = video.shape
    max_pixels = max(min(VIDEO_MAX_TOKEN_NUM * FACTOR * FACTOR,
                         VIDEO_CFG["total_pixels"] / nframes * FRAME_FACTOR),
                     int(VIDEO_CFG["min_pixels"] * 1.05))
    max_pixels = min(VIDEO_CFG["max_pixels"], max_pixels)
    h, w = smart_resize(height, width, factor=FACTOR, min_pixels=VIDEO_CFG["min_pixels"],
                        max_pixels=max_pixels)
    video = resize(video, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True).float()
    meta = {"fps": fps, "frames_indices": torch.tensor(idx), "total_num_frames": total,
            "video_backend": "opencv"}
    return video, meta


def chat_inputs(processor, prompt, video, meta):
    messages = [{"role": "user", "content": [{"type": "video", "video": "decoded"},
                                             {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], videos=[video], video_metadata=[meta], do_resize=False,
                     do_sample_frames=False, return_tensors="pt")


def generate(model, inputs):
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    new = out.sequences[:, inputs["input_ids"].shape[1]:]
    logp = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
    return new[0], logp.float().cpu()


model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda",
                                                    attn_implementation="sdpa")
model.eval()
processor = AutoProcessor.from_pretrained(model_id)
tok = processor.tokenizer
answer_ids = {}
for word in ("yes", "Yes", "no", "No"):
    ids = tok.encode(word, add_special_tokens=False)
    assert len(ids) == 1, f"{word!r} is not a single token: {ids}"
    answer_ids[word] = ids[0]
print(f"loaded {model_id}; answer token ids {answer_ids}", flush=True)

queries = [json.loads(line) for line in open(PILOT / "out" / query_file, encoding="utf-8")]
if limit:
    queries = queries[:limit]
out_path = PILOT / f"out/probe_{out_name}.jsonl"
done = set()
if out_path.exists():
    done = {json.loads(line)["id"] for line in open(out_path, encoding="utf-8")}
todo = [q for q in queries if q["id"] not in done]
print(f"{len(queries)} queries, {len(done)} already done, {len(todo)} to run", flush=True)

cached_vid, video, meta = None, None, None
t0 = time.time()
with open(out_path, "a", encoding="utf-8") as sink, torch.no_grad():
    for i, q in enumerate(todo):
        tick = time.time()
        if q["vid"] != cached_vid:
            video, meta = load_video(q["path"])
            cached_vid = q["vid"]
            decoded_len = meta["total_num_frames"] / meta["fps"]
        row = {"id": q["id"], "model": model_id, "decoded_seconds": decoded_len,
               "frames": int(video.shape[0]), "frame_hw": list(video.shape[2:]),
               "sec": {"decode": time.time() - tick}}
        for name, template in (("ground", GROUND), ("ground_perm", GROUND_PERM)):
            tick = time.time()
            inputs = chat_inputs(processor, template.format(q=q["query"]), video, meta).to(model.device)
            new_ids, logp = generate(model, inputs)
            text = tok.decode(new_ids, skip_special_tokens=True)
            status, spans = parse_spans(text)
            row[name] = {"text": text, "status": status, "spans": spans,
                         "mean_logp": float(logp.mean()), "min_logp": float(logp.min()),
                         "prompt_tokens": int(inputs["input_ids"].shape[1])}
            row["sec"][name] = time.time() - tick
        tick = time.time()
        inputs = chat_inputs(processor, EXISTS.format(q=q["query"]), video, meta).to(model.device)
        probs = torch.softmax(model(**inputs, logits_to_keep=1).logits[0, -1].float(), dim=-1)
        p = {w: float(probs[t]) for w, t in answer_ids.items()}
        mass = sum(p.values())
        row["exists"] = {"p": p, "mass": mass, "p_yes": (p["yes"] + p["Yes"]) / mass}
        row["sec"]["exists"] = time.time() - tick
        sink.write(json.dumps(row) + "\n")
        sink.flush()
        if i % 25 == 0:
            rate = (time.time() - t0) / (i + 1)
            print(f"{i + 1}/{len(todo)}  {rate:.1f} s/query  last: {q['kind']} "
                  f"ground={row['ground']['status']} p_yes={row['exists']['p_yes']:.2f}", flush=True)
print(f"finished {len(todo)} queries in {(time.time() - t0) / 60:.1f} min", flush=True)
