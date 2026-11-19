import json
from contextlib import contextmanager

import torch

TAI_COMMIT = "9baf6a0f173fcc60ef5222a926e001b79ccf7284"  # github.com/Youngwoo-git/Before-It-Fades, the version ported here


class _Stop(Exception):
    pass


def decoder_layers(model):
    return model.model.language_model.layers  # Qwen2.5-VL and Qwen3-VL in transformers 4.57.1


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out  # Qwen2.5-VL layers return a 1-tuple, Qwen3-VL a tensor


def reverse_states(model, inputs_rev, src):
    """Each row's last-token output of layer `src` on the reversed batch, stopping the forward there (extract_hidden)."""
    got = {}

    def hook(module, args, out):
        got["h"] = _hidden(out)[:, -1, :].detach().clone()
        raise _Stop

    handle = decoder_layers(model)[src].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(**inputs_rev, use_cache=False)
    except _Stop:
        pass
    finally:
        handle.remove()
    assert "h" in got, f"layer {src} never ran on the reversed batch"
    return got["h"]


def all_layer_states(model, inputs):
    """Every decoder layer's last-token output, [batch, layers, width] in float32 on the CPU (tau_norm_multi_model)."""
    layers, got = decoder_layers(model), []
    handles = [layer.register_forward_hook(lambda m, a, o: got.append(_hidden(o)[:, -1, :].float().cpu())) for layer in layers]
    try:
        with torch.no_grad():
            model(**inputs, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    assert len(got) == len(layers), f"{len(got)} layer outputs for {len(layers)} layers"
    return torch.stack(got, 1)


@contextmanager
def inject(model, src, h_rev, weights, beta):
    """Add beta * w_l * (h_fwd - h_rev) to the last prompt token of every layer after `src` (tai_forward).

    Unlike tai_forward, all hooks are registered once and act only on the prefill (seq len > 1), so during generate the
    decode steps neither re-register hooks nor inject; the change reaches generated tokens through the cache.
    """
    layers = decoder_layers(model)
    later = [l for l in range(src + 1, len(layers)) if weights[l] > 1e-6]
    state = {"src_calls": 0, "inject_calls": 0, "n_inject_layers": len(later)}

    def at_src(module, args, out):
        o = _hidden(out)
        if o.shape[1] > 1:
            h = o[:, -1, :]
            state["tau"] = h.detach() - h_rev.to(o.device, o.dtype)
            state["tau_rel"] = (state["tau"].float().norm(dim=-1) / h.float().norm(dim=-1)).tolist()
            state["src_calls"] += 1

    def at_layer(w):
        def hook(module, args, out):
            o = _hidden(out)
            if o.shape[1] > 1:
                o[:, -1, :] += (beta * w) * state["tau"].to(o.device, o.dtype)
                state["inject_calls"] += 1
        return hook

    handles = [layers[src].register_forward_hook(at_src)]
    handles += [layers[l].register_forward_hook(at_layer(weights[l])) for l in later]
    try:
        yield state
    finally:
        for h in handles:
            h.remove()
    assert all(not layer._forward_hooks for layer in layers), "a hook was left on a decoder layer"
    assert state["src_calls"] == 1 and state["inject_calls"] == len(later), \
        f"hooks acted {state['src_calls']} times at the source and {state['inject_calls']} times later, expected 1 and {len(later)}"


def load_profile(path, model_tag, model_revision):
    """TAI's guided weights (load_tau_profile): the per-layer divergence divided by its peak; the source is the peak.

    If the peak is the last layer nothing would be left to inject into; then, as TAI's clip_last option does, the last
    layer gets weight 0 and the peak is taken over the other layers (rule fixed in the log on 2026-11-09).
    """
    p = json.loads(open(path).read())
    assert (p["model_tag"], p["model_revision"]) == (model_tag, model_revision), \
        f"profile {path} was measured on {p['model_tag']} {p['model_revision']}, not {model_tag} {model_revision}"
    rel = p["rel_tau_mean_per_layer"]
    peak = max(rel)
    if rel.index(peak) < len(rel) - 1:
        src, weights, clipped = rel.index(peak), [v / peak for v in rel], False
    else:
        peak = max(rel[:-1])
        src, weights, clipped = rel.index(peak), [v / peak for v in rel[:-1]] + [0.0], True
    assert any(w > 1e-6 for w in weights[src + 1:]), f"no layer after the source ({src}) has weight"
    return src, weights, clipped


def aligned(fwd, rev):
    """Raise unless the reversed batch differs from the forward one only in its pixels."""
    for k in ("input_ids", "attention_mask", "video_grid_thw", "second_per_grid_ts"):
        if k in fwd or k in rev:
            assert torch.equal(torch.as_tensor(fwd[k]), torch.as_tensor(rev[k])), f"reversed batch differs in {k}"
    assert bool(fwd["attention_mask"][:, -1].all()), "a row does not end on a prompt token (padding is not on the left)"
