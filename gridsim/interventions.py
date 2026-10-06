"""Attention blocking for the causal tests (PREREG.md: H8, P3a', P3c).

At text-decoder layers >= CTRL.layer, the LAST query position (the answer position) is prevented from attending to a
per-item set of key positions (e.g. the source-state tokens). Every other position, and the vision tower, is untouched,
so information the state tokens passed to other positions earlier can still reach the answer: the test removes only the
answer position's own late, direct access to the given state.

P3c (attention knockout) generalises this: set_knockout() hides, per batch row, a set of KEY positions (one cell's
tokens) from an arbitrary set of QUERY positions (e.g. every later token, only the swap steps, or only the question).
P3e adds two things: set_knockout(..., heads={layer: [head, ...]}) restricts the knockout to chosen query heads, and
set_record() measures, without changing anything, how much attention chosen query positions give to chosen key sets
(per layer and head), computed from the same query/key tensors and mask the model uses.

Implemented by wrapping the "sdpa" attention function: only text-decoder attention modules (TEXT_ATTN) with
layer_idx >= CTRL.layer are affected."""
import warnings

import torch
import transformers
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# The wrapper relies on the signature and mask conventions of the sdpa attention function, which are library internals.
# Every result was produced with transformers 5.18.0 (pinned in pyproject.toml); the CPU checks of the mask code are
# docs/reviews/validation_2026_10_07/mask_checks.py.
TESTED_TRANSFORMERS = "5.18.0"
if transformers.__version__ != TESTED_TRANSFORMERS:
    warnings.warn(f"gridsim.interventions was tested with transformers {TESTED_TRANSFORMERS}, found "
                  f"{transformers.__version__}: re-run the mask checks before trusting knockouts or patches")


class _Ctrl:
    layer = 10 ** 9   # no blocking by default
    positions = None  # list (per batch row) of LongTensors of key positions to hide from the last query position
    pairs = None      # P3c: list (per batch row) of (query LongTensor, key LongTensor): keys hidden from those queries
    heads = None      # P3e: {layer_idx: LongTensor of query heads}; with `pairs`, only these heads (and layers) are blocked
    record = None     # P3e: list (per batch row) of (query LongTensor, [key LongTensor, ...]) whose attention is measured
    rec = None        # P3e: {layer_idx: float tensor (batch, heads, n_key_sets)}: mean attention mass per key set
    calls = 0         # number of attention calls that were modified (sanity check)


CTRL = _Ctrl()
# text-decoder attention classes (Qwen2.5-VL; InternVL3.5's Qwen3 LLM; Gemma-3); vision-tower classes are never touched
TEXT_ATTN = {"Qwen2_5_VLAttention", "Qwen3Attention", "Gemma3Attention"}
_orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]


def _block(attention_mask, query, key, layer_idx=None):
    b, n_heads, q, _ = query.shape
    k = key.shape[-2]
    if attention_mask is None:   # causal-skip case (no padding): materialise the causal mask
        m = torch.ones(q, k, dtype=torch.bool, device=query.device).tril(diagonal=k - q)[None, None].expand(b, 1, q, k)
        m = m.clone()
    else:
        m = attention_mask.clone()
    val = False if m.dtype == torch.bool else torch.finfo(m.dtype).min   # bool mask, or additive float mask
    for row, pos in enumerate(CTRL.positions or []):
        if len(pos):
            m[row, :, -1, pos] = val
    if CTRL.heads is not None:   # head-specific: give the mask one slice per query head, block only the chosen heads
        hs = CTRL.heads.get(layer_idx)
        if m.shape[1] != n_heads:
            m = m.expand(b, n_heads, q, k).clone()
        for row, (qp, kp) in enumerate(CTRL.pairs or []):
            if hs is not None and len(qp) and len(kp):
                m[row][hs[:, None, None], qp[None, :, None], kp[None, None, :]] = val
        return m
    for row, (qp, kp) in enumerate(CTRL.pairs or []):
        if len(qp) and len(kp):
            m[row][:, qp[:, None], kp[None, :]] = val   # m[row] is a view, so this writes into m
    return m


def _record(module, query, key, attention_mask, scaling):
    """Attention probabilities of the recorded query rows (all heads), summed over each key set, averaged over rows."""
    b, n_heads, q, _ = query.shape
    k = key.shape[-2]
    g = n_heads // key.shape[1]
    out = torch.zeros(b, n_heads, len(CTRL.record[0][1]), dtype=torch.float32)
    for row, (qp, key_sets) in enumerate(CTRL.record):
        kk = key[row].repeat_interleave(g, dim=0) if g > 1 else key[row]           # (heads, k, d)
        sc = torch.matmul(query[row][:, qp, :].float(), kk.float().transpose(-1, -2)) * scaling   # (heads, nq, k)
        if attention_mask is None:
            allowed = torch.arange(k, device=sc.device)[None, :] <= (qp + (k - q))[:, None]
            sc = sc.masked_fill(~allowed[None], float("-inf"))
        else:
            mr = attention_mask[row][:, qp, :]
            sc = sc.masked_fill(~mr, float("-inf")) if mr.dtype == torch.bool else sc + mr.float()
        pr = torch.softmax(sc, dim=-1)
        for j, kp in enumerate(key_sets):
            out[row, :, j] = pr[:, :, kp].sum(-1).mean(-1).cpu() if len(kp) else 0.0
    CTRL.rec[module.layer_idx] = out


def _masked_sdpa(module, query, key, value, attention_mask, **kw):
    if CTRL.record is not None and type(module).__name__ in TEXT_ATTN:
        _record(module, query, key, attention_mask, kw.get("scaling", None) or module.scaling)
    if ((CTRL.positions is not None or CTRL.pairs is not None) and type(module).__name__ in TEXT_ATTN
            and module.layer_idx >= CTRL.layer):
        attention_mask = _block(attention_mask, query, key, module.layer_idx)
        CTRL.calls += 1
    return _orig_sdpa(module, query, key, value, attention_mask, **kw)


ALL_ATTENTION_FUNCTIONS["sdpa"] = _masked_sdpa


def set_block(layer, positions):
    CTRL.layer, CTRL.positions, CTRL.pairs, CTRL.calls = layer, positions, None, 0


def set_knockout(layer, pairs, heads=None):
    """pairs: per batch row, (query positions, key positions) in the padded sequence. heads: optional
    {layer_idx: LongTensor of query heads}; then only those heads in those layers are blocked."""
    CTRL.layer, CTRL.positions, CTRL.pairs, CTRL.heads, CTRL.calls = layer, None, pairs, heads, 0


def set_record(rows):
    """rows: per batch row, (query positions, [key positions per key set]). Attention is measured, not changed."""
    CTRL.record, CTRL.rec = rows, {}


def clear():
    CTRL.layer, CTRL.positions, CTRL.pairs, CTRL.heads, CTRL.record = 10 ** 9, None, None, None, None


def spans(tok, chat_text, n_image_tokens, image_token, pieces):
    """Token positions (in the unpadded sequence) for each named substring of chat_text.
    The image placeholder is expanded to n_image_tokens copies first, as the Qwen processor does.
    pieces: {name: substring}; name "image" is resolved to the image-pad positions. Returns ({name: [positions]}, ids)."""
    text = chat_text.replace(image_token, image_token * n_image_tokens) if n_image_tokens else chat_text
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    out = {}
    for name, sub in pieces.items():
        if name == "image":
            pad = tok.convert_tokens_to_ids(image_token)
            out[name] = [i for i, t in enumerate(ids) if t == pad]
            continue
        s = text.find(sub)
        assert s >= 0, (name, sub)
        e = s + len(sub)
        out[name] = [i for i, (a, b) in enumerate(offs) if a < e and b > s and b > a]
    return out, ids
