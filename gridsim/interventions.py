"""Attention blocking for the causal tests (PREREG.md: H8, P3a', P3c).

At text-decoder layers >= CTRL.layer, the LAST query position (the answer position) is prevented from attending to a
per-item set of key positions (e.g. the source-state tokens). Every other position, and the vision tower, is untouched,
so information the state tokens passed to other positions earlier can still reach the answer: the test removes only the
answer position's own late, direct access to the given state.

P3c (attention knockout) generalises this: set_knockout() hides, per batch row, a set of KEY positions (one cell's
tokens) from an arbitrary set of QUERY positions (e.g. every later token, only the swap steps, or only the question).

Implemented by wrapping the "sdpa" attention function: only text-decoder attention modules (TEXT_ATTN) with
layer_idx >= CTRL.layer are affected."""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


class _Ctrl:
    layer = 10 ** 9   # no blocking by default
    positions = None  # list (per batch row) of LongTensors of key positions to hide from the last query position
    pairs = None      # P3c: list (per batch row) of (query LongTensor, key LongTensor): keys hidden from those queries
    calls = 0         # number of attention calls that were modified (sanity check)


CTRL = _Ctrl()
# text-decoder attention classes (Qwen2.5-VL; InternVL3.5's Qwen3 LLM; Gemma-3); vision-tower classes are never touched
TEXT_ATTN = {"Qwen2_5_VLAttention", "Qwen3Attention", "Gemma3Attention"}
_orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]


def _block(attention_mask, query, key):
    b, _, q, _ = query.shape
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
    for row, (qp, kp) in enumerate(CTRL.pairs or []):
        if len(qp) and len(kp):
            m[row][:, qp[:, None], kp[None, :]] = val   # m[row] is a view, so this writes into m
    return m


def _masked_sdpa(module, query, key, value, attention_mask, **kw):
    if ((CTRL.positions is not None or CTRL.pairs is not None) and type(module).__name__ in TEXT_ATTN
            and module.layer_idx >= CTRL.layer):
        attention_mask = _block(attention_mask, query, key)
        CTRL.calls += 1
    return _orig_sdpa(module, query, key, value, attention_mask, **kw)


ALL_ATTENTION_FUNCTIONS["sdpa"] = _masked_sdpa


def set_block(layer, positions):
    CTRL.layer, CTRL.positions, CTRL.pairs, CTRL.calls = layer, positions, None, 0


def set_knockout(layer, pairs):
    """pairs: per batch row, (query positions, key positions) in the padded sequence."""
    CTRL.layer, CTRL.positions, CTRL.pairs, CTRL.calls = layer, None, pairs, 0


def clear():
    CTRL.layer, CTRL.positions, CTRL.pairs = 10 ** 9, None, None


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
