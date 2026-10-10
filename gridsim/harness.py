"""Model harness: silent forced-choice scoring of items with Qwen2.5-VL (next-token logits at
the answer position, no generated text)."""
import math

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling

from .grid import COLOURS, CONDITIONS
from .items import prompt_for


def image_key(item):
    """Items whose input images are pixel-identical share a key."""
    kind = CONDITIONS[item["condition"]][0]
    return ("blank",) if kind == "blank" else (kind, tuple(item["colours"]))

MODEL_IDS = {"qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct", "qwen2.5-vl-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
             "qwen3-vl-8b": "Qwen/Qwen3-VL-8B-Instruct",
             "qwen2.5-vl-32b-4bit": "Qwen/Qwen2.5-VL-32B-Instruct",   # *-4bit: NF4 language model, bf16 vision
             "internvl3.5-8b": "OpenGVLab/InternVL3_5-8B-HF", "gemma3-12b": "google/gemma-3-12b-it",
             "gemma3-27b-4bit": "google/gemma-3-27b-it",
             "ministral3-14b": "mistralai/Ministral-3-14B-Instruct-2512-BF16",   # P17 candidate (failed its gate)
             "idefics3-8b": "HuggingFaceM4/Idefics3-8B-Llama3",   # P17 candidate: Llama-3.1-8B language model (bf16)
             # OLMo-3 language model; local bf16 copy of allenai/Molmo2-O-7B at revision 78441065 (tools/fetch_bf16.py);
             # its custom code needs transformers 4.57 (run with .venv-molmo)
             "molmo2-o-7b": "models_local/molmo2-o-7b-bf16"}
# Hub snapshots used for every result in the paper (the only snapshot of each in the local cache, downloaded on 2 Oct
# 2026 before any confirmatory run); loading by hash keeps reruns on the same weights, processor and chat template.
MODEL_REVISIONS = {"qwen2.5-vl-7b": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
                   "qwen2.5-vl-32b-4bit": "7cfb30d71a1f4f49a57592323337a4a4727301da",
                   "internvl3.5-8b": "741a7d03020411e666c6109218ab71e08151ef86",
                   "gemma3-27b-4bit": "005ad3404e59d6023443cb575daa05336842228a",
                   "ministral3-14b": "3cea74c1ebaf5ce5f5a2553de470e2ceab825142",   # downloaded 8 Oct 2026, before any P17 data
                   "idefics3-8b": "fddb4ff79181e55a994674777e06cd5456ce3dc3"}   # downloaded 8 Oct 2026, before any of its data
# modules kept in bf16 when the language model is loaded in 4-bit (vision encoder, projector, output head)
SKIP_4BIT = {"gemma3": ["vision_tower", "multi_modal_projector", "lm_head"]}


class Scorer:
    def __init__(self, model="qwen2.5-vl-7b", attn="sdpa", device="cuda", answer_prefix=None):
        """answer_prefix: text pre-filled at the start of the assistant turn (e.g. "Answer:"); the answer is then
        scored at the next token, using the space-prefixed forms of the answer words."""
        self.answer_prefix = answer_prefix
        mid, rev = MODEL_IDS[model], MODEL_REVISIONS.get(model)
        remote = {"trust_remote_code": True} if model.startswith("molmo2") else {}
        self.processor = AutoProcessor.from_pretrained(mid, revision=rev, **remote)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        family = ("qwen3-vl" if model.startswith("qwen3") else "internvl" if model.startswith("internvl")
                  else "gemma3" if model.startswith("gemma3") else "mistral3" if model.startswith("ministral3")
                  else "idefics3" if model.startswith("idefics3") else "molmo2" if model.startswith("molmo2")
                  else "qwen2.5-vl")
        quant = None
        if model.endswith("-4bit"):
            from transformers import BitsAndBytesConfig
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                       llm_int8_skip_modules=SKIP_4BIT.get(family, ["visual", "lm_head"]))
        self.model = AutoModelForImageTextToText.from_pretrained(mid, revision=rev, dtype=torch.bfloat16, attn_implementation=attn,
                                                                 device_map=device, quantization_config=quant, **remote).eval()
        self.device = device
        self.family = family
        if self.family == "internvl":   # one 448-px tile per image (no dynamic tiling): 256 visual tokens
            self.image_pad_id, self.img_tokens, self.proc_kw = self.processor.image_token_id, 256, {"crop_to_patches": False}
        elif self.family == "gemma3":   # one 896-px SigLIP view (pan-and-scan off): 256 soft image tokens
            self.image_pad_id, self.img_tokens, self.proc_kw = self.tok.image_token_id, 256, {"do_pan_and_scan": False}
        elif self.family == "mistral3":   # Pixtral encoder at native size: 28-px tokens (14-px patches, 2x2 merge)
            self.image_pad_id, self.img_tokens, self.proc_kw = self.processor.image_token_id, 324, {}
        elif self.family == "molmo2":   # one 378-px crop plus the global view (max_crops 1)
            self.image_pad_id, self.img_tokens, self.proc_kw = self.tok.convert_tokens_to_ids("<im_patch>"), None, {"max_crops": 1}
        elif self.family == "idefics3":   # one 364-px SigLIP view (image splitting off), pixel shuffle 2: 169 tokens
            self.image_pad_id, self.img_tokens, self.proc_kw = self.processor.image_token_id, 169, {"do_image_splitting": False}
        else:
            self.image_pad_id, self.img_tokens, self.proc_kw = self.tok.convert_tokens_to_ids("<|image_pad|>"), 324, {}
        self._vis_cache, self._tok_cache = {}, {}

    def token_ids(self, word):
        """Single-token ids for the lower-case and capitalised forms of an answer word."""
        if word in self._tok_cache:
            return self._tok_cache[word]
        ids = []
        # after a prefill ending in a word/colon the answer token carries a leading space; after "**" it does not
        sp = " " if self.answer_prefix and not self.answer_prefix.endswith("**") else ""
        for w in {sp + word, sp + word.lower(), sp + word.capitalize()}:
            t = self.tok(w, add_special_tokens=False).input_ids
            assert len(t) == 1, (w, t)
            ids.append(t[0])
        self._tok_cache[word] = sorted(set(ids))
        return self._tok_cache[word]

    def options(self, item):
        present = [c for c in COLOURS if c in item["colours"]]   # forced choice over the colours on the grid
        if item["mode"] == "colour":
            return {c: c for c in present}
        return {item["codebook"][c]: c for c in present}   # code -> colour

    def batch_images(self, images):
        """Gemma-3's processor wants one list of images per prompt; the Qwen / InternVL processors take a flat list."""
        return [[im] for im in images] if self.family in ("gemma3", "idefics3") else images

    def chat_text(self, prompt, has_image):
        """prompt: the user text, or (lead, text) to place `lead` before the image (P9b); the image comes first otherwise."""
        lead, prompt = prompt if isinstance(prompt, tuple) else (None, prompt)
        content = ([{"type": "text", "text": lead}] if lead else []) + ([{"type": "image"}] if has_image else []) \
            + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True)
        return text + self.answer_prefix if self.answer_prefix else text

    def encode(self, items):
        pairs = [prompt_for(it, self.family) for it in items]
        has_img = [p[0] is not None for p in pairs]
        assert len(set(has_img)) == 1, "a batch must be all-image or all-text"
        texts = [self.chat_text(t, has_img[0]) for _, t in pairs]
        images = self.batch_images([p[0] for p in pairs]) if has_img[0] else None
        enc = self.processor(text=texts, images=images, padding=True, return_tensors="pt",
                             **(self.proc_kw if images else {})).to(self.device)
        keys = [image_key(it) for it in items] if images is not None else None   # identical images share features
        return enc, keys

    @torch.no_grad()
    def image_features(self, enc, keys):
        """Per-image vision-encoder outputs, computed once per distinct image and cached."""
        sizes = enc["image_grid_thw"].prod(-1).tolist()
        chunks = torch.split(enc["pixel_values"], sizes)
        missing = {}
        for k, chunk, thw in zip(keys, chunks, enc["image_grid_thw"]):
            if k not in self._vis_cache and k not in missing:
                missing[k] = (chunk, thw)
        if missing:
            pv = torch.cat([c for c, _ in missing.values()])
            thw = torch.stack([t for _, t in missing.values()])
            out = self.model.model.get_image_features(pv, thw, return_dict=True)
            deep = getattr(out, "deepstack_features", None)   # Qwen3-VL: per-layer lists of per-image features
            self._vis_cls = type(out)
            for i, k in enumerate(missing):
                self._vis_cache[k] = (out.pooler_output[i], [layer[i] for layer in deep] if deep else None)
        pooled = tuple(self._vis_cache[k][0] for k in keys)
        if self._vis_cache[keys[0]][1] is None:
            return BaseModelOutputWithPooling(pooler_output=pooled)
        n_layers = len(self._vis_cache[keys[0]][1])
        deep = [tuple(self._vis_cache[k][1][j] for k in keys) for j in range(n_layers)]
        return self._vis_cls(pooler_output=pooled, deepstack_features=deep)

    @torch.no_grad()
    def forward(self, enc, keys=None, output_hidden_states=False):
        kw = dict(enc.items())
        if keys is not None and self.family.startswith("qwen"):   # the vision-feature cache is Qwen-specific
            kw.pop("pixel_values")
            kw["mm_encoder_outputs"] = {"image": self.image_features(enc, keys)}
        return self.model(**kw, output_hidden_states=output_hidden_states, use_cache=False)

    @torch.no_grad()
    def score(self, items, keep_hidden=False, use_vis_cache=True):
        pairs = [prompt_for(it, self.family) for it in items]
        keys = [image_key(it) for it in items]
        return self.score_pairs(pairs, keys, [self.options(it) for it in items], [it["target"] for it in items],
                                [it["id"] for it in items], keep_hidden, use_vis_cache)

    @torch.no_grad()
    def score_pairs(self, pairs, keys, options, targets, ids, keep_hidden=False, use_vis_cache=True, pre_forward=None):
        """pairs: [(PIL image or None, prompt)]; keys: image cache keys; options: [{answer word: label}].
        pre_forward(enc, texts): optional callback run on the padded batch before the forward pass (used by H8)."""
        has_img = {p[0] is not None for p in pairs}
        assert len(has_img) == 1, "a batch must be all-image or all-text"
        has_img = has_img.pop()
        texts = [self.chat_text(t, has_img) for _, t in pairs]
        enc = self.processor(text=texts, images=self.batch_images([p[0] for p in pairs]) if has_img else None, padding=True,
                             return_tensors="pt", **(self.proc_kw if has_img else {})).to(self.device)
        if pre_forward is not None:
            pre_forward(enc, texts)
        out = self.forward(enc, keys if (has_img and use_vis_cache) else None, output_hidden_states=keep_hidden)
        logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
        res = []
        for b in range(len(pairs)):
            scores = {label: torch.logsumexp(logp[b, self.token_ids(word)], dim=0).item()
                      for word, label in options[b].items()}
            pred = max(scores, key=scores.get)
            res.append(dict(id=ids[b], pred=pred, correct=pred == targets[b], scores=scores,
                            option_mass=math.fsum(math.exp(v) for v in scores.values()),
                            top_token=self.tok.decode(logp[b].argmax().item()),
                            n_tokens=int(enc["attention_mask"][b].sum()),
                            n_image_tokens=int((enc["input_ids"][b] == self.image_pad_id).sum())))
        hidden = None
        if keep_hidden:   # answer position, every layer (embeddings + each decoder layer), fp16
            hidden = torch.stack([h[:, -1, :] for h in out.hidden_states], dim=1).half().cpu()
        return res, hidden

    @torch.no_grad()
    def generate(self, items, max_new_tokens=5):
        enc, _ = self.encode(items)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]
