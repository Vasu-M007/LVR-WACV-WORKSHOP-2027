"""Text-only scorer for language models (no vision): the same silent forced choice as gridsim.harness.Scorer
(next-token log-probabilities at the answer position after a prefill), for comparing a VLM with its base LLM on
identical text prompts."""
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LLM_IDS = {"qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct", "qwen3-8b": "Qwen/Qwen3-8B",
           "qwen2-7b-instruct": "Qwen/Qwen2-7B-Instruct", "qwen2.5-32b-instruct-4bit": "Qwen/Qwen2.5-32B-Instruct"}


class TextScorer:
    family = "text"
    img_tokens = None

    def __init__(self, model, answer_prefix=None, device="cuda"):
        mid = LLM_IDS[model]
        self.answer_prefix = answer_prefix
        self.tok = AutoTokenizer.from_pretrained(mid)
        self.tok.padding_side = "left"
        quant = None
        if model.endswith("-4bit"):
            from transformers import BitsAndBytesConfig
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                       llm_int8_skip_modules=["lm_head"])
        self.model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map=device,
                                                          attn_implementation="sdpa", quantization_config=quant).eval()
        self.device = device
        self.qwen3 = model.startswith("qwen3")
        self._tok_cache = {}

    def token_ids(self, word):
        if word in self._tok_cache:
            return self._tok_cache[word]
        ids = []
        sp = " " if self.answer_prefix and not self.answer_prefix.endswith("**") else ""
        for w in {sp + word, sp + word.lower(), sp + word.capitalize()}:
            t = self.tok(w, add_special_tokens=False).input_ids
            assert len(t) == 1, (w, t)
            ids.append(t[0])
        self._tok_cache[word] = sorted(set(ids))
        return self._tok_cache[word]

    def chat_text(self, prompt, has_image=False):
        assert not has_image
        kw = {"enable_thinking": False} if self.qwen3 else {}
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, **kw)
        return text + self.answer_prefix if self.answer_prefix else text

    @torch.no_grad()
    def score_pairs(self, pairs, keys, options, targets, ids, keep_hidden=False, use_vis_cache=True, pre_forward=None):
        texts = [self.chat_text(t) for _, t in pairs]
        enc = self.tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(self.device)
        if pre_forward is not None:
            pre_forward(enc, texts)
        out = self.model(**enc, use_cache=False)
        logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
        res = []
        for b in range(len(pairs)):
            scores = {label: torch.logsumexp(logp[b, self.token_ids(word)], dim=0).item()
                      for word, label in options[b].items()}
            pred = max(scores, key=scores.get)
            res.append(dict(id=ids[b], pred=pred, correct=pred == targets[b], scores=scores,
                            option_mass=math.fsum(math.exp(v) for v in scores.values()),
                            top_token=self.tok.decode(logp[b].argmax().item()),
                            n_tokens=int(enc["attention_mask"][b].sum()), n_image_tokens=0))
        return res, None
