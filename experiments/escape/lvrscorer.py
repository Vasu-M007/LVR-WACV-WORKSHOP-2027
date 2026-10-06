"""Latent-visual-reasoning scorer (escape sprint). Silent forced choice for LVR-trained Qwen2.5-VL checkpoints, with
the latent loop of the LVR code base ("steps" decoding): after <|lvr_start|>, the final-layer hidden state (post-norm)
at the last position is fed back as the next input embedding for K steps; then <|lvr_end|><answer> is appended and the
answer is scored at the next token over the options (space-prefixed, as after "Answer:").

Implemented with hooks on the standard HF model: a forward hook on the token-embedding layer writes the stored latents
at the <|lvr|> placeholder positions; a hook on the final norm captures the last hidden state. Each latent step re-runs
the (truncated) sequence without a KV cache, so position ids and image placement are computed exactly as in prefill.
Also returns, per latent, its cosine similarity to the mean visual embedding (merger output) of each grid cell."""
import math

import torch

from gridsim import harness
from gridsim.harness import Scorer
from gridsim.positions import cell_tokens

harness.MODEL_IDS.update({"lvr-7b": "vincentleebang/LVR-7B", "monet-7b": "NOVAglow646/Monet-7B",
                          "covt-7b": "Wakals/CoVT-7B-seg_depth_dino", "deepsketcher-7b": "Rex1090/DeepSketcher"})

# per method: start, latent placeholder, end, text after the latent block
LATENT_FORMAT = {
    "lvr-7b": ("<|lvr_start|>", "<|lvr|>", "<|lvr_end|>"),
    "monet-7b": ("<abs_vis_token>", "<abs_vis_token_pad>", "</abs_vis_token>"),
}


class LatentScorer(Scorer):
    def __init__(self, model, K=8, after="<answer>", latent=True, **kw):
        self.replace = "own"   # own | pad | random | mean | other
        self.override = None   # (B, K, H) latents used when replace == 'other'
        super().__init__(model, answer_prefix=None, **kw)
        self.K, self.after, self.latent = K, after, latent
        self.answer_prefix = after   # token_ids(): space-prefixed answer tokens after a non-"**" prefix
        self.fmt = LATENT_FORMAT.get(model)
        lm = self.model.model.language_model
        self._lat, self._last = None, None
        if self.fmt:
            self.lat_id = self.tok.convert_tokens_to_ids(self.fmt[1])
            assert self.lat_id != self.tok.unk_token_id

            def emb_hook(mod, inp, out):
                if self._lat is None:
                    return out
                ids = inp[0]
                m = ids == self.lat_id
                n = int(m.sum(1)[0])
                if n:
                    out = out.clone()
                    out[m] = self._lat[:, :n].reshape(-1, out.shape[-1]).to(out.dtype)
                return out
            lm.embed_tokens.register_forward_hook(emb_hook)

        def norm_hook(mod, inp, out):
            self._last = out[:, -1, :].detach()
        lm.norm.register_forward_hook(norm_hook)
        self.ctok = cell_tokens(int(round(math.sqrt(self.img_tokens))))

    @torch.no_grad()
    def forward(self, enc, keys=None, output_hidden_states=False):
        """As Scorer.forward, but logits only at the last position (logits_to_keep=1)."""
        kw = dict(enc.items())
        if keys is not None:
            kw.pop("pixel_values")
            kw["mm_encoder_outputs"] = {"image": self.image_features(enc, keys)}
        return self.model(**kw, use_cache=False, logits_to_keep=1)

    def suffix(self, K):
        if not (self.latent and self.fmt):
            return self.after
        s, p, e = self.fmt
        return s + p * K + e + self.after

    @torch.no_grad()
    def score_pairs(self, pairs, keys, options, targets, ids, keep_hidden=False, use_vis_cache=True, pre_forward=None,
                    K=None):
        K = self.K if K is None else K
        has_img = pairs[0][0] is not None
        texts = [self.chat_text(t, has_img) for _, t in pairs]   # answer_prefix is appended by chat_text: strip it
        texts = [t[:-len(self.answer_prefix)] if t.endswith(self.answer_prefix) else t for t in texts]
        full = [t + self.suffix(K) for t in texts]
        enc = self.processor(text=full, images=self.batch_images([p[0] for p in pairs]) if has_img else None,
                             padding=True, return_tensors="pt", **(self.proc_kw if has_img else {})).to(self.device)
        use_keys = keys if (has_img and use_vis_cache) else None
        B, L = enc["input_ids"].shape
        lat_info = None
        if self.latent and self.fmt and K > 0:
            pos = (enc["input_ids"][0] == self.lat_id).nonzero().flatten().tolist()
            assert len(pos) == K and all((enc["input_ids"][:, pos] == self.lat_id).all(0).tolist())
            self._lat = torch.zeros(B, K, self.model.config.text_config.hidden_size, device=self.device)
            for t in range(K):
                sub = {k: (v[:, :pos[t]] if torch.is_tensor(v) and v.dim() == 2 and v.shape == (B, L) else v)
                       for k, v in enc.items()}
                self.forward(sub, use_keys)
                self._lat[:, t] = self._last
            lat_info = self.latent_cell_sims(enc, keys) if has_img else None
            self.own_latents = self._lat.detach().clone()
            if self.replace == "random":
                g = torch.Generator(device=self.device).manual_seed(0)
                z = torch.randn(self._lat.shape, generator=g, device=self.device)
                self._lat = z / z.norm(dim=-1, keepdim=True) * self._lat.norm(dim=-1, keepdim=True)
            elif self.replace == "mean":
                self._lat = self._lat.mean(0, keepdim=True).expand_as(self._lat).clone()
            elif self.replace == "other":
                self._lat = self.override.to(self._lat.dtype)
            elif self.replace == "pad":
                self._lat = None
        if pre_forward is not None:
            pre_forward(enc, full)
        out = self.forward(enc, use_keys)
        self._lat_saved, self._lat = self._lat, None
        logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
        res = []
        for b in range(B):
            scores = {label: torch.logsumexp(logp[b, self.token_ids(word)], dim=0).item()
                      for word, label in options[b].items()}
            pred = max(scores, key=scores.get)
            r = dict(id=ids[b], pred=pred, correct=pred == targets[b], scores=scores,
                     option_mass=math.fsum(math.exp(v) for v in scores.values()),
                     top_token=self.tok.decode(logp[b].argmax().item()), n_tokens=int(enc["attention_mask"][b].sum()))
            if lat_info is not None:
                r["lat_sims"] = lat_info[b]
            res.append(r)
        return res, None

    @torch.no_grad()
    def latent_cell_sims(self, enc, keys):
        """[K][9] cosine similarities between each latent and each cell's mean visual embedding (merger output)."""
        feats = self.image_features(enc, keys).pooler_output   # tuple of (n_tokens, H) per image
        out = []
        for b in range(len(feats)):
            f = feats[b].float()
            cells = torch.stack([f[self.ctok[k]].mean(0) for k in range(9)])        # (9, H)
            lat = self._lat[b].float()                                                # (K, H)
            mu = cells.mean(0, keepdim=True)   # centred: what distinguishes one cell from the others
            sims = torch.nn.functional.cosine_similarity((lat - mu)[:, None, :], (cells - mu)[None, :, :], dim=-1)
            out.append([[round(x, 4) for x in row] for row in sims.tolist()])
        return out
