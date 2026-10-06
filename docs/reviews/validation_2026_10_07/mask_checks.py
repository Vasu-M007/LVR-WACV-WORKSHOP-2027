"""CPU-only checks of mask construction; run from repository root with PYTHONPATH=."""
import torch
from gridsim import interventions as iv

q = torch.randn(2, 4, 6, 8)
k = torch.randn(2, 2, 6, 8)
pairs = [(torch.tensor([4, 5]), torch.tensor([1, 2])),
         (torch.tensor([3, 5]), torch.tensor([0]))]
causal = torch.ones(2, 1, 6, 6, dtype=torch.bool).tril()
for mask in [None, causal, torch.zeros(2, 1, 6, 6).masked_fill(~causal, torch.finfo(torch.float32).min)]:
    for heads in [None, {2: torch.tensor([1, 3])}]:
        iv.set_knockout(0, pairs, heads=heads)
        m = iv._block(mask, q, k, 2)
        allowed = m if m.dtype == torch.bool else m == 0
        expected = torch.ones(2, 4 if heads else 1, 6, 6, dtype=torch.bool).tril()
        for b, (qs, ks) in enumerate(pairs):
            for h in ([1, 3] if heads else [0]):
                for qi in qs:
                    for ki in ks:
                        expected[b, h, qi, ki] = False
        assert torch.equal(allowed, expected)
iv.clear()
print('6 attention mask cases PASS')
