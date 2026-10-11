# Derived CLEVR metadata

Selected-scene metadata derived from the official CLEVR v1.0 validation scene file (Johnson et al., CVPR 2017;
https://cs.stanford.edu/people/jcjohns/clevr/), licensed CC BY 4.0. Images are not redistributed: fetch them with
`tools/clevr_fetch.py get <dir> CLEVR_v1.0/images/val/<file>` (range requests on the official archive).

- `p21_scenes.json`: P21 selection (`tools/p21_select.py`): 30 development, 120 confirmation, 120 reserve scenes.
- `p23_pairs.json`: P23 selection and pairing (`tools/p23_select.py`): 24 development and 158 confirmation pairs,
  with role/tag assignments and code books; scenes disjoint from every P21-selected or P21-fetched scene.
  sha256 7998776a2792961b32a00a671952cfd624924ea97555f826f5c22d4f81b7b372.
