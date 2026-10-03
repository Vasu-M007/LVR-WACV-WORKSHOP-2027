# shared by Gemma-27B jobs: prints "<ok_H1-H9>|<ok_H10>|<prefix>" from the pilot (pre-registered rules; amendment 9)
cd /home/vasu/Desktop/lvr
export PYTHONPATH=$PWD
M=gemma3-27b-4bit; P=$(.venv/bin/python experiments/swaps/choose_prefix.py $M 2>/dev/null) || { echo "0|0|"; exit; }
.venv/bin/python -c "
import os, pandas as pd
f = 'results/$M/' + ('swap_pilot.jsonl' if '$P' == 'Answer:' else 'swap_pilot_boldprefix.jsonl')
d = pd.read_json(f, lines=True); d = d[(d.family == 'minimal') & (d['mode'] == 'colour')]
acc = d.groupby('cond').correct.mean()
ab = acc[['A_img_grid', 'B_txt_rows']].max() >= 0.40
L = 0.0
if os.path.exists('results/$M/pilot_L.jsonl'):
    l = pd.read_json('results/$M/pilot_L.jsonl', lines=True); L = l[l.family == 'minimal'].correct.mean()
al = max(acc['A_img_grid'], L) >= 0.40
print(f'{int(ab)}|{int(al)}|$P')"
