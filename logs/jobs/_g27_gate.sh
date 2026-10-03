# shared by jobs 80/90: prints "1|<prefix>" if Gemma-27B passed the pre-registered competence rule on the pilot
cd /home/vasu/Desktop/lvr
M=gemma3-27b-4bit; P=$(.venv/bin/python choose_prefix.py $M 2>/dev/null) || { echo "0|"; exit; }
.venv/bin/python -c "
import pandas as pd
f = 'results/$M/' + ('swap_pilot.jsonl' if '$P' == 'Answer:' else 'swap_pilot_boldprefix.jsonl')
d = pd.read_json(f, lines=True); d = d[(d.family == 'minimal') & (d['mode'] == 'colour')]
print(str(int(d.groupby('cond').correct.mean()[['A_img_grid', 'B_txt_rows']].max() >= 0.40)) + '|$P')"
