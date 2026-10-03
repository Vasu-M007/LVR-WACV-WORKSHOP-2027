# G27 (PREREG amendment 5): Gemma-3-27B-it 4-bit. Pilot (grids 0-19, colour, both prefills) -> prefill rule ->
# competence rule -> if admitted, P1 on fresh grids 160-219.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=.venv/bin/python; M=gemma3-27b-4bit
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }

echo "== G27 pilot 'Answer:' $(date -u)"
$PY swap_pilot.py $M 20 "Answer:" colour 2>&1 | filt; echo "EXIT ${PIPESTATUS[0]}"
echo "== G27 pilot 'Answer: **' $(date -u)"
$PY swap_pilot.py $M 20 "Answer: **" colour 2>&1 | filt; echo "EXIT ${PIPESTATUS[0]}"
$PY choose_prefix.py $M --report 2>&1
P=$($PY choose_prefix.py $M)
OK=$($PY -c "
import pandas as pd
f = 'results/$M/' + ('swap_pilot.jsonl' if '$P' == 'Answer:' else 'swap_pilot_boldprefix.jsonl')
d = pd.read_json(f, lines=True); d = d[(d.family == 'minimal') & (d['mode'] == 'colour')]
print(int(d.groupby('cond').correct.mean()[['A_img_grid', 'B_txt_rows']].max() >= 0.40))")
echo "== G27 competence: $OK, prefix '$P' $(date -u)"
echo "ALLDONE $(date -u)"
# Amendment 9: labelled-text pilot arm (grids 0-19, colour) under the chosen prefill, for the H10 competence rule
echo "== G27 pilot, labelled-text arm (prefix '$P') $(date -u)"
$PY swap_confirm.py --model $M --prefix "$P" --grids 0-19 --exp pilot_L --conds L_txt_labelled --modes colour 2>&1 | filt
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
echo "ALLDONE2 $(date -u)"
