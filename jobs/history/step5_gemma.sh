# Gemma-3-12B-it (PREREG Amendment 4): pilot/format check -> competence rule -> confirmatory (colour + code incl. G/H/E).
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=.venv/bin/python
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
while tmux has-session -t step4 2>/dev/null; do sleep 20; done
echo "step4 finished $(date -u)"
echo "== pilot 'Answer:' $(date -u)"
$PY swap_pilot.py gemma3-12b 20 "Answer:" all 2>&1 | filt > logs/pilot_gemma_ans.log; echo "EXIT ${PIPESTATUS[0]}"
echo "== pilot 'Answer: **' $(date -u)"
$PY swap_pilot.py gemma3-12b 20 "Answer: **" all 2>&1 | filt > logs/pilot_gemma_bold.log; echo "EXIT ${PIPESTATUS[0]}"
$PY choose_prefix.py gemma3-12b --report 2>&1
P=$($PY choose_prefix.py gemma3-12b)
OK=$($PY -c "
import pandas as pd
f = 'results/gemma3-12b/' + ('swap_pilot.jsonl' if '$P' == 'Answer:' else 'swap_pilot_boldprefix.jsonl')
d = pd.read_json(f, lines=True); d = d[(d.family == 'minimal') & (d['mode'] == 'colour')]
print(int(d.groupby('cond').correct.mean()[['A_img_grid', 'B_txt_rows']].max() >= 0.40))")
echo "== competence (u=1 acc >= 0.40, image or text): $OK, prefix '$P' $(date -u)"
if [ "$OK" = "1" ]; then
  $PY swap_confirm.py --model gemma3-12b --prefix "$P" --modes colour code \
      --code-conds A_img_grid B_txt_rows G_pix_rows H_txt_ascii E_txt_padded 2>&1 | filt > logs/confirm_gemma.log
  echo "EXIT ${PIPESTATUS[0]}"
fi
echo "ALLDONE $(date -u)"
