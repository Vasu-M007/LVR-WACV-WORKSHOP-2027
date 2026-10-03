# Overnight confirmatory queue (PREREG.md). Each step logs to its own file; a failing step does not stop the queue.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=.venv/bin/python
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
while tmux has-session -t step1 2>/dev/null; do sleep 20; done
echo "step1 finished $(date -u)"

echo "== [1] InternVL3.5-8B pilot / format check (grids 0-19, colour) $(date -u)"
$PY swap_pilot.py internvl3.5-8b 20 "Answer:" colour 2>&1 | filt > logs/pilot_internvl_ans.log; echo "EXIT ${PIPESTATUS[0]}"
$PY swap_pilot.py internvl3.5-8b 20 "Answer: **" colour 2>&1 | filt > logs/pilot_internvl_bold.log; echo "EXIT ${PIPESTATUS[0]}"

for M in qwen2.5-vl-32b-4bit qwen2.5-vl-7b internvl3.5-8b; do $PY choose_prefix.py $M --report 2>&1; done

P32=$($PY choose_prefix.py qwen2.5-vl-32b-4bit)
echo "== [2] 32B confirm, prefix '$P32' $(date -u)"
$PY swap_confirm.py --model qwen2.5-vl-32b-4bit --prefix "$P32" --modes colour code 2>&1 | filt > logs/confirm_32b.log; echo "EXIT ${PIPESTATUS[0]}"

echo "== [3] 32B CoT noncancel5 (H7) $(date -u)"
$PY swap_cot_confirm.py --model qwen2.5-vl-32b-4bit 2>&1 | filt > logs/cot5_32b.log; echo "EXIT ${PIPESTATUS[0]}"

P7=$($PY choose_prefix.py qwen2.5-vl-7b)
echo "== [4] 7B confirm, prefix '$P7' $(date -u)"
$PY swap_confirm.py --model qwen2.5-vl-7b --prefix "$P7" --modes colour code 2>&1 | filt > logs/confirm_7b.log; echo "EXIT ${PIPESTATUS[0]}"

PI=$($PY choose_prefix.py internvl3.5-8b)
OK=$($PY -c "
import pandas as pd
f = 'results/internvl3.5-8b/' + ('swap_pilot.jsonl' if '$PI' == 'Answer:' else 'swap_pilot_boldprefix.jsonl')
d = pd.read_json(f, lines=True); d = d[(d.family == 'minimal') & (d['mode'] == 'colour')]
print(int(d.groupby('cond').correct.mean()[['A_img_grid', 'B_txt_rows']].max() >= 0.40))")
echo "== [5] InternVL competence (u=1 acc >= 0.40, image or text): $OK, prefix '$PI' $(date -u)"
if [ "$OK" = "1" ]; then
  $PY swap_confirm.py --model internvl3.5-8b --prefix "$PI" --modes colour code 2>&1 | filt > logs/confirm_internvl.log; echo "EXIT ${PIPESTATUS[0]}"
fi
echo "ALLDONE $(date -u)"
