#!/bin/bash
# Rest of job 182 (7B): it stopped at the arm C validator on a generator-flag bookkeeping bug (note 34d); arm C rows
# are complete and kept. Re-validates arm C with the fixed validator, then arm G and P22 as registered.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== p23 validate $(date -u)"
$PY analysis/p23_validate.py qwen2.5-vl-7b conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 validate $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g behaviour conf $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model qwen2.5-vl-7b --prefix 'Answer:' --grids 2600-2759 --mode behaviour --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g behaviour conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g routes conf $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model qwen2.5-vl-7b --prefix 'Answer:' --grids 2600-2759 --mode routes --layers 20,22,25 --lstar 22 --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g routes conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g validate $(date -u)"
$PY analysis/p23g_validate.py qwen2.5-vl-7b 2600-2759 conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g validate $S"
[ "$S" -eq 0 ] || exit 1
echo "== p22 conf $(date -u)"
$PY experiments/escape/p22_fields.py --model qwen2.5-vl-7b --prefix 'Answer:' --grids 2400-2559 --exp p22_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p22 conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p22 validate $(date -u)"
$PY analysis/p22_validate.py results/qwen2.5-vl-7b/p22_conf.jsonl 2400-2559 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p22 validate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
