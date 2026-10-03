# H8 causal test (PREREG Amendment 2), queued after step2
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
while tmux has-session -t step2 2>/dev/null; do sleep 20; done
echo "step2 finished $(date -u)"
.venv/bin/python h8_mask.py --model qwen2.5-vl-7b --prefix "Answer:" --grids 100-159 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
.venv/bin/python analyse_h8.py results/qwen2.5-vl-7b/h8_mask.jsonl
echo ALLDONE
