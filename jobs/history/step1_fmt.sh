cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
F="grep -v -E 'Loading weights|Warning|prebuilt'"
echo "== 7B, Answer: =="; date -u
.venv/bin/python swap_pilot.py qwen2.5-vl-7b 20 "Answer:" all 2>&1 | grep -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT $?"
echo "== 7B, Answer: ** =="; date -u
.venv/bin/python swap_pilot.py qwen2.5-vl-7b 20 "Answer: **" all 2>&1 | grep -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT $?"
echo "== 32B, Answer: ** (codebook added) =="; date -u
.venv/bin/python swap_pilot.py qwen2.5-vl-32b-4bit 20 "Answer: **" all 2>&1 | grep -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT $?"; date -u
echo ALLDONE
