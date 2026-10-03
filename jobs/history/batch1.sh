cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
F="minimal noop3 noncancel3 noop5 noncancel5"
.venv/bin/python run.py --exp E0p --model qwen2.5-vl-32b-4bit --prefix "Answer:" --grids 0-19 --conditions A_img_grid B_txt_rows --modes colour --families $F --bs 16 2>&1 | grep --line-buffered -E "DONE|Error|Traceback|items," | cut -c1-160
echo "STEP1 EXIT $?"
.venv/bin/python diag_swap.py qwen2.5-vl-32b-4bit "Answer:" 2>&1 | grep -v "Loading weights\|Warning\|prebuilt"
echo "STEP2 EXIT $?"
.venv/bin/python run.py --exp E0p --model qwen2.5-vl-7b --prefix "Answer:" --grids 0-19 --conditions A_img_grid B_txt_rows --modes colour --families $F 2>&1 | grep --line-buffered -E "DONE|Error|Traceback" | cut -c1-160
echo "STEP3 EXIT $?"
.venv/bin/python diag_swap.py qwen2.5-vl-7b "Answer:" 2>&1 | grep -v "Loading weights\|Warning\|prebuilt"
echo "ALL EXIT $?"
