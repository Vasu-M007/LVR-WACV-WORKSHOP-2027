"""Shared look of the PRL figures: Times, 8 pt at printed size, one color per meaning in every figure."""
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
COL, FULL = 252 / 72.27, 516 / 72.27     # column and text width of the journal layout, in inches
ADDR, VALUE, STALE, OK, ROLE, INK, GREY, BAND = "#1F62BD", "#9C2F6F", "#C8461A", "#12875C", "#D99000", "#222222", "#777777", "#ECECEC"
MODELS = [("IVL", "InternVL"), ("7B", "Qwen 7B"), ("32B", "Qwen 32B"), ("GEM", "Gemma")]
plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}",
    "font.family": "serif", "text.usetex": True, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.spines.top": False, "axes.spines.right": False})
