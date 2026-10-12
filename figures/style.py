"""One visual grammar for every paper figure.

Colour carries meaning, the same in every figure; models are told apart by marker shape (and grey shades in bars),
never by colour. The five hues were checked for colour-vision separation (protan/deutan/tritan simulation, OKLab
distance x100 >= 8.8 for every pair that can share a plot; normal-vision distance >= 15). Aqua is light on white, so it
is used for marks and fills with a legend or direct label, never as text colour.
Figures are drawn at their printed width so that type prints at its nominal size (7-8 pt, nothing below 6 pt)."""
import matplotlib.pyplot as plt

TEXTW, COLW = 6.875, 3.25            # WACV text and column widths (inches)

SEM = {
    "correct": "#1baf7a",    # correct answers, accuracy, the named (tagged) tile
    "address": "#2a78d6",    # the address: the source's position, the target's own value in the source's cell
    "role": "#eda100",       # the object the target's own instruction copies from
    "value": "#9c2f6f",      # the source's value / content carried by the patch
    "stale": "#d95926",      # stale answers (the queried cell's original content)
    "other": "#b5b5b5",      # everything else
    "letter": "#7a7a7a",     # the source's code letter
    "ink": "#222222", "muted": "#8a8a8a", "rule": "#d9d9d9", "band": "#f2f2f2",
}
# models: shape + grey (bars); order and labels used in every figure
MODELS = [("internvl3.5-8b", "InternVL3.5-8B"), ("gemma3-27b-4bit", "Gemma-3-27B"), ("qwen2.5-vl-7b", "Qwen2.5-VL-7B"),
          ("qwen2.5-vl-32b-4bit", "Qwen2.5-VL-32B")]
MARK = {"internvl3.5-8b": "o", "gemma3-27b-4bit": "s", "qwen2.5-vl-7b": "^", "qwen2.5-vl-32b-4bit": "D"}
GREY = {"internvl3.5-8b": "#2b2b2b", "gemma3-27b-4bit": "#6b6b6b", "qwen2.5-vl-7b": "#a3a3a3", "qwen2.5-vl-32b-4bit": "#cfcfcf"}


def apply():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5,
        "axes.labelsize": 7.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
        "axes.linewidth": 0.6, "axes.edgecolor": "#444444", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.color": "#444444", "ytick.color": "#444444",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlepad": 3,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.015, "pdf.fonttype": 42,
    })
