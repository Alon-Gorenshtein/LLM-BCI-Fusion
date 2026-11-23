"""Matplotlib figure kit.
Helvetica, colorblind-safe palette, 600 DPI PDF+PNG, no in-figure titles, panel labels, error bars,
invisible gridlines, top/right spines removed. Import set_style()/save()/panel() and build figures.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Lancet palette (3-colour, colorblind-safe) + Okabe-Ito for many categories
BLUE, GREY, SALMON = "#00468B", "#ADB6B6", "#FDAF91"
LABEL, MUTED = "#2B2B2B", "#6B7280"
OKABE = ["#E69F00", "#D55E00", "#CC79A7", "#0072B2", "#009E73", "#56B4E9", "#999999"]


# Reader-facing names for the 24 priors, matching the manuscript text. Full repository identifiers stay in the
# supplementary tables (eTables 15 and 24). A prior without an entry raises, so a new prior cannot reach a figure unnamed.
PRIOR_DISPLAY = {
    "ngram5": "5-gram, add-k",
    "ngram5_kn": "5-gram, Kneser-Ney",
    "ngram5_wiki_kn": "5-gram, KN (WikiText)",
    "gpt2": "GPT-2",
    "gpt2-large": "GPT-2 large",
    "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B": "Qwen2.5-3B",
    "Qwen/Qwen2.5-14B": "Qwen2.5-14B",
    "Qwen/Qwen2.5-32B": "Qwen2.5-32B",
    "Qwen/Qwen3.5-27B": "Qwen3.5-27B",
    "Qwen/Qwen3.6-35B-A3B": "Qwen3.6-35B-A3B",
    "google/gemma-2-2b-it": "Gemma-2-2B",
    "google/gemma-2-9b": "Gemma-2-9B",
    "google/gemma-2-27b": "Gemma-2-27B",
    "google/gemma-4-12b-it": "Gemma-4-12B",
    "google/recurrentgemma-2b": "RecurrentGemma-2B",
    "state-spaces/mamba-2.8b-hf": "Mamba-2.8B",
    "allenai/OLMo-2-1124-7B-Instruct": "OLMo-2-7B",
    "mistralai/Mistral-7B-v0.3": "Mistral-7B",
    "mistralai/Mixtral-8x7B-v0.1": "Mixtral-8x7B",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "EleutherAI/pythia-12b": "Pythia-12B",
    "deepseek-ai/DeepSeek-V2-Lite": "DeepSeek-V2-Lite",
    "openai/gpt-oss-20b": "gpt-oss-20b",
}


def display_name(prior: str) -> str:
    return PRIOR_DISPLAY[prior]


def set_style():
    plt.rcdefaults()   # a figure never inherits the style of one drawn before it in the same process
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9CA3AF", "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    })


def save(fig, path_no_ext):
    """Write both PDF (vector, journal-preferred) and PNG at 600 DPI."""
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_no_ext}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def panel(ax, letter):
    """Lowercase bold panel label (a/b/c) at the top-left, Nature convention."""
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", color=LABEL)


def faint_grid(ax, axis="y"):
    ax.grid(axis=axis, color="#F3F4F6", lw=0.6, zorder=0)


# Reminders encoded as comments (the traps from the origin run):
# - Bars/points that compare estimates MUST show 95% CI error bars (yerr=[lo,hi]).
# - For >3 categories use OKABE, not the 3-colour Lancet set.
# - Never put a title inside the figure; the caption (in the manuscript) carries it.
# - Smooth noisy hourly time-series with a centered rolling mean before plotting.
