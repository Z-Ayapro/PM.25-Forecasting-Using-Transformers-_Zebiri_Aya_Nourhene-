"""Shared matplotlib style (validated colour-blind-safe palette)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import config as C
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#eaf3fd", "#257de0", "#0a2f5c"])
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1c5fb0", "#f0f0f0", "#c94f12"])
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 170, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b5b5b5", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8})


def save(fig, name, tight=True):
    C.FIGS.mkdir(parents=True, exist_ok=True)
    if tight: fig.tight_layout()
    fig.savefig(C.FIGS / f"{name}.png", bbox_inches="tight"); plt.close(fig)
