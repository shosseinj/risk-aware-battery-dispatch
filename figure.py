"""Small, deterministic figures for screen and print."""

from pathlib import Path
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
INK, TEAL, RUST, GRAY = "#223c52", "#007b74", "#b04c23", "#677788"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b5bfc6",
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e0e5e6",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "ytick.major.size": 0,
        "xtick.major.size": 3,
        "svg.hashsalt": "energy",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
    }
)


def save(fig):
    fig.savefig(OUT / "figure.svg", bbox_inches="tight", metadata={"Date": None})
    if os.getenv("PRINT_FIGURES"):
        folder = Path(os.environ["PRINT_FIGURES"])
        for ext in ("png", "pdf"):
            fig.savefig(folder / (HERE.name + "." + ext), bbox_inches="tight", dpi=96)
    plt.close(fig)
