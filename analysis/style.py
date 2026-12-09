import matplotlib as mpl

INK = "#1a1a1a"
GREY = "#6b6b6b"
BLUE = "#1f5a99"
ORANGE = "#c4590a"
TEAL = "#157a6e"
TINT_A = "#e3ebf5"
TINT_B = "#f3e4d6"
TINT_C = "#e6e6e6"

mpl.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 8.5,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.linewidth": 0.7,
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MM = 1 / 25.4
COL_W = 84 * MM
FULL_W = 174 * MM
