"""Results figure for the FingerPass showcase (numbers from the saved evaluations)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE})
fig = plt.figure(figsize=(13.5, 7.6), dpi=200)
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.3], hspace=0.55, wspace=0.5, left=0.105, right=0.97, top=0.80, bottom=0.135)
fig.text(0.03, 0.945, "FingerPass on the Sharpa Wave hand: results in simulation", fontsize=17, fontweight="bold")
fig.text(0.03, 0.887, "One round = the pen is passed through the finger gaps 12 → 23 → 34 → 23 → 12. Closed-loop RL policies that track an iCEM-searched\n"
         "reference round, in Isaac Lab / PhysX with randomised pen mass and friction.", fontsize=10.5, color=INK2, linespacing=1.5)


def hbar(ax, labels, values, title, unit, xmax, fmt="{:g}"):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, height=0.5, color=BLUE)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.02, yi, fmt.format(v) + unit, va="center", fontsize=11, color=INK)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, xmax * 1.22)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


hbar(fig.add_subplot(gs[0, 0]), ["v2", "v2 polished", "v3 robust"], [74.3, 83.9, 99.7],
     "Passes meeting the full definition", " %", 100)
hbar(fig.add_subplot(gs[0, 1]), ["v2", "v3 robust"], [5.9, 4.2], "Time per round", " s", 6.5)
tile = fig.add_subplot(gs[0, 2])
tile.axis("off")
tile.set_title("Dropped pens in the long runs", loc="left", fontsize=12, fontweight="bold", pad=10)
for yy, name, big, small in ((0.78, "v2", "0 in 1,600 rounds", "32 environments × 300 s"),
                             (0.26, "v3 robust", "2 in 4,452 rounds", "64 environments × 300 s")):
    tile.text(0.0, yy, name, fontsize=11, color=INK2, transform=tile.transAxes, va="center")
    tile.text(0.30, yy + 0.06, big, fontsize=16, fontweight="bold", color=INK, transform=tile.transAxes, va="center")
    tile.text(0.30, yy - 0.12, small, fontsize=9.5, color=INK2, transform=tile.transAxes, va="center")

ax = fig.add_subplot(gs[1, :])
pens = ["radius 3.5 mm\n(thinner)", "radius 5.5 mm\n(thicker)", "length 180 mm\n(longer)", "mass 20 g\n(2× heavier)", "mass 40 g\n(4× heavier)"]
zero = [0, 0, 0, 50, 0]
tuned = [96.9, 96.9, 100, 100, 100]
w = 0.36
x = range(len(pens))
b1 = ax.bar([i - w / 2 - 0.01 for i in x], zero, w, color=BLUE, label="v3 robust policy used as is")
b2 = ax.bar([i + w / 2 + 0.01 for i in x], tuned, w, color=ORANGE, label="after 15 min of fine-tuning on that pen")
for i, (a, b) in enumerate(zip(zero, tuned)):
    ax.text(i - w / 2 - 0.01, a + 2, f"{a:g} %", ha="center", fontsize=10.5, color=INK)
    ax.text(i + w / 2 + 0.01, b + 2, f"{b:g} %", ha="center", fontsize=10.5, color=INK)
ax.set_xticks(list(x), pens)
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("environments without a drop (%)")
ax.set_title("Other pens (reference pen: 140 mm long, radius 4.5 mm, 10 g) — same reference motion", loc="left",
             fontsize=12, fontweight="bold", pad=34)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, ncol=2, fontsize=10.5)
fig.text(0.03, 0.025, "As is: 16 environments × 60 s. Fine-tuned: 32 environments × 120 s (27–28 rounds each). Lengths 120 and 160 mm and mass 5 g "
         "work as is (16/16, 16/16, 14/16). One policy per pen.", fontsize=9.5, color=INK2)
fig.savefig("/home/linyue/Desktop/517new/runs/showcase/fingerpass_results.png", facecolor=SURFACE)
