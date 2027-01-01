import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Arc, Circle

plt.rcParams.update({"font.family": "Arial", "font.size": 7.5})
C = dict(feat="#5a5a5a", conv="#2f6fd0", norm="#f2c200", attn="#e07b1a", fc="#151515",
         avg="#7a3fa6", apool="#c4161c", lstm="#4f9e45")
STAGE = ["#4a5bc4", "#c0504d", "#6aa84f", "#e3a33b", "#8e6bbf"]
W = 0.55
YC = 13.6
fig = plt.figure(figsize=(7.2, 3.05))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 76.9)
ax.set_ylim(-3.0, 27.4)
ax.axis("off")


def bar(x, color, h=7.0, y=YC, w=W):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=color, ec="none"))


def group(x, colors, h=7.0, y=YC):
    for i, c in enumerate(colors):
        bar(x + i * W, c, h, y)
    return x + (len(colors) - 1) * W


def arrow(x0, x1, y=YC):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, lw=1.1, color="k",
                                 shrinkA=0, shrinkB=0))


def box(x0, x1, title, y0=8.6, y1=19.4, stack=False):
    if stack:
        for d in (0.9, 0.45):
            ax.add_patch(FancyBboxPatch((x0 + d, y0 + d), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.6",
                                        fc="white", ec="0.55", lw=0.9))
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.6",
                                fc="white", ec="k", lw=1.3))
    ax.text((x0 + x1) / 2, y1 - 1.25, title, ha="center", va="center", fontsize=8, weight="bold")


def loop(x, y, n, r=1.6):
    ax.add_patch(Arc((x, y), 2 * r, 2 * r, theta1=-75, theta2=192, lw=1.3, color="k", zorder=4))
    a0, a1 = np.deg2rad(192), np.deg2rad(212)
    ax.annotate("", xy=(x + r * np.cos(a1), y + r * np.sin(a1)), xytext=(x + r * np.cos(a0), y + r * np.sin(a0)),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=4)
    ax.text(x, y + 0.05, n, ha="center", va="center", fontsize=8, weight="bold", zorder=5)


def label(x, text, ybar=YC - 3.5, ytxt=6.2):
    ax.plot([x, x], [ybar, ytxt + 0.6], color="k", lw=0.8)
    ax.text(x, ytxt, text, ha="center", va="top", fontsize=7, weight="bold", linespacing=1.0)


box(0.6, 11.0, "Tokenizer", stack=True)
bar(2.4, C["feat"]); label(2.4, "Input")
arrow(3.0, 4.4)
g = group(5.0, [C["conv"], C["norm"], C["norm"]])
arrow(g + 0.7, 8.0)
bar(8.6, C["feat"], h=4.6); label(8.6, "Output", ybar=YC - 2.3)
loop(10.0, 21.0, "6×")
ax.text(0.6, 4.5, "14 signals in 5-s segments;\none tokenizer per group: EEG/EOG (8),\nrespiratory (4), ECG, chin EMG", ha="left", va="top", fontsize=5.6,
        color="0.25", linespacing=1.0)
arrow(11.0, 12.1)
g = group(12.6, [C["avg"], C["fc"]], h=4.6)
arrow(g + 0.6, 14.5)
bar(15.05, C["apool"], h=4.6)
arrow(15.6, 16.6)

box(16.6, 28.4, "Transformer")
bar(18.3, C["feat"], h=4.6); label(18.3, "Input", ybar=YC - 2.3)
arrow(18.9, 20.0)
g = group(20.6, [C["attn"], C["norm"]], h=4.6)
arrow(g + 0.6, 22.6)
g = group(23.2, [C["fc"], C["fc"], C["norm"]], h=4.6)
arrow(g + 0.6, 26.6)
bar(27.0, C["feat"], h=4.6)
loop(27.6, 21.0, "6×")
label(27.0, "Output", ybar=YC - 2.3)
ax.text(22.5, 4.5, "applied to each signal group", ha="center", va="top", fontsize=5.6, color="0.25")

arrow(28.4, 29.8)
box(29.8, 42.4, "Staging head")
bar(31.4, C["feat"], h=4.6)
arrow(32.0, 33.0)
bar(33.6, C["apool"], h=4.6)
arrow(34.2, 35.0)
g = group(35.4, [C["attn"], C["norm"], C["fc"], C["fc"], C["norm"]], h=4.6)
arrow(g + 0.6, 39.0)
bar(39.55, C["lstm"], h=4.6)
arrow(40.1, 40.6)
bar(41.1, C["feat"], h=3.4); label(41.1, "5-s\nfeatures", ybar=YC - 1.7)

arrow(43.3, 44.2)
bar(44.8, C["avg"], h=3.4)
arrow(45.4, 46.4)

D0, D1 = 46.4, 76.4
box(D0, D1, "Sequence head")
YT, YB = 15.4, 11.2
bar(48.75, C["feat"], h=2.4, y=YT)
arrow(49.35, 50.9, YT)
bar(51.5, C["norm"], h=2.4, y=YT)
bar(47.9, C["feat"], h=2.4, y=YB); arrow(48.5, 49.3, YB)
g = group(49.9, [C["fc"], C["norm"], C["fc"], C["norm"]], h=2.4, y=YB)
xb = 53.2
ax.plot([52.1, xb, xb], [YT, YT, YB], color="k", lw=1.1)
ax.plot([g + 0.6, xb], [YB, YB], color="k", lw=1.1)
arrow(xb, 54.3)
bar(54.9, C["lstm"], h=5.6)
Y3 = [16.2, 13.2, 10.2]
xs = 55.7
ax.plot([55.2, xs], [YC, YC], color="k", lw=1.1); ax.plot([xs, xs], [Y3[0], Y3[1]], color="k", lw=1.1)
for y in Y3:
    arrow(xs, 57.0, y); bar(57.6, C["fc"], h=2.0, y=y)
xsum = 60.0
arrow(58.2, xsum - 0.7, Y3[0])
ax.add_patch(Circle((xsum, Y3[0]), 0.7, fc="white", ec="k", lw=1.1))
ax.text(xsum, Y3[0] - 0.05, "+", ha="center", va="center", fontsize=9)
arrow(xsum + 0.7, 61.8, Y3[0])
arrow(58.2, 61.8, Y3[1]); arrow(58.2, 61.8, Y3[2])
ysk = 0.9
ax.plot([44.8, 44.8], [YC - 1.7, ysk], color="k", lw=1.1)
ax.plot([44.8, xsum], [ysk, ysk], color="k", lw=1.1)
bar(52.4, C["fc"], h=1.5, y=ysk, w=W)
ax.add_patch(FancyArrowPatch((xsum, ysk), (xsum, Y3[0] - 0.7), arrowstyle="-|>", mutation_scale=7, lw=1.1,
                             color="k", shrinkA=0, shrinkB=0))
ax.text(52.4, ysk - 1.0, "Skip connection", ha="center", va="top", fontsize=7, weight="bold")
ax.text(52.4, ysk - 2.4, "through the encoder's own stage layer", ha="center", va="top", fontsize=6.5, color="0.25")
xo = 62.4
seq = [0, 1, 2, 2, 3, 3, 2, 4, 4, 2]
for i, s in enumerate(seq):
    ax.add_patch(Rectangle((xo + i * 0.36, Y3[0] - 1.0), 0.30, 2.0, fc=STAGE[s], ec="none"))
ch = [s != t for s, t in zip(seq, seq[1:] + [seq[-1]])]
for i, e in enumerate(ch):
    ax.add_patch(Rectangle((xo + i * 0.36, Y3[1] - 1.0), 0.30, 2.0, fc="k" if e else "0.8", ec="none"))
for i, e in enumerate([0, 0, 1, 0, 0, 0, 1, 0, 0, 0]):
    ax.add_patch(Rectangle((xo + i * 0.36, Y3[2] - 1.0), 0.30, 2.0, fc="k" if e else "0.8", ec="none"))
for y, t in zip(Y3, ["Sleep stage", "Stage change\n(training only)", "Respiratory-event\nonset (training only)"]):
    ax.text(xo + 3.75, y, t, ha="left", va="center", fontsize=6.6, weight="bold")
ax.plot([47.9, 47.9], [YB - 1.2, 6.8], color="k", lw=0.8)
ax.text(49.6, 6.2, "202 physiological\nmeasures", ha="center", va="top", fontsize=7, weight="bold", linespacing=1.0)
ax.text(D0 + 0.5, YT + 2.0, "30-s epoch", ha="left", va="bottom", fontsize=6.5, color="0.25")
ax.text(46.2, 4.3, "188 EEG/EOG/EMG + 14 cardio-\nrespiratory (incl. SpO$_2$, pulse),\nz-scored per night", ha="left", va="top", fontsize=5.6, color="0.25", linespacing=1.0)
ax.text(D1, 7.4, "scored in 60-epoch (30-min) windows\noverlapping by half", ha="right", va="top", fontsize=5.6, color="0.25", linespacing=1.0)

for x0, x1, t in [(0.6, 45.4, "Sleep encoder: pretrained from random initialization on 2,084 HSP and CinC 2018 nights,\nthen fine-tuned on iSLEEPS training patients"),
                  (46.4, 76.4, "Trained on iSLEEPS training patients")]:
    ax.plot([x0, x0, x1, x1], [22.9, 23.6, 23.6, 22.9], color="0.35", lw=0.9)
    ax.text((x0 + x1) / 2, 23.9, t, ha="center", va="bottom", fontsize=7.5, color="0.2")

items = [("conv", "1D convolution"), ("norm", "Normalization"), ("avg", "Average pool"), ("apool", "Attention pool"),
         ("attn", "Self-attention"), ("fc", "Fully connected"), ("lstm", "BiLSTM")]
xs0 = [4.0, 4.0, 14.5, 14.5, 25.0, 25.0, 35.5]
ys0 = [0.4, -1.3, 0.4, -1.3, 0.4, -1.3, 0.4]
for (k, t), x, y in zip(items, xs0, ys0):
    ax.add_patch(Rectangle((x, y - 0.65), 0.55, 1.3, fc=C[k], ec="none"))
    ax.text(x + 1.4, y, t, va="center", fontsize=7)
x, y = 35.5, -1.3
ax.plot([x - 0.2, x + 0.5, x + 0.5, x - 0.2], [y + 0.6, y + 0.6, y - 0.6, y - 0.6], color="k", lw=1.1)
ax.text(x + 1.4, y, "Concatenate", va="center", fontsize=7)

out = "analysis/figures/out/fig_arch_ftf"
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=300)
print("saved", out)
