import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family": "Arial", "font.size": 6.8})
OUT = "analysis/figures/out/fig_flow"
W_IN, H_IN = 3.45, 3.45 * 112 / 100
fig = plt.figure(figsize=(W_IN, H_IN)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(9, 121); ax.set_aspect("equal"); ax.axis("off")
LW = 0.6


def box(xc, yc, w, h, txt):
    ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, lw=LW))
    ax.text(xc, yc, txt, ha="center", va="center", linespacing=1.3)
    return dict(l=xc - w / 2, r=xc + w / 2, t=yc + h / 2, b=yc - h / 2, x=xc, y=yc)


def arrow(p, q):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=LW, color="k", mutation_scale=6, shrinkA=0, shrinkB=0))


def seg(p, q): ax.plot([p[0], q[0]], [p[1], q[1]], lw=LW, color="k", solid_capstyle="butt")


XC, BW, BH = 33, 56, 12
XS, SW = 81.5, 33
ys = [112, 90, 68, 46]
A = box(XC, ys[0], BW, BH, "Recordings in the public iSLEEPS release\n(n = 100)")
B = box(XC, ys[1], BW, BH, "Recordings analyzed (n = 99)\nfrom 86 patients$^{a}$")
C = box(XC, ys[2], BW, BH, "Index test: automated staging,\npatient-grouped ten-fold cross-validation\n(n = 99)")
D = box(XC, ys[3], BW, BH, "Reference standard: expert scoring\n(n = 99; 92,560 scored epochs)")
for p, q in ((A, B), (B, C), (C, D)): arrow((p["x"], p["b"]), (q["x"], q["t"]))
ym1 = (A["b"] + B["t"]) / 2; ym2 = (C["b"] + D["t"]) / 2
S1 = box(XS, ym1, SW, 12, "Excluded (n = 1)\nduplicate of another\nrecording")
S2 = box(XS, ym2, SW, 12, "Unscored epochs\nnot analyzed\n(n = 1,791)")
arrow((XC, ym1), (S1["l"], ym1)); arrow((XC, ym2), (S2["l"], ym2))
yb, bw3, bh3 = 19, 32, 15
xs3 = [16.5, 50, 83.5]
ytop = yb + bh3 / 2; yd = (D["b"] + ytop) / 2
seg((XC, D["b"]), (XC, yd)); seg((xs3[0], yd), (xs3[2], yd))
labels = ["Epoch-level agreement\nand clinical sleep\nmeasures (n = 99)",
          "REM analyses$^{b}$\n(n = 92)",
          "N2\u2013N3 analysis$^{c}$\n(n = 84)"]
for x, t in zip(xs3, labels):
    arrow((x, yd), (x, ytop)); box(x, yb, bw3, bh3, t)
fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("flow ok")
