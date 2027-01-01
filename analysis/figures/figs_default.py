import json, sys, glob, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import ConfusionMatrixDisplay
sys.path.insert(0, "stroke_model"); import grouped_folds as gf

R = "stroke_model"; OUT = "analysis/figures/out/"
FE = "data/aligned/mm_features/SN%d.npz"
ST = ["W", "N1", "N2", "N3", "REM"]
def save(fig, name):
    fig.savefig(OUT + name + ".pdf"); fig.savefig(OUT + name + ".png", dpi=150); plt.close(fig)

pid = {s: i for i, g in enumerate(gf.GROUPS) for s in g}
D = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = np.load(R + "/ftf_test/fold%d/test_probs.npz" % k)
    for s in sp["te"]:
        y = np.load(R + "/cache_ftf/fold0/SN%d.npz" % s)["y"].astype(int)
        D.append(dict(k=k, s=s, y=y, p=P["SN%d" % s], h=P["SN%d" % s].argmax(1), pat=pid.get(s, 1000 + s)))
assert len(D) == 99
first = {}
for t in D: first[t["pat"]] = min(first.get(t["pat"], 10 ** 9), t["s"])
FIRST = np.array([t["s"] == first[t["pat"]] for t in D]); assert FIRST.sum() == 86
meta = {}
lev = np.array([0, 2, 3, 4, 1]); ylab = ["W", "REM", "N1", "N2", "N3"]


def params(h):
    sl = h > 0; d = {"TST": sl.sum() * .5, "SE": 100 * sl.mean()}
    for c, nm in ((3, "N3"), (4, "REM"), (1, "N1")): d[nm] = 100 * (h == c).sum() / max(sl.sum(), 1)
    on = np.where(sl)[0]; a, b = on[0], on[-1]
    d["SOL"] = a * .5; d["WASO"] = (h[a:b + 1] == 0).sum() * .5
    return d

E = [params(t["y"]) for t in D]; M = [params(t["h"]) for t in D]
panels = [("TST", "TST", "min"), ("SE", "SE", "%"), ("N3", "N3", "% TST"),
          ("REM", "REM", "% TST"), ("WASO", "WASO", "min"), ("SOL", "SOL", "min")]
plt.rcParams["font.size"] = 7
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2), layout="constrained")
meta["ba"] = {}
for a, (key, nm, u), L in zip(axs.flat, panels, "ABCDEF"):
    e = np.array([x[key] for x in E]); m = np.array([x[key] for x in M]); mu, d = (e + m) / 2, m - e
    bi, sd = d.mean(), d.std(ddof=1)
    a.scatter(mu, d, s=5)
    a.axhline(bi); a.axhline(bi - 1.96 * sd, linestyle="--"); a.axhline(bi + 1.96 * sd, linestyle="--")
    a.set_title(L, loc="left"); a.set_xlabel("Mean %s (%s)" % (nm, u)); a.set_ylabel("Model \u2212 expert (%s)" % u)
    meta["ba"][key] = dict(bias=float(bi), loa=[float(bi - 1.96 * sd), float(bi + 1.96 * sd)])
plt.rcParams["font.size"] = 10
save(fig, "fig_ba")
iw = int(np.argmin([m["TST"] - e["TST"] for e, m in zip(E, M)]))
meta["worst_tst"] = dict(recording=int(D[iw]["s"]), diff=float(M[iw]["TST"] - E[iw]["TST"]),
                         share_expert_sleep_as_wake=float(((D[iw]["y"] > 0) & (D[iw]["h"] == 0)).sum() / (D[iw]["y"] > 0).sum()),
                         acc=float(100 * (D[iw]["y"] == D[iw]["h"]).mean()))

yy = np.concatenate([t["y"] for t in D]); hh = np.concatenate([t["h"] for t in D])
sup = np.bincount(yy, minlength=5)
fig, ax = plt.subplots(figsize=(4.4, 3.8), layout="constrained")
ConfusionMatrixDisplay.from_predictions(yy, hh, normalize="true", display_labels=ST, values_format=".2f", ax=ax)
ax.set_yticks(range(5), ["%s\n(n=%s)" % (s, format(int(n), ",")) for s, n in zip(ST, sup)])
ax.set_xlabel("Model"); ax.set_ylabel("Expert")
save(fig, "fig_cm_ftf")
meta["cm"] = dict(epochs=int(len(yy)), support=sup.tolist())

e, se, fn, edge_n, edge_miss, n_rem, n_miss, pat = [], [], [], [], [], [], [], []
for i, t in enumerate(D):
    y, h = t["y"], t["h"]
    if (y == 4).sum() < 20: continue
    F = np.load(FE % t["s"])["Feeg"].astype(float); F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    e.append(F[y == 4, 185].mean() - F[y == 2, 185].mean()); se.append((h[y == 4] == 4).mean()); fn.append(FIRST[i]); pat.append(t["pat"])
    edge = np.zeros(len(y), bool); j0 = 0
    while j0 < len(y):
        if y[j0] == 4:
            j = j0
            while j + 1 < len(y) and y[j + 1] == 4: j += 1
            edge[j0:min(j0 + 2, j + 1)] = True; edge[max(j - 1, j0):j + 1] = True; j0 = j + 1
        else: j0 += 1
    r = y == 4; ms = r & (h != 4)
    edge_n.append((edge & r).sum()); edge_miss.append((edge & ms).sum()); n_rem.append(r.sum()); n_miss.append(ms.sum())
e, se, fn = map(np.array, (e, se, fn)); edge_n, edge_miss, n_rem, n_miss, pat = map(np.array, (edge_n, edge_miss, n_rem, n_miss, pat))
r_, p_ = spearmanr(e, se)
fig, ax = plt.subplots(figsize=(4.6, 4.4), layout="constrained")
ax.scatter(e[fn], se[fn], label="earliest recording of a patient (n=%d)" % fn.sum())
ax.scatter(e[~fn], se[~fn], marker="^", label="later recordings (n=%d)" % (~fn).sum())
ax.set_xlabel("REM\u2013N2 difference in standardized chin-EMG log-RMS\n(within-night SD)"); ax.set_ylabel("REM sensitivity")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22))
save(fig, "fig_rem")
up = sorted(set(pat)); rs2 = np.random.RandomState(0)
bb = [np.concatenate([np.where(pat == up[j])[0] for j in rs2.choice(len(up), len(up))]) for _ in range(2000)]
sh_rem = [edge_n[b].sum() / n_rem[b].sum() for b in bb]; sh_miss = [edge_miss[b].sum() / n_miss[b].sum() for b in bb]
er_edge = [edge_miss[b].sum() / edge_n[b].sum() for b in bb]; er_in = [(n_miss[b] - edge_miss[b]).sum() / (n_rem[b] - edge_n[b]).sum() for b in bb]
q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
meta["rem"] = dict(n=int(len(e)), n_first=int(fn.sum()), rho=float(r_), p=float(p_),
                   edge_share_of_rem=float(edge_n.sum() / n_rem.sum()), edge_share_of_rem_ci=q(sh_rem),
                   edge_share_of_missed=float(edge_miss.sum() / n_miss.sum()), edge_share_of_missed_ci=q(sh_miss),
                   error_edge=float(edge_miss.sum() / edge_n.sum()), error_edge_ci=q(er_edge),
                   error_interior=float((n_miss - edge_miss).sum() / (n_rem - edge_n).sum()), error_interior_ci=q(er_in), n_patients=len(up))

acc = np.array([100 * (t["h"] == t["y"]).mean() for t in D]); im = int(np.argsort(acc)[len(acc) // 2]); t = D[im]; S = t["s"]
L = 60
ons = [int(i) for i in np.where((t["y"][1:] == 4) & (t["y"][:-1] != 4))[0] + 1 if i - L // 2 >= 0 and i + L // 2 <= len(t["y"])]
wacc = [100 * (t["h"][i - L // 2:i + L // 2] == t["y"][i - L // 2:i + L // 2]).mean() for i in ons]
r0 = ons[int(np.argmin(np.abs(np.array(wacc) - acc[im])))]; I0 = r0 - L // 2
x = np.load(R + "/data_al/SN%d_x.npy" % S, mmap_mode="r")[I0:I0 + L].astype(np.float32)
chans = [("C4\u2013M1", 2), ("E2\u2013M2", 7), ("Chin EMG", 13), ("ECG", 12), ("Airflow", 10), ("Thorax", 8)]
fig, axs = plt.subplots(len(chans) + 2, 1, figsize=(7.2, 6.5), sharex=True, layout="constrained", height_ratios=[1] * len(chans) + [1.6, 1.6])
tm = np.arange(L * 3840) / 128 / 60
for a, (nm, c) in zip(axs, chans):
    a.plot(tm[::16], x[:, c].reshape(-1)[::16]); a.set_ylabel(nm + "\n(z)")
ep = np.arange(L + 1) / 2
pr = np.vstack([t["p"][I0:I0 + L], t["p"][I0 + L - 1:I0 + L]])
axs[-2].stackplot(ep, *pr.T, labels=ST, step="post"); axs[-2].set_ylabel("Stage\nprobability")
axs[-2].legend(loc="center left", bbox_to_anchor=(1, 0.5))
axs[-1].step(ep[:-1], lev[t["y"][I0:I0 + L]], where="post", label="Expert")
axs[-1].step(ep[:-1], lev[t["h"][I0:I0 + L]], where="post", label="Model")
axs[-1].set_yticks([0, 1, 2, 3, 4], ylab); axs[-1].invert_yaxis(); axs[-1].set_ylabel("Stage")
axs[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5)); axs[-1].set_xlabel("Time from start of excerpt (min); minor ticks mark 30-s epochs")
axs[-1].set_xticks(np.arange(0, 30.5, 0.5), minor=True)
save(fig, "fig_pipeline_ftf")
meta["pipeline"] = dict(recording=int(S), fold=int(t["k"]), night_acc=float(acc[im]), start_epoch=I0, first_rem_epoch=r0,
                        window_acc=float(100 * (t["h"][I0:I0 + L] == t["y"][I0:I0 + L]).mean()))

t = D[im]; tt = np.arange(len(t["y"])) / 120
fig, axs = plt.subplots(2, 1, figsize=(7.2, 2.3), sharex=True, layout="constrained")
for a, v, nm in ((axs[0], t["y"], "Expert"), (axs[1], t["h"], "Model")):
    a.step(tt, lev[v], where="post"); a.set_yticks([0, 1, 2, 3, 4], ylab); a.invert_yaxis(); a.set_ylabel(nm)
axs[1].set_xlabel("Time from first scored epoch (h)")
save(fig, "fig_median_night")

o = np.array(sorted(int(np.load(p)["offset"]) for p in glob.glob(R + "/data_al/SN*_meta.npz")))
fig, ax = plt.subplots(figsize=(4.6, 2.8), layout="constrained")
ax.bar(np.arange(len(o)), o); ax.axhline(-15, linestyle="--"); ax.axhline(15, linestyle="--")
ax.set_xlabel("Recording (sorted by signed offset)"); ax.set_ylabel("Scoring start \u2212 signal start (s)")
save(fig, "fig_offset_own")
meta["offsets"] = dict(n=len(o), median=float(np.median(o)), n_abs_ge15=int((np.abs(o) >= 15).sum()), n_over_60s=int((np.abs(o) > 60).sum()),
                       n_neg=int((o < 0).sum()), n_zero=int((o == 0).sum()), n_pos=int((o > 0).sum()))

v = {}
for l in open(R + "/grouped/lcurve_e1.log"):
    mm = re.match(r"n=(\d+) RESULT fold (\d+) val ([\d.]+)", l)
    if mm: v.setdefault(int(mm.group(1)), []).append(float(mm.group(3)))
ns = [20, 40, 60, 0]; xs = [20, 40, 60, 79]
mu = [np.mean(v[n]) for n in ns]; sem = [np.std(v[n], ddof=1) / np.sqrt(len(v[n])) for n in ns]
fig, ax = plt.subplots(figsize=(4.2, 3.0), layout="constrained")
ax.errorbar(xs, mu, sem, marker="o"); ax.set_xlabel("Stroke training recordings per fold"); ax.set_ylabel("Validation accuracy (%)")
save(fig, "fig_lcurve")
meta["lcurve"] = dict(zip(map(str, xs), map(float, mu))); meta["lcurve_nfolds"] = {str(n): len(v[n]) for n in ns}

nrem = np.array([(t["y"] == 4).sum() for t in D]); nn3 = np.array([(t["y"] == 3).sum() for t in D])
both_rem = np.array([((t["y"] == 4).any() and (t["h"] == 4).any()) for t in D])
fig, ax = plt.subplots(figsize=(6.4, 5.6), layout="constrained"); ax.axis("off")
bx = dict(boxstyle="square", fill=False)
for xx, yy_, s in [(0.33, 0.96, "iSLEEPS release: 100 PSG recordings"),
                   (0.33, 0.70, "99 recordings grouped into 86 patients\nby identical released subject descriptions\n(74 with one night, 11 with two, 1 with three)"),
                   (0.33, 0.47, "Ten patient-grouped folds\neach recording tested once\n92,560 scored epochs"),
                   (0.82, 0.85, "Excluded: 1 duplicate\n(SN28 identical to SN15\nin signals and scoring)"),
                   (0.33, 0.15, "Analysis sets (subsets of the 99 test recordings)\n"
                                "Epoch agreement, clinical measures: 99 (86 patients)\n"
                                "One recording per patient: 86\n"
                                "REM latency (REM in both hypnograms): %d\n"
                                "REM chin-EMG analysis (\u226520 expert REM epochs): %d\n"
                                "N2\u2013N3 analysis (\u226520 expert N3 epochs): %d"
                                % (both_rem.sum(), (nrem >= 20).sum(), (nn3 >= 20).sum()))]:
    ax.text(xx, yy_, s, ha="center", va="center", bbox=bx, transform=ax.transAxes)
ar = dict(arrowstyle="->")
for a0, a1 in [((0.33, 0.935), (0.33, 0.78)), ((0.33, 0.85), (0.65, 0.85)), ((0.33, 0.62), (0.33, 0.53)), ((0.33, 0.41), (0.33, 0.29))]:
    ax.annotate("", a1, a0, xycoords="axes fraction", arrowprops=ar)
plt.close(fig)
meta["flow"] = dict(rem20=int((nrem >= 20).sum()), n3_20=int((nn3 >= 20).sum()), rem_both=int(both_rem.sum()))

json.dump(meta, open(OUT + "src/figs_default_meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
