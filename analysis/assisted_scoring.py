import json, sys, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
R = "stroke_model"; PD = R + "/ftf_test"; OUT = sys.argv[1]
pid = {s: i for i, g in enumerate(gf.GROUPS) for s in g}
D = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = np.load(PD + "/fold%d/test_probs.npz" % k)
    for s in sp["te"]:
        y = np.load(R + "/cache_ftf/fold0/SN%d.npz" % s)["y"].astype(int); p = P["SN%d" % s]; assert len(p) == len(y)
        D.append(dict(k=k, s=s, y=y, p=p, h=p.argmax(1), pat=pid.get(s, 1000 + s)))
assert len(D) == 99
S = [t["s"] for t in D]; PAT = np.array([t["pat"] for t in D]); UP = sorted(set(PAT))
rs = np.random.RandomState(0); BOOTP = [rs.choice(len(UP), len(UP)) for _ in range(2000)]
idx_of = {p: np.where(PAT == p)[0] for p in UP}
BOOT = [np.concatenate([idx_of[UP[j]] for j in b]) for b in BOOTP]
J = {"label": "TEST folds (stored predictions, scored once); lambda chosen on VALIDATION; CIs resample patients",
     "n_neg_labels_test": int(sum((t["y"] < 0).sum() for t in D))}


def icc(a, b):
    X = np.c_[a, b]; n, kk = X.shape; m = X.mean(); msr = kk * ((X.mean(1) - m) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - m) ** 2).sum() / (kk - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + m) ** 2).sum(); mse = sse / ((n - 1) * (kk - 1))
    return (msr - mse) / (msr + (kk - 1) * mse + kk * (msc - mse) / n)


def params(h):
    sl = h > 0; d = {"TST (min)": sl.sum() * .5, "SE (%)": 100 * sl.mean()}
    for c, nm in ((3, "N3"), (4, "REM"), (2, "N2"), (1, "N1")): d[nm + " (%)"] = 100 * (h == c).sum() / max(sl.sum(), 1)
    on = np.where(sl)[0]
    if len(on):
        a, b = on[0], on[-1]
        d["SOL (min)"] = a * .5; d["WASO (min)"] = (h[a:b + 1] == 0).sum() * .5
        r = np.where(h[a:] == 4)[0]; d["REM latency (min)"] = r[0] * .5 if len(r) else np.nan
        seg = h[a:b + 1]; d["Stage shifts (/h)"] = (seg[1:] != seg[:-1]).sum() / max(sl.sum() * .5 / 60, 1e-9)
    else:
        d.update({"SOL (min)": np.nan, "WASO (min)": np.nan, "REM latency (min)": np.nan, "Stage shifts (/h)": np.nan})
    return d


def agree(E, M, keys):
    o = {}
    for key in keys:
        e = np.array([x[key] for x in E], float); p = np.array([x[key] for x in M], float); ok = ~np.isnan(e) & ~np.isnan(p); d = p - e
        bi = [icc(e[b[ok[b]]], p[b[ok[b]]]) for b in BOOT]; bb = [d[b[ok[b]]].mean() for b in BOOT]
        o[key] = dict(n=int(ok.sum()), bias=float(d[ok].mean()), bias_ci=[float(x) for x in np.percentile(bb, [2.5, 97.5])],
                      loa=[float(d[ok].mean() - 1.96 * d[ok].std(ddof=1)), float(d[ok].mean() + 1.96 * d[ok].std(ddof=1))],
                      loa_nonparam=[float(x) for x in np.percentile(d[ok], [2.5, 97.5])], median_diff=float(np.median(d[ok])),
                      icc=float(icc(e[ok], p[ok])), icc_ci=[float(x) for x in np.nanpercentile(bi, [2.5, 97.5])])
    return o


E = [params(t["y"]) for t in D]; M = [params(t["h"]) for t in D]
KEYS = list(E[0].keys())
J["model"] = agree(E, M, KEYS)

comp = {"pretrained:tinysleepnet14": "comparators/out/pretrained/tinysleepnet14_fold%d.npz",
        "retrained:resnetse14": "comparators/out/rand1/resnetse14_fold%d.npz",
        "pretrained:usleep": "comparators/out/pretrained/usleep_fold%d.npz"}
J["comparators"] = {}
for name, pat in comp.items():
    H = {}
    for k in range(10):
        z = np.load(pat % k)
        for n in [n for n in z.files if n.startswith("SN")]: H[int(n[2:])] = (z["Y" + n[2:]].astype(int), z[n].argmax(1))
    for t in D:
        yc, hc = H[t["s"]]; assert len(yc) == len(t["y"]) and (yc != t["y"]).mean() < 0.01, (name, t["s"])
    MC = [params(H[t["s"]][1]) for t in D]
    J["comparators"][name] = agree(E, MC, ["TST (min)", "SE (%)", "WASO (min)", "N3 (%)", "SOL (min)", "REM (%)"])

V = []
for k in range(10):
    vz = np.load(PD + "/fold%d/val_probs.npz" % k)
    for nm in vz.files:
        if nm.startswith("SN"): V.append(dict(k=k, y=vz["Y" + nm[2:]].astype(int), p=vz[nm]))


def fitb(Lg, y, lam):
    f = lambda b: (-(Lg + b)[np.arange(len(y)), y] + np.log(np.exp(Lg + b).sum(1))).mean() + lam * (b ** 2).sum()
    return minimize(f, np.zeros(5), method="L-BFGS-B").x


def pick(t, frac, mode, sd):
    n = len(t["y"]); m = max(1, int(round(frac * n)))
    if mode == "random": return np.random.RandomState(sd * 1000 + n).choice(n, m, replace=False)
    return np.argsort(t["p"].max(1), kind="stable")[:m]


def run(T, frac, mode, lam, seeds):
    R_ = {k: [] for k in range(10)}
    for sd in seeds:
        acc = {k: dict(y=[], h0=[], h1=[], w0=[], w1=[], yw=[]) for k in range(10)}
        for t in T:
            Lg = np.log(t["p"] + 1e-8); n = len(t["y"]); idx = pick(t, frac, mode, sd); rest = np.setdiff1d(np.arange(n), idx)
            b = fitb(Lg[idx], t["y"][idx], lam); h0 = Lg.argmax(1); h1 = (Lg + b).argmax(1)
            w0 = h0.copy(); w0[idx] = t["y"][idx]; w1 = h1.copy(); w1[idx] = t["y"][idx]
            a = acc[t["k"]]; a["y"].append(t["y"][rest]); a["h0"].append(h0[rest]); a["h1"].append(h1[rest]); a["yw"].append(t["y"]); a["w0"].append(w0); a["w1"].append(w1)
        for k in range(10):
            a = acc[k]
            if not a["y"]: continue
            y = np.concatenate(a["y"]); yw = np.concatenate(a["yw"])
            R_[k].append([100 * (np.concatenate(a["h0"]) == y).mean(), 100 * (np.concatenate(a["h1"]) == y).mean(),
                          100 * (np.concatenate(a["w0"]) == yw).mean(), 100 * (np.concatenate(a["w1"]) == yw).mean()])
    F = np.array([np.mean(R_[k], 0) for k in range(10) if R_[k]])
    return F


LG = (0.01, 0.03, 0.1, 0.3)
J["recal"] = {}
for mode, seeds in (("random", (0, 1, 2)), ("least_confident", (0,))):
    lam = min(LG, key=lambda l: -run(V, 0.05, mode, l, (0,))[:, 1].mean())
    lam2 = min(LG, key=lambda l: -run(V, 0.02, mode, l, (0,))[:, 1].mean())
    for lab, L in (("lam_rule", lam), ("lam_at2pct", lam2)):
        F = run(D, 0.02, mode, L, seeds); d = F[:, 3] - F[:, 2]
        J["recal"]["%s_%s" % (mode, lab)] = dict(lam=L, rest_without=float(F[:, 0].mean()), rest_recal=float(F[:, 1].mean()), rest_recal_sd=float(F[:, 1].std(ddof=1)),
                                                 night_inserted_only=float(F[:, 2].mean()), night_inserted_recal=float(F[:, 3].mean()), night_recal_sd=float(F[:, 3].std(ddof=1)),
                                                 fold_night_recal=[float(x) for x in F[:, 3]])
r = J["recal"]; a = np.array(r["least_confident_lam_rule"]["fold_night_recal"]); b = np.array(r["random_lam_rule"]["fold_night_recal"])
from scipy.stats import ttest_rel
J["recal"]["lc_minus_random_night"] = dict(diff=float((a - b).mean()), folds_better=int((a > b).sum()), p_paired_t=float(ttest_rel(a, b).pvalue))
json.dump(J, open(OUT, "w"), indent=1)
print("DONE")
