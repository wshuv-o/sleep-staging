import json, os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, linregress, wilcoxon
from scipy.optimize import minimize
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
PD, OUTF = sys.argv[1], sys.argv[2]
R = "stroke_model"; FE = "data/aligned/mm_features/SN%d.npz"
pid = {}
for i, g in enumerate(gf.GROUPS):
    for s in g: pid[s] = i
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
FIRST = np.array([min(idx_of[p], key=lambda i: S[i]) for p in UP])
J = {"probs_dir": PD, "n_recordings": 99, "n_patients": len(UP), "label": "TEST folds, single model per fold, scored once; CIs resample patients"}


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


E = [params(t["y"]) for t in D]; M = [params(t["h"]) for t in D]
J["sleep_measures"] = {}
for key in E[0]:
    e = np.array([x[key] for x in E], float); p = np.array([x[key] for x in M], float); ok = ~np.isnan(e) & ~np.isnan(p)
    d = p - e; okb = lambda b: b[ok[b]]
    bi = [icc(e[okb(b)], p[okb(b)]) for b in BOOT]; lr = linregress((e[ok] + p[ok]) / 2, d[ok])
    f = FIRST[ok[FIRST]]
    J["sleep_measures"][key] = dict(n=int(ok.sum()), expert_median=float(np.median(e[ok])), model_median=float(np.median(p[ok])), expert_mean=float(e[ok].mean()), model_mean=float(p[ok].mean()),
                                    bias=float(d[ok].mean()), loa=[float(d[ok].mean() - 1.96 * d[ok].std(ddof=1)), float(d[ok].mean() + 1.96 * d[ok].std(ddof=1))],
                                    icc=float(icc(e[ok], p[ok])), icc_ci=[float(x) for x in np.nanpercentile(bi, [2.5, 97.5])],
                                    prop_bias_slope=float(lr.slope), prop_bias_p=float(lr.pvalue),
                                    icc_one_per_patient=float(icc(e[f], p[f])), n_one_per_patient=int(len(f)))

A = []
for i, t in enumerate(D):
    y = t["y"]
    if (y == 4).sum() < 20: continue
    F = np.load(FE % t["s"])["Feeg"].astype(float); assert len(F) == len(y); F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    r, n2 = y == 4, y == 2; sl_e, sl_m = (y > 0).sum(), (t["h"] > 0).sum()
    A.append(dict(i=i, emg=F[r, 185].mean() - F[n2, 185].mean(), sens=(t["h"][r] == 4).mean(),
                  rem_bias=100 * (t["h"] == 4).sum() / max(sl_m, 1) - 100 * r.sum() / max(sl_e, 1)))
e = np.array([a["emg"] for a in A]); se = np.array([a["sens"] for a in A]); rb = np.array([a["rem_bias"] for a in A]); ii = np.array([a["i"] for a in A])
hi = e >= np.median(e); first = np.isin(ii, FIRST)
J["rem_atonia"] = dict(n=len(A), rho=float(spearmanr(e, se)[0]), p=float(spearmanr(e, se)[1]),
                       sens_high=float(se[hi].mean()), sens_low=float(se[~hi].mean()), p_median_split=float(mannwhitneyu(se[hi], se[~hi]).pvalue),
                       rem_bias_vs_chin_rho=float(spearmanr(e, rb)[0]), rem_bias_vs_chin_p=float(spearmanr(e, rb)[1]),
                       rem_bias_high=float(rb[hi].mean()), rem_bias_low=float(rb[~hi].mean()), rem_bias_p_median_split=float(mannwhitneyu(rb[hi], rb[~hi]).pvalue),
                       one_per_patient_n=int(first.sum()), one_per_patient_rho=float(spearmanr(e[first], se[first])[0]), one_per_patient_p=float(spearmanr(e[first], se[first])[1]),
                       n_sens_below_015=int((se < 0.15).sum()), n_sens_below_015_with_chin_below_n2=int(((se < 0.15) & (e < 0)).sum()))

CMP = {"YASA_skip": None}
dirs = {"rand1": ["atbilstm14", "chambon", "resnetse14", "seres14", "tinysleepnet14"], "rand2": ["sleeptransformer14", "usleep"], "rand3": ["deepsleepnet14"], "rand4": ["attnsleep14"]}
comp = {}
for d_, ms in dirs.items():
    for m in ms: comp["retrained:" + m] = "comparators/out/%s/%s_fold%%d.npz" % (d_, m)
for m in ["atbilstm14", "resnetse14", "tinysleepnet14", "usleep"]: comp["pretrained:" + m] = "comparators/out/pretrained/%s_fold%%d.npz" % m
ours_ok = [(t["h"] == t["y"]) for t in D]; ours_fold = np.array([100 * np.concatenate([ours_ok[i] for i in range(99) if D[i]["k"] == k]).mean() for k in range(10)])
J["paired"] = {}
for name, pat in comp.items():
    H = {}
    try:
        for k in range(10):
            z = np.load(pat % k)
            for n in [n for n in z.files if n.startswith("SN")]: H[int(n[2:])] = (z["Y" + n[2:]].astype(int), z[n].argmax(1))
    except FileNotFoundError:
        J["paired"][name] = "missing"; continue
    cok = []
    for t in D:
        yc, hc = H[t["s"]]; assert len(yc) == len(t["y"]) and (yc != t["y"]).mean() < 0.01, (name, t["s"]); cok.append(hc == t["y"])
    cf = np.array([100 * np.concatenate([cok[i] for i in range(99) if D[i]["k"] == k]).mean() for k in range(10)])
    pooled = lambda ix, L: 100 * np.concatenate([L[i] for i in ix]).mean()
    bd = [pooled(b, ours_ok) - pooled(b, cok) for b in BOOT]
    rec_d = np.array([100 * ours_ok[i].mean() - 100 * cok[i].mean() for i in range(99)])
    J["paired"][name] = dict(comp_fold_mean=float(cf.mean()), fold_mean_diff=float((ours_fold - cf).mean()), folds_better=int((ours_fold > cf).sum()),
                             pooled_diff=float(pooled(range(99), ours_ok) - pooled(range(99), cok)), pooled_diff_ci=[float(x) for x in np.percentile(bd, [2.5, 97.5])],
                             recordings_better=int((rec_d > 0).sum()), recording_wilcoxon_p=float(wilcoxon(rec_d).pvalue))

lam = json.load(open(R + "/own_results_final/numbers.json"))["expert_assisted_ftf"]["lambda_chosen_on_validation"] if os.path.exists(R + "/own_results_final/numbers.json") else 0.01


def fitb(Lg, y, lam):
    f = lambda b: (-(Lg + b)[np.arange(len(y)), y] + np.log(np.exp(Lg + b).sum(1))).mean() + lam * (b ** 2).sum()
    return minimize(f, np.zeros(5), method="L-BFGS-B").x


J["expert_assisted"] = {"lambda": lam}
for frac in (0.02, 0.05, 0.10):
    cal, base = {k: [] for k in range(10)}, {k: [] for k in range(10)}
    for sd in (0, 1, 2):
        yk = {k: [] for k in range(10)}; hc = {k: [] for k in range(10)}; hb = {k: [] for k in range(10)}
        for t in D:
            Lg = np.log(t["p"] + 1e-8); n = len(t["y"]); m = max(1, int(round(frac * n)))
            idx = np.random.RandomState(sd * 1000 + n).choice(n, m, replace=False); rest = np.setdiff1d(np.arange(n), idx)
            b = fitb(Lg[idx], t["y"][idx], lam); yk[t["k"]].append(t["y"][rest]); hc[t["k"]].append((Lg[rest] + b).argmax(1)); hb[t["k"]].append(Lg[rest].argmax(1))
        for k in range(10):
            y = np.concatenate(yk[k]); cal[k].append(100 * (np.concatenate(hc[k]) == y).mean()); base[k].append(100 * (np.concatenate(hb[k]) == y).mean())
    c = np.array([np.mean(cal[k]) for k in range(10)]); bb = np.array([np.mean(base[k]) for k in range(10)])
    J["expert_assisted"]["%d%%" % round(100 * frac)] = dict(recalibrated=float(c.mean()), recalibrated_sd=float(c.std(ddof=1)), same_epochs_without=float(bb.mean()), gain=float((c - bb).mean()))

X = pd.read_excel("data/Dataset/subject_description.xlsx"); X["s"] = np.arange(1, len(X) + 1); X = X.set_index("s")
age = pd.to_numeric(pd.Series([X.loc[S[i], "Age_1.2"] for i in FIRST]), errors="coerce").values; sex = np.array([X.loc[S[i], "sex"] for i in FIRST])
cnt = np.array([len(idx_of[p]) for p in UP])
J["cohort_per_patient"] = dict(n=len(UP), age_mean=float(np.nanmean(age)), age_sd=float(np.nanstd(age, ddof=1)), age_min=float(np.nanmin(age)), age_max=float(np.nanmax(age)),
                               male=int((sex == 1).sum()), male_pct=float(100 * (sex == 1).mean()), repeat_patients=int((cnt > 1).sum()), two_nights=int((cnt == 2).sum()), three_nights=int((cnt == 3).sum()))
racc = np.array([100 * ours_ok[i].mean() for i in range(99)]); rsex = np.array([X.loc[s, "sex"] for s in S]); rage = pd.to_numeric(pd.Series([X.loc[s, "Age_1.2"] for s in S]), errors="coerce").values
fd = [racc[b][rsex[b] != 1].mean() - racc[b][rsex[b] == 1].mean() for b in BOOT]
ok = ~np.isnan(rage); rr = [spearmanr(rage[b][ok[b]], racc[b][ok[b]])[0] for b in BOOT]
J["subgroups"] = dict(female_minus_male=float(racc[rsex != 1].mean() - racc[rsex == 1].mean()), female_minus_male_ci=[float(x) for x in np.percentile(fd, [2.5, 97.5])],
                      female=float(racc[rsex != 1].mean()), male=float(racc[rsex == 1].mean()), p_sex=float(mannwhitneyu(racc[rsex != 1], racc[rsex == 1]).pvalue),
                      age_rho=float(spearmanr(rage[ok], racc[ok])[0]), age_rho_ci=[float(x) for x in np.percentile(rr, [2.5, 97.5])], age_p=float(spearmanr(rage[ok], racc[ok])[1]))
json.dump(J, open(OUTF, "w"), indent=1, default=float)
print("REVIEW DONE", OUTF)
