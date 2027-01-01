import json, os, sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score, cohen_kappa_score, roc_auc_score, average_precision_score, confusion_matrix, precision_recall_fscore_support
from scipy.stats import wilcoxon, mannwhitneyu, kruskal, spearmanr, ttest_rel, binomtest
from scipy.optimize import minimize

R = "stroke_model"; OUT = R + "/own_results_final"; FE = "data/aligned/mm_features/SN%d.npz"
MODELS = {"ftf": R + "/ftf_test"}
MODELS = {k: v for k, v in MODELS.items() if all(os.path.exists(v + "/fold%d/test_probs.npz" % f) for f in range(10))}
ST = ["W", "N1", "N2", "N3", "REM"]
J = {"label": "TEST, patient-grouped 10 folds (99 recordings, ~86 patients), single model, scored once", "models": list(MODELS)}
rs = np.random.RandomState(0); BOOT = [rs.randint(0, 99, 99) for _ in range(2000)]

D = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k))
    P = {m: np.load(MODELS[m] + "/fold%d/test_probs.npz" % k) for m in MODELS}
    for s in sp["te"]:
        c = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s)); z = np.load(FE % s)
        assert len(z["y"]) == len(c["y"]), s
        t = dict(k=k, s=s, y=c["y"].astype(int), resp=c["resp"], own=c["own"], Feeg=z["Feeg"].astype(float))
        for m in MODELS:
            t[m] = P[m]["SN%d" % s]; assert len(t[m]) == len(t["y"])
        t["own_ft"] = c["own"]
        D.append(t)
assert len(D) == 99
ALL = list(MODELS)
hyp = lambda t, m: t[m].argmax(1)
J["n_test_recordings"] = len(D); J["n_test_epochs"] = int(sum(len(t["y"]) for t in D))


def summary(m):
    fa, fk, ff = [], [], []
    for k in range(10):
        T = [t for t in D if t["k"] == k]; y = np.concatenate([t["y"] for t in T]); h = np.concatenate([hyp(t, m) for t in T])
        fa.append(100 * (y == h).mean()); fk.append(cohen_kappa_score(y, h)); ff.append(f1_score(y, h, average="macro"))
    y = np.concatenate([t["y"] for t in D]); h = np.concatenate([hyp(t, m) for t in D])
    p, r, f, _ = precision_recall_fscore_support(y, h, labels=range(5), zero_division=0)
    Y = [t["y"] for t in D]; H = [hyp(t, m) for t in D]; bs = {"acc": [], "kappa": [], "mf1": [], "P": [], "R": [], "F": []}
    for b in BOOT:
        yb = np.concatenate([Y[i] for i in b]); hb = np.concatenate([H[i] for i in b])
        bs["acc"].append(100 * (yb == hb).mean()); bs["kappa"].append(cohen_kappa_score(yb, hb)); bs["mf1"].append(f1_score(yb, hb, average="macro"))
        pb, rb, fb, _ = precision_recall_fscore_support(yb, hb, labels=range(5), zero_division=0); bs["P"].append(pb); bs["R"].append(rb); bs["F"].append(fb)
    ci = lambda v: [float(x) for x in np.percentile(np.array(v), [2.5, 97.5], axis=0).tolist()] if np.ndim(v[0]) == 0 else np.percentile(np.array(v), [2.5, 97.5], axis=0).T.tolist()
    cm = confusion_matrix(y, h, labels=range(5), normalize="true")
    return dict(fold_acc=[round(x, 2) for x in fa], acc_mean=float(np.mean(fa)), acc_sd=float(np.std(fa, ddof=1)),
                kappa_mean=float(np.mean(fk)), kappa_sd=float(np.std(fk, ddof=1)), mf1_mean=float(np.mean(ff)), mf1_sd=float(np.std(ff, ddof=1)),
                pooled_acc=float(100 * (y == h).mean()), pooled_acc_ci=ci(bs["acc"]), pooled_kappa=float(cohen_kappa_score(y, h)), pooled_kappa_ci=ci(bs["kappa"]),
                pooled_mf1=float(f.mean()), pooled_mf1_ci=ci(bs["mf1"]),
                per_stage={ST[i]: dict(sens=float(r[i]), ppv=float(p[i]), f1=float(f[i]), sens_ci=ci(bs["R"])[i], ppv_ci=ci(bs["P"])[i], f1_ci=ci(bs["F"])[i]) for i in range(5)},
                confusion_rownorm=np.round(cm, 4).tolist())


def summary_cached(m):
    f = OUT + "/cache_summary_%s.json" % m
    if not os.path.exists(f): json.dump(summary(m), open(f, "w"))
    return json.load(open(f))


J["summary"] = {m: summary_cached(m) for m in ALL}
pacc = {m: np.array([100 * (t["y"] == hyp(t, m)).mean() for t in D]) for m in ALL}
J["per_patient_acc_range"] = {m: [float(pacc[m].min()), float(pacc[m].max())] for m in ALL}


def paired(a, b):
    fa, fb = np.array(J["summary"][a]["fold_acc"]), np.array(J["summary"][b]["fold_acc"]); d = pacc[a] - pacc[b]
    Y = [t["y"] for t in D]; Ha = [hyp(t, a) for t in D]; Hb = [hyp(t, b) for t in D]
    bd = [100 * (np.concatenate([Ha[i] for i in bb]) == np.concatenate([Y[i] for i in bb])).mean() - 100 * (np.concatenate([Hb[i] for i in bb]) == np.concatenate([Y[i] for i in bb])).mean() for bb in BOOT]
    df = fa - fb
    return dict(fold_mean_diff=float(df.mean()), folds_better=int((df > 0).sum()), fold_ttest_p=float(ttest_rel(fa, fb).pvalue), fold_wilcoxon_p=float(wilcoxon(fa, fb).pvalue),
                fold_sign_p=float(binomtest(int((df > 0).sum()), int((df != 0).sum())).pvalue), fold_dz=float(df.mean() / df.std(ddof=1)),
                patients_better=int((d > 0).sum()), patients_worse=int((d < 0).sum()), patient_wilcoxon_p=float(wilcoxon(pacc[a], pacc[b]).pvalue),
                pooled_diff=float(np.mean(bd) * 0 + (J["summary"][a]["pooled_acc"] - J["summary"][b]["pooled_acc"])), pooled_diff_ci_patient_boot=[float(x) for x in np.percentile(bd, [2.5, 97.5])])


J["paired"] = {}
for a, b in (("ftf", "e1fin"), ("ftf", "e1finb"), ("ftf", "own_ft"), ("e1finb", "e1fin")):
    if a in pacc and b in pacc: J["paired"]["%s_vs_%s" % (a, b)] = paired(a, b)

cm = np.array(J["summary"]["ftf"]["confusion_rownorm"])
J["errors_ftf"] = {"N1_as_W": cm[1, 0], "N1_as_N2": cm[1, 2], "N2_as_N3": cm[2, 3], "N3_as_N2": cm[3, 2], "REM_as_N2": cm[4, 2], "REM_as_N1": cm[4, 1], "W_as_N1": cm[0, 1]}

X = pd.read_excel("data/Dataset/subject_description.xlsx"); X["s"] = np.arange(1, len(X) + 1)
_n = pd.to_numeric(X["Annonymized_Name"].astype(str).str.strip().str.extract(r"^SN(\d+)")[0], errors="coerce")
assert ((_n == X["s"]) | _n.isna()).all(); X = X.set_index("s"); LES = json.load(open(R + "/kgal/lesion.json"))
acc = {t["s"]: pacc["ftf"][i] for i, t in enumerate(D)}; S = list(acc)
a_ = np.array([acc[s] for s in S]); sex = np.array([X.loc[s, "sex"] for s in S]); age = pd.to_numeric(pd.Series([X.loc[s, "Age_1.2"] for s in S]), errors="coerce").values
ahi = pd.to_numeric(pd.Series([X.loc[s, "AHI_1_B"] for s in S]), errors="coerce").values
nih = np.array([LES[str(s)][1] if LES[str(s)][1] is not None else np.nan for s in S], float); side = np.array([str(LES[str(s)][0]) for s in S])
sg = {}
sg["sex"] = {"male(1)": float(a_[sex == 1].mean()), "female": float(a_[sex != 1].mean()), "n": [int((sex == 1).sum()), int((sex != 1).sum())], "p_mannwhitney": float(mannwhitneyu(a_[sex == 1], a_[sex != 1]).pvalue)}
ag = np.digitize(ahi, [5, 15, 30]); grp = [a_[(ag == g) & ~np.isnan(ahi)] for g in range(4)]
sg["AHI <5/5-15/15-30/>=30"] = {"means": [float(g.mean()) for g in grp], "n": [len(g) for g in grp], "p_kruskal": float(kruskal(*grp).pvalue)}
ng = [a_[nih == 0], a_[(nih >= 1) & (nih <= 4)], a_[nih >= 5]]
sg["NIHSS 0/1-4/>=5"] = {"means": [float(g.mean()) for g in ng], "n": [len(g) for g in ng], "p_kruskal": float(kruskal(*[g for g in ng if len(g)]).pvalue)}
lg = [a_[side == c] for c in ("R", "L", "B")]
sg["lesion side R/L/B"] = {"means": [float(g.mean()) for g in lg], "n": [len(g) for g in lg], "p_kruskal": float(kruskal(*lg).pvalue)}
ok = ~np.isnan(age); r_, p_ = spearmanr(age[ok], a_[ok]); sg["age"] = {"spearman_rho": float(r_), "p": float(p_), "n": int(ok.sum())}
J["subgroups_ftf"] = sg
J["note_subgroups"] = "per recording (99); multi-night patients counted per night, as in the earlier manuscript"


def icc(a, b):
    Xx = np.c_[a, b]; n, kk = Xx.shape; m = Xx.mean(); msr = kk * ((Xx.mean(1) - m) ** 2).sum() / (n - 1); msc = n * ((Xx.mean(0) - m) ** 2).sum() / (kk - 1)
    sse = ((Xx - Xx.mean(1, keepdims=True) - Xx.mean(0, keepdims=True) + m) ** 2).sum(); mse = sse / ((n - 1) * (kk - 1)); return (msr - mse) / (msr + (kk - 1) * mse + kk * (msc - mse) / n)


def params(h):
    sl = h > 0; d = {"TST (min)": sl.sum() * .5, "SE (%)": 100 * sl.mean()}
    for c, nm in ((3, "N3"), (4, "REM"), (2, "N2"), (1, "N1")): d[nm + " (%)"] = 100 * (h == c).sum() / max(sl.sum(), 1)
    return d


J["sleep_params_ftf"] = {}; BA = {}
E = [params(t["y"]) for t in D]; Pm = [params(hyp(t, "ftf")) for t in D]
for key in E[0]:
    e = np.array([x[key] for x in E]); p = np.array([x[key] for x in Pm]); d = p - e; bi = [icc(e[i], p[i]) for i in BOOT]
    J["sleep_params_ftf"][key] = dict(expert=float(e.mean()), model=float(p.mean()), bias=float(d.mean()), loa=[float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))],
                                      icc=float(icc(e, p)), icc_ci=[float(x) for x in np.percentile(bi, [2.5, 97.5])])
    BA[key] = (e, p)
if "e1fin" in MODELS:
    J["sleep_params_icc_e1fin"] = {key: float(icc(np.array([x[key] for x in E]), np.array([params(hyp(t, "e1fin"))[key] for t in D]))) for key in E[0]}

rows = []
for t in D:
    n2 = t["y"] == 2
    if n2.sum() < 20: continue
    rows.append((t["Feeg"][n2][:, 7:11].mean(), (hyp(t, "ftf")[n2] == 3).mean(), (hyp(t, "e1fin")[n2] == 3).mean() if "e1fin" in MODELS else np.nan))
rows = np.array(rows); r1 = spearmanr(rows[:, 0], rows[:, 1])
J["n2n3_vs_delta"] = dict(n_patients=len(rows), ftf_rho=float(r1[0]), ftf_p=float(r1[1]), ftf_patients_over_quarter=int((rows[:, 1] > .25).sum()),
                          ftf_pooled_N2_as_N3=float(cm[2, 3]))
if "e1fin" in MODELS:
    r2 = spearmanr(rows[:, 0], rows[:, 2]); J["n2n3_vs_delta"].update(e1fin_rho=float(r2[0]), e1fin_p=float(r2[1]), e1fin_patients_over_quarter=int((rows[:, 2] > .25).sum()))

A = []
for t in D:
    y = t["y"]
    if (y == 4).sum() < 20: continue
    F = t["Feeg"]; F = (F - F.mean(0)) / (F.std(0) + 1e-9); r, n2 = y == 4, y == 2; h = hyp(t, "ftf")
    edge = np.zeros(len(y), bool); i = 0
    while i < len(y):
        if y[i] == 4:
            j = i
            while j + 1 < len(y) and y[j + 1] == 4: j += 1
            edge[i:min(i + 2, j + 1)] = True; edge[max(j - 1, i):j + 1] = True; i = j + 1
        else: i += 1
    A.append(dict(s=t["s"], sens=float((h[r] == 4).mean()), emg=float(F[r, 185].mean() - F[n2, 185].mean()), remfrac=float(r.mean()),
                  age=float(X.loc[t["s"], "Age_1.2"]), n_rem=int(r.sum()), n_edge=int((edge & r).sum()), n_miss=int((r & (h != 4)).sum()), n_miss_edge=int((r & (h != 4) & edge).sum())))
g = lambda key: np.array([x[key] for x in A]); e = g("emg"); se = g("sens"); hi = e >= np.median(e)
rho = spearmanr(e, se)
from numpy.linalg import lstsq
rk = lambda v: pd.Series(v).rank().values; Z = np.c_[np.ones(len(A)), rk(g("age")), rk(g("remfrac"))]
res = lambda v: rk(v) - Z @ lstsq(Z, rk(v), rcond=None)[0]; pr = spearmanr(res(e), res(se))
np.savez(OUT + "/rem_atonia_points.npz", emg=e, sens=se, s=g("s"), age=g("age"), remfrac=g("remfrac"))
J["rem_atonia_ftf"] = dict(n_patients=len(A), patients_rem_emg_ge_n2=int((e >= 0).sum()), rho=float(rho[0]), p=float(rho[1]), partial_rho_age_remamount=float(pr[0]), partial_p=float(pr[1]),
                           sens_high_chin=float(se[hi].mean()), sens_low_chin=float(se[~hi].mean()), p_high_vs_low=float(mannwhitneyu(se[hi], se[~hi]).pvalue),
                           edge_share_of_rem=float(g("n_edge").sum() / g("n_rem").sum()), edge_share_of_missed_rem=float(g("n_miss_edge").sum() / max(g("n_miss").sum(), 1)))

V = []
for k in range(10):
    vz = np.load(R + "/ftf_test/fold%d/val_probs.npz" % k)
    for nm in vz.files:
        if nm.startswith("SN"): V.append(dict(k=k, y=vz["Y" + nm[2:]].astype(int), F=vz[nm]))


def fitb(Lg, y, lam):
    f = lambda b: (-(Lg + b)[np.arange(len(y)), y] + np.log(np.exp(Lg + b).sum(1))).mean() + lam * (b ** 2).sum()
    return minimize(f, np.zeros(5), method="L-BFGS-B").x


def calib(T, frac, lam, seeds=(0, 1, 2), key="F"):
    out = {k: [] for k in range(10)}
    for t in T:
        Lg = np.log(t[key] + 1e-8); n = len(t["y"]); m = max(1, int(round(frac * n)))
        for sd in seeds:
            idx = np.random.RandomState(sd * 1000 + n).choice(n, m, replace=False); rest = np.setdiff1d(np.arange(n), idx)
            b = fitb(Lg[idx], t["y"][idx], lam); out[t["k"]].append((t["y"][rest], (Lg[rest] + b).argmax(1), sd))
    return out


lam = min((0.01, 0.03, 0.1, 0.3), key=lambda l: -np.mean([np.mean([(a == b).mean() for a, b, _ in v]) for v in calib(V, 0.05, l, (0,)).values() if v]))
J["expert_assisted_ftf"] = {"lambda_chosen_on_validation": lam, "n_val_nights": len(V)}
y0 = np.concatenate([t["y"] for t in D]); h0 = np.concatenate([hyp(t, "ftf") for t in D]); f0 = f1_score(y0, h0, average=None)
J["expert_assisted_ftf"]["none"] = dict(acc_mean=J["summary"]["ftf"]["acc_mean"], acc_sd=J["summary"]["ftf"]["acc_sd"], mf1=float(f0.mean()), kappa=float(cohen_kappa_score(y0, h0)), n1_f1=float(f0[1]))
for frac in (0.02, 0.05, 0.10):
    o = calib([dict(t, F=t["ftf"]) for t in D], frac, lam); Fk = []; yy = []; hh = []
    for k in range(10):
        a2 = []
        for sd in (0, 1, 2):
            y = np.concatenate([x[0] for x in o[k] if x[2] == sd]); h = np.concatenate([x[1] for x in o[k] if x[2] == sd]); a2.append(100 * (y == h).mean())
            if sd == 0: yy.append(y); hh.append(h)
        Fk.append(np.mean(a2))
    y = np.concatenate(yy); h = np.concatenate(hh); f = f1_score(y, h, average=None)
    J["expert_assisted_ftf"]["%d%%" % round(100 * frac)] = dict(acc_mean=float(np.mean(Fk)), acc_sd=float(np.std(Fk, ddof=1)), mf1=float(f.mean()), kappa=float(cohen_kappa_score(y, h)), n1_f1=float(f[1]))

J["respiratory"] = json.load(open(OUT + "/resp.json")) if os.path.exists(OUT + "/resp.json") else "pending (resp.py)"
json.dump(J, open(OUT + "/numbers.json", "w"), indent=1)
np.savez(OUT + "/plotdata.npz", cm=cm, s=np.array([t["s"] for t in D]), acc=pacc["ftf"], **{"BA_" + k.split()[0]: np.array(v) for k, v in BA.items()})
print("NUMBERS DONE", {m: round(J["summary"][m]["acc_mean"], 2) for m in ALL})
