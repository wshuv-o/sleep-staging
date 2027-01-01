import json, sys, os, numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon, linregress, kruskal
from scipy.optimize import minimize
from numpy.linalg import lstsq
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
R = "stroke_model"; FE = "data/aligned/mm_features/SN%d.npz"; ROWS = "data/aligned/rows/SN%d.npy"
OUT = R + "/own_results_final/clinical_measures_b.json"
pid = {s: i for i, g in enumerate(gf.GROUPS) for s in g}
D = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = np.load(R + "/ftf_test/fold%d/test_probs.npz" % k)
    for s in sp["te"]:
        c = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s)); y = c["y"].astype(int); p = P["SN%d" % s]; assert len(p) == len(y)
        D.append(dict(k=k, s=s, y=y, p=p, h=p.argmax(1), own=c["own"].argmax(1), resp=np.asarray(c["resp"]).astype(float), pat=pid.get(s, 1000 + s),
                      F=np.load(FE % s)["Feeg"].astype(float), rows=np.load(ROWS % s)))
assert len(D) == 99 and all((t["y"] >= 0).all() for t in D)
PAT = np.array([t["pat"] for t in D]); UP = sorted(set(PAT)); assert len(UP) == 86
rs = np.random.RandomState(0); BP = [rs.choice(len(UP), len(UP)) for _ in range(2000)]
idx_of = {p: np.where(PAT == p)[0] for p in UP}; BOOT = [np.concatenate([idx_of[UP[j]] for j in b]) for b in BP]
first = {}
for i, t in enumerate(D): first[t["pat"]] = min(first.get(t["pat"], 10 ** 9), t["s"])
FIRST = np.array([t["s"] == first[t["pat"]] for t in D]); assert FIRST.sum() == 86
J = {"label": "TEST folds, final model, stored predictions; CIs: 2000 patient-cluster resamples (86 patients)"}
ci = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [2.5, 97.5], axis=0)]


def cmat(y, h): return np.bincount(5 * y + h, minlength=25).reshape(5, 5).astype(float)


def mets(C):
    n = C.sum(); po = np.trace(C) / n; pe = (C.sum(0) * C.sum(1)).sum() / n ** 2
    sens = np.diag(C) / np.maximum(C.sum(1), 1); ppv = np.diag(C) / np.maximum(C.sum(0), 1); f1 = 2 * sens * ppv / np.maximum(sens + ppv, 1e-12)
    return dict(acc=100 * po, kappa=(po - pe) / (1 - pe), mf1=f1.mean(), sens=sens, ppv=ppv, f1=f1)


CM = np.array([cmat(t["y"], t["h"]) for t in D])
def pooled(CMs, boot):
    m = mets(CMs.sum(0)); B = [mets(CMs[b].sum(0)) for b in boot]
    o = {k: float(m[k]) for k in ("acc", "kappa", "mf1")}; o.update({k + "_ci": ci([b[k] for b in B]) for k in ("acc", "kappa", "mf1")})
    st = ["W", "N1", "N2", "N3", "REM"]
    o["per_stage"] = {st[i]: {q: float(m[q][i]) for q in ("sens", "ppv", "f1")} | {q + "_ci": ci([b[q][i] for b in B]) for q in ("sens", "ppv", "f1")} for i in range(5)}
    o["support_expert_epochs"] = {st[i]: int(CMs.sum(0)[i].sum()) for i in range(5)}
    return o
J["pooled_all"] = pooled(CM, BOOT)
fi = np.where(FIRST)[0]; rs1 = np.random.RandomState(1); B1 = [fi[rs1.randint(0, 86, 86)] for _ in range(2000)]
J["pooled_first_night"] = pooled(CM, B1)
acc = np.array([100 * (t["y"] == t["h"]).mean() for t in D]); J["per_night_acc"] = dict(mean=float(acc.mean()), sd=float(acc.std(ddof=1)), min=float(acc.min()), max=float(acc.max()))

X = pd.read_excel("data/Dataset/subject_description.xlsx"); X["s"] = np.arange(1, len(X) + 1); X = X.set_index("s")
LES = json.load(open(R + "/kgal/lesion.json"))
S = np.array([t["s"] for t in D])
def onset_days(s):
    sid = "SN%d" % s; x = pd.read_excel("data/Dataset/%s.xlsx" % sid if os.path.exists("data/Dataset/%s.xlsx" % sid) else "data/zenodo/%s.xlsx" % sid, header=None, nrows=3)
    rec = pd.Timestamp(x.iloc[1, 1]).date(); ic = X.loc[s, "IctusB.2.a"]
    try: ic = None if pd.isna(ic) else pd.Timestamp(ic).date()
    except Exception: ic = None
    return (rec - ic).days if ic else np.nan
days = np.array([onset_days(s) for s in S], float); days[days < 0] = np.nan
def grp_ci(mask):
    v = []
    for b in BOOT:
        m = mask[b]; v.append(acc[b][m].mean() if m.any() else np.nan)
    return dict(n=int(mask.sum()), n_patients=int(len(set(PAT[mask]))), mean=float(acc[mask].mean()), ci=ci(v))
ahi = pd.to_numeric(pd.Series([X.loc[s, "AHI_1_B"] for s in S]), errors="coerce").values
nih = np.array([LES[str(s)][1] if LES[str(s)][1] is not None else np.nan for s in S], float); side = np.array([str(LES[str(s)][0]) for s in S])
sex = np.array([X.loc[s, "sex"] for s in S]); age = pd.to_numeric(pd.Series([X.loc[s, "Age_1.2"] for s in S]), errors="coerce").values
SG = {}
SG["AHI"] = {lab: grp_ci(m) for lab, m in (("<5", ahi < 5), ("5 to <15", (ahi >= 5) & (ahi < 15)), ("15 to <30", (ahi >= 15) & (ahi < 30)), (">=30", ahi >= 30))}
SG["NIHSS"] = {lab: grp_ci(m) for lab, m in (("0", nih == 0), ("1-4", (nih >= 1) & (nih <= 4)), (">=5", nih >= 5))}
SG["side"] = {lab: grp_ci(side == lab) for lab in ("R", "L", "B")}
SG["sex"] = {"male": grp_ci(sex == 1), "female": grp_ci(sex != 1)}
SG["sex"]["diff_female_minus_male_ci"] = ci([acc[b][sex[b] != 1].mean() - acc[b][sex[b] == 1].mean() for b in BOOT])
SG["days_since_onset"] = {lab: grp_ci(m) for lab, m in (("<=30", days <= 30), ("31-180", (days > 30) & (days <= 180)), (">180", days > 180))}
SG["days_since_onset"]["n_valid"] = int((~np.isnan(days)).sum()); SG["days_since_onset"]["kruskal_p"] = float(kruskal(acc[days <= 30], acc[(days > 30) & (days <= 180)], acc[days > 180]).pvalue)
ok = ~np.isnan(days); SG["days_since_onset"]["spearman"] = [float(x) for x in spearmanr(days[ok], acc[ok])]
ok = ~np.isnan(age); r = spearmanr(age[ok], acc[ok]); SG["age_rho"] = [float(r[0]), float(r[1])]; SG["age_rho_ci"] = ci([spearmanr(age[b], acc[b])[0] for b in BOOT])
J["subgroups"] = SG

tia = np.isin(S, [4, 26]); J["tia_recordings_in_test"] = S[tia].tolist()
keep = np.where(~tia)[0]; m = mets(CM[keep].sum(0)); J["excl_tia"] = dict(n=int(len(keep)), pooled_acc=float(m["acc"]), kappa=float(m["kappa"]), mf1=float(m["mf1"]))


def params(h, rows=None, skip_gaps=False):
    sl = h > 0; d = {"TST (min)": sl.sum() * .5, "SE (%)": 100 * sl.mean()}
    for c, nm in ((3, "N3"), (4, "REM"), (2, "N2"), (1, "N1")): d[nm + " (%)"] = 100 * (h == c).sum() / max(sl.sum(), 1)
    on = np.where(sl)[0]
    if len(on):
        a, b = on[0], on[-1]; d["SOL (min)"] = a * .5; d["WASO (min)"] = (h[a:b + 1] == 0).sum() * .5
        r = np.where(h[a:] == 4)[0]; d["REM latency (min)"] = r[0] * .5 if len(r) else np.nan
        seg = h[a:b + 1]; ch = seg[1:] != seg[:-1]
        if skip_gaps and rows is not None: ch = ch & (np.diff(rows[a:b + 1]) == 1)
        d["Stage shifts (/h)"] = ch.sum() / max(sl.sum() * .5 / 60, 1e-9)
    else: d.update({"SOL (min)": np.nan, "WASO (min)": np.nan, "REM latency (min)": np.nan, "Stage shifts (/h)": np.nan})
    return d


def icc(a, b):
    Xx = np.c_[a, b]; n, kk = Xx.shape; mm = Xx.mean(); msr = kk * ((Xx.mean(1) - mm) ** 2).sum() / (n - 1); msc = n * ((Xx.mean(0) - mm) ** 2).sum() / (kk - 1)
    sse = ((Xx - Xx.mean(1, keepdims=True) - Xx.mean(0, keepdims=True) + mm) ** 2).sum(); mse = sse / ((n - 1) * (kk - 1))
    return (msr - mse) / (msr + (kk - 1) * mse + kk * (msc - mse) / n)


def agree(E, M, sel=None, boot=BOOT):
    o = {}
    for key in E[0]:
        e = np.array([x[key] for x in E], float); p = np.array([x[key] for x in M], float); okk = ~np.isnan(e) & ~np.isnan(p)
        if sel is not None: okk &= sel
        d = p - e; lr = linregress((e[okk] + p[okk]) / 2, d[okk])
        o[key] = dict(n=int(okk.sum()), bias=float(d[okk].mean()), bias_ci=ci([d[b[okk[b]]].mean() for b in boot]),
                      loa=[float(d[okk].mean() - 1.96 * d[okk].std(ddof=1)), float(d[okk].mean() + 1.96 * d[okk].std(ddof=1))],
                      icc=float(icc(e[okk], p[okk])), icc_ci=ci([icc(e[b[okk[b]]], p[b[okk[b]]]) for b in boot]),
                      prop_slope=float(lr.slope), prop_slope_ci=[float(lr.slope - 1.96 * lr.stderr), float(lr.slope + 1.96 * lr.stderr)], prop_p=float(lr.pvalue),
                      expert_mean=float(e[okk].mean()), model_mean=float(p[okk].mean()), expert_median=float(np.median(e[okk])), model_median=float(np.median(p[okk])))
    return o
E = [params(t["y"]) for t in D]; M = [params(t["h"]) for t in D]
J["clinical"] = agree(E, M)
J["clinical_first_night"] = {k: dict(icc=v["icc"], bias=v["bias"], n=v["n"]) for k, v in agree(E, M, sel=FIRST, boot=B1).items()}
J["clinical_excl_tia"] = {k: dict(icc=v["icc"], bias=v["bias"], n=v["n"]) for k, v in agree(E, M, sel=~tia).items()}
Eg = [params(t["y"], t["rows"], True) for t in D]; Mg = [params(t["h"], t["rows"], True) for t in D]
J["stage_shifts_no_gap_crossing"] = {k: v for k, v in agree([{"x": e["Stage shifts (/h)"]} for e in Eg], [{"x": m_["Stage shifts (/h)"]} for m_ in Mg])["x"].items() if k in ("bias", "bias_ci", "icc", "icc_ci", "n")}
J["unscored"] = dict(internal_gaps_total=int(sum((np.diff(t["rows"]) > 1).sum() for t in D)), internal_unscored_epochs=int(sum((np.diff(t["rows"]) - 1).clip(0).sum() for t in D)),
                     recordings_with_gap=int(sum(((np.diff(t["rows"]) > 1).any()) for t in D)), leading_unscored=int(sum(int(t["rows"][0]) for t in D)))
J["no_rem"] = dict(expert_no_rem=int(sum(((t["y"] == 4).sum() == 0) for t in D)), model_no_rem=int(sum(((t["h"] == 4).sum() == 0) for t in D)),
                   nights_no_sleep_expert=int(sum(((t["y"] > 0).sum() == 0) for t in D)), nights_no_sleep_model=int(sum(((t["h"] > 0).sum() == 0) for t in D)))

def adj(y):
    a = np.zeros(len(y), bool); ch = np.where(y[1:] != y[:-1])[0]; a[ch] = True; a[ch + 1] = True; return a
TE = {}
for lab, st in (("all", None), ("W", 0), ("N1", 1), ("N2", 2), ("N3", 3), ("REM", 4)):
    er_a, er_s, na, ns = [], [], [], []
    for t in D:
        a = adj(t["y"]); sel = np.ones(len(t["y"]), bool) if st is None else t["y"] == st; e = t["y"] != t["h"]
        er_a.append(e[a & sel].sum()); na.append((a & sel).sum()); er_s.append(e[~a & sel].sum()); ns.append((~a & sel).sum())
    er_a, er_s, na, ns = map(np.array, (er_a, er_s, na, ns))
    TE[lab] = dict(adjacent_error=float(er_a.sum() / na.sum()), stable_error=float(er_s.sum() / ns.sum()), adjacent_share_of_epochs=float(na.sum() / (na.sum() + ns.sum())),
                   adjacent_share_of_errors=float(er_a.sum() / (er_a.sum() + er_s.sum())),
                   adjacent_error_ci=ci([er_a[b].sum() / na[b].sum() for b in BOOT]), stable_error_ci=ci([er_s[b].sum() / ns[b].sum() for b in BOOT]))
J["transition_errors"] = TE
w_adj = w_tot = 0; sol = []
for t in D:
    y, h = t["y"], t["h"]; on = np.where(y > 0)[0]
    if not len(on): continue
    a0, b0 = on[0], on[-1]; seg = slice(a0, b0 + 1); m_ = (y[seg] > 0) & (h[seg] == 0); w_tot += m_.sum(); w_adj += (m_ & adj(y)[seg]).sum()
    sol.append((y[a0], params(h)["SOL (min)"] - params(y)["SOL (min)"]))
sol = np.array(sol)
J["waso_sleep_scored_wake"] = dict(epochs=int(w_tot), share_adjacent_to_expert_transition=float(w_adj / w_tot))
J["sol_first_expert_sleep_stage"] = {"first_is_N1": int((sol[:, 0] == 1).sum()), "first_is_N2": int((sol[:, 0] == 2).sum()), "n": len(sol),
                                     "median_abs_err_if_N1": float(np.median(np.abs(sol[sol[:, 0] == 1, 1]))), "median_abs_err_if_not_N1": float(np.median(np.abs(sol[sol[:, 0] != 1, 1])))}
errW = np.array([m_["WASO (min)"] - e["WASO (min)"] for e, m_ in zip(E, M)]); n1w = np.array([((t["y"] == 1) & (t["h"] == 0)).sum() * .5 for t in D])
J["waso_error_vs_N1_as_W_min"] = [float(x) for x in spearmanr(n1w, errW)]

A = []
for i, t in enumerate(D):
    y = t["y"]
    if (y == 4).sum() < 20: continue
    Fz = (t["F"] - t["F"].mean(0)) / (t["F"].std(0) + 1e-9); r_, n2 = y == 4, y == 2
    rr = t["resp"] > 0; near = rr | np.r_[rr[1:], False] | np.r_[False, rr[:-1]]
    A.append(dict(i=i, s=t["s"], pat=t["pat"], first=FIRST[i], sens=float((t["h"][r_] == 4).mean()), emg=float(Fz[r_, 185].mean() - Fz[n2, 185].mean()),
                  emg_noresp=float(Fz[r_ & ~near, 185].mean() - Fz[n2 & ~near, 185].mean()) if (r_ & ~near).sum() >= 10 and (n2 & ~near).sum() >= 10 else np.nan,
                  remfrac=float(r_.mean()), age=float(X.loc[t["s"], "Age_1.2"]), ahi=float(pd.to_numeric(X.loc[t["s"], "AHI_1_B"], errors="coerce")),
                  rem_bias=float(100 * ((t["h"] == 4).sum() - r_.sum()) / max((t["y"] > 0).sum(), 1)), n_rem=int(r_.sum()), n_n2=int(n2.sum())))
g = lambda k, sel=None: np.array([a[k] for a in A if sel is None or sel(a)], float)
e, se = g("emg"), g("sens"); n = len(A)
pos = {a["i"]: j for j, a in enumerate(A)}; Apat = np.array([a["pat"] for a in A]); Aup = sorted(set(Apat)); aidx = {p: np.where(Apat == p)[0] for p in Aup}
rs2 = np.random.RandomState(2); AB = [np.concatenate([aidx[Aup[j]] for j in rs2.choice(len(Aup), len(Aup))]) for _ in range(2000)]
rk = lambda v: pd.Series(v).rank().values
def partial(x, yv, covs):
    Z = np.c_[np.ones(len(x))] if not covs else np.c_[np.ones(len(x)), np.column_stack([rk(c) for c in covs])]
    res = lambda v: rk(v) - Z @ lstsq(Z, rk(v), rcond=None)[0]; return spearmanr(res(x), res(yv))
RM = dict(n=n, n_patients=len(Aup), excluded_lt20_rem=99 - n, rho=float(spearmanr(e, se)[0]), p=float(spearmanr(e, se)[1]), rho_ci_cluster=ci([spearmanr(e[b], se[b])[0] for b in AB]))
fm = g("first").astype(bool); r1 = spearmanr(e[fm], se[fm]); RM["first_night"] = dict(n=int(fm.sum()), rho=float(r1[0]), p=float(r1[1]))
pr = partial(e, se, [g("age"), g("remfrac")]); RM["partial_age_rem"] = [float(pr[0]), float(pr[1])]
ah = g("ahi"); okA = ~np.isnan(ah); pr2 = partial(e[okA], se[okA], [g("age")[okA], g("remfrac")[okA], ah[okA]]); RM["partial_age_rem_ahi"] = dict(n=int(okA.sum()), rho=float(pr2[0]), p=float(pr2[1]))
RM["emg_vs_ahi"] = [float(x) for x in spearmanr(e[okA], ah[okA])]; RM["emg_vs_age"] = [float(x) for x in spearmanr(e, g("age"))]
en = g("emg_noresp"); okR = ~np.isnan(en); r3 = spearmanr(en[okR], se[okR]); RM["excl_resp_adjacent"] = dict(n=int(okR.sum()), rho=float(r3[0]), p=float(r3[1]))
hi = e >= np.median(e); RM["median_split"] = dict(mean_sens_high=float(se[hi].mean()), mean_sens_low=float(se[~hi].mean()), median_sens_high=float(np.median(se[hi])), median_sens_low=float(np.median(se[~hi])), p=float(mannwhitneyu(se[hi], se[~hi]).pvalue))
rb = g("rem_bias"); RM["rem_bias_rho"] = [float(x) for x in spearmanr(e, rb)]; RM["rem_bias_rho_ci"] = ci([spearmanr(e[b], rb[b])[0] for b in AB])
RM["rem_bias_median_split"] = dict(high=float(rb[hi].mean()), low=float(rb[~hi].mean()), p=float(mannwhitneyu(rb[hi], rb[~hi]).pvalue))
RM["n_emg_ge_0"] = int((e >= 0).sum()); low = se < .15; RM["very_low_sens"] = dict(n=int(low.sum()), emg_below_0=int((e[low] < 0).sum()), emg_values=[round(float(x), 2) for x in e[low]])
RM["emg_min_max"] = [float(e.min()), float(e.max())]; RM["n_rem_min"] = int(g("n_rem").min()); RM["n_n2_min"] = int(g("n_n2").min())
J["rem"] = RM

def fitb(Lg, y, lam):
    f = lambda b: (-(Lg + b)[np.arange(len(y)), y] + np.log(np.exp(Lg + b).sum(1))).mean() + lam * (b ** 2).sum()
    return minimize(f, np.zeros(5), method="L-BFGS-B").x
LAM = 0.01; CAL = {}
for frac in (0.02, 0.05, 0.10):
    d_night = np.zeros((99, 3)); CM0 = np.zeros((99, 3, 5, 5)); CM1 = np.zeros((99, 3, 5, 5)); worse = 0; absent = 0; mixed = []
    for i, t in enumerate(D):
        Lg = np.log(t["p"] + 1e-8); nn = len(t["y"]); mm = max(1, int(round(frac * nn)))
        for sd in range(3):
            idx = np.random.RandomState(sd * 1000 + nn).choice(nn, mm, replace=False); rest = np.setdiff1d(np.arange(nn), idx)
            absent += int(len(set(t["y"][idx])) < len(set(t["y"])))
            b = fitb(Lg[idx], t["y"][idx], LAM); h1 = (Lg + b).argmax(1)
            CM0[i, sd] = cmat(t["y"][rest], t["h"][rest]); CM1[i, sd] = cmat(t["y"][rest], h1[rest])
            d_night[i, sd] = 100 * ((h1[rest] == t["y"][rest]).mean() - (t["h"][rest] == t["y"][rest]).mean())
            if sd == 0 and frac == 0.02: w = h1.copy(); w[idx] = t["y"][idx]; mixed.append(params(w))
    c0 = CM0.sum(1); c1 = CM1.sum(1)
    m0, m1 = mets(c0.sum(0)), mets(c1.sum(0)); B = [mets(c1[b].sum(0))["acc"] - mets(c0[b].sum(0))["acc"] for b in BOOT]
    dn = d_night.mean(1)
    CAL["%d%%" % round(100 * frac)] = dict(labels_per_night_median=float(np.median([max(1, round(frac * len(t["y"]))) for t in D])), draws=3,
        acc_before=float(m0["acc"]), acc_after=float(m1["acc"]), diff=float(m1["acc"] - m0["acc"]), diff_ci=ci(B),
        nights_improved=int((dn > 0).sum()), nights_worse=int((dn < 0).sum()), night_diff_median=float(np.median(dn)), night_diff_iqr=[float(np.percentile(dn, 25)), float(np.percentile(dn, 75))],
        wilcoxon_patient_p=float(wilcoxon([dn[idx_of[p]].mean() for p in UP]).pvalue),
        f1_before=[float(x) for x in m0["f1"]], f1_after=[float(x) for x in m1["f1"]], kappa_before=float(m0["kappa"]), kappa_after=float(m1["kappa"]),
        mf1_before=float(m0["mf1"]), mf1_after=float(m1["mf1"]), draws_with_a_stage_absent_from_sample=absent)
    if frac == 0.02:
        CAL["2%"]["mixed_hypnogram_clinical"] = {k: dict(bias=v["bias"], icc=v["icc"], loa=v["loa"]) for k, v in agree(E, mixed).items() if k in ("TST (min)", "SE (%)", "WASO (min)", "SOL (min)", "N3 (%)", "REM (%)", "N1 (%)")}
J["calibration"] = CAL

off = {}
for s in range(1, 101):
    f = R + "/data_al/SN%d_meta.npz" % s
    if os.path.exists(f): off[s] = int(np.load(f)["offset"])
o = np.array(list(off.values())); J["offsets"] = dict(n=len(o), includes_SN28=28 in off, median=float(np.median(o)), n_neg=int((o < 0).sum()), n_pos=int((o > 0).sum()), n_zero=int((o == 0).sum()),
    n_abs_ge15=int((np.abs(o) >= 15).sum()), n_abs_gt60=int((np.abs(o) > 60).sum()), large=sorted([int(x) for x in o[np.abs(o) > 60]]), min=int(o.min()), max=int(o.max()))
o99 = np.array([v for s, v in off.items() if s != 28]); J["offsets_99"] = dict(n=len(o99), median=float(np.median(o99)), n_abs_ge15=int((np.abs(o99) >= 15).sum()), n_abs_gt60=int((np.abs(o99) > 60).sum()))
json.dump(J, open(OUT, "w"), indent=1, default=float); print("REV DONE")
