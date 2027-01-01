import json, sys, os, numpy as np, pandas as pd, openpyxl
from scipy.stats import spearmanr
from scipy.optimize import minimize
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
R = "stroke_model"; FE = "data/aligned/mm_features/SN%d.npz"; ROWS = "data/aligned/rows/SN%d.npy"
OUT = R + "/own_results_final/clinical_measures_c.json"
pid = {s: i for i, g in enumerate(gf.GROUPS) for s in g}
D = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = np.load(R + "/ftf_test/fold%d/test_probs.npz" % k)
    for s in sp["te"]:
        c = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s)); y = c["y"].astype(int); p = P["SN%d" % s]; assert len(p) == len(y)
        D.append(dict(k=k, s=s, y=y, p=p, h=p.argmax(1), resp=np.asarray(c["resp"]).astype(float), pat=pid.get(s, 1000 + s),
                      F=np.load(FE % s)["Feeg"].astype(float), rows=np.load(ROWS % s).astype(int)))
assert len(D) == 99
PAT = np.array([t["pat"] for t in D]); UP = sorted(set(PAT)); assert len(UP) == 86
rs = np.random.RandomState(0); BP = [rs.choice(len(UP), len(UP)) for _ in range(2000)]
idx_of = {p: np.where(PAT == p)[0] for p in UP}; BOOT = [np.concatenate([idx_of[UP[j]] for j in b]) for b in BP]
first = {}
for t in D: first[t["pat"]] = min(first.get(t["pat"], 10 ** 9), t["s"])
FIRST = np.array([t["s"] == first[t["pat"]] for t in D])
ci = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [2.5, 97.5], axis=0)]
J = {"label": "TEST folds, final model, stored predictions; CIs: 2000 patient-cluster resamples"}


def icc(a, b):
    X = np.c_[a, b]; n, kk = X.shape; m = X.mean(); msr = kk * ((X.mean(1) - m) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - m) ** 2).sum() / (kk - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + m) ** 2).sum(); mse = sse / ((n - 1) * (kk - 1))
    return (msr - mse) / (msr + (kk - 1) * mse + kk * (msc - mse) / n)


def agree1(e, p, sel=None):
    e = np.asarray(e, float); p = np.asarray(p, float); ok = ~np.isnan(e) & ~np.isnan(p)
    if sel is not None: ok &= sel
    d = p - e
    return dict(n=int(ok.sum()), bias=float(d[ok].mean()), bias_ci=ci([d[b[ok[b]]].mean() for b in BOOT]),
                loa=[float(d[ok].mean() - 1.96 * d[ok].std(ddof=1)), float(d[ok].mean() + 1.96 * d[ok].std(ddof=1))],
                icc=float(icc(e[ok], p[ok])), icc_ci=ci([icc(e[b[ok[b]]], p[b[ok[b]]]) for b in BOOT]))


def params(h):
    sl = h > 0; d = {"TST (min)": sl.sum() * .5, "SE (%)": 100 * sl.mean()}
    for c, nm in ((3, "N3"), (4, "REM"), (2, "N2"), (1, "N1")): d[nm + " (%)"] = 100 * (h == c).sum() / max(sl.sum(), 1)
    on = np.where(sl)[0]
    if len(on):
        a, b = on[0], on[-1]; d["SOL (min)"] = a * .5; d["WASO (min)"] = (h[a:b + 1] == 0).sum() * .5
        r = np.where(h[a:] == 4)[0]; d["REM latency (min)"] = r[0] * .5 if len(r) else np.nan
    else: d.update({"SOL (min)": np.nan, "WASO (min)": np.nan, "REM latency (min)": np.nan})
    return d


def elapsed(h, rows):
    sl = np.where(h > 0)[0]
    if not len(sl): return dict(sol=np.nan, reml=np.nan)
    a = sl[0]; r = np.where(h[a:] == 4)[0]
    return dict(sol=(rows[a] - rows[0]) * .5, reml=(rows[a + r[0]] - rows[a]) * .5 if len(r) else np.nan)


STG = {"Wake": 0, "N1": 1, "N2": 2, "N3": 3, "N4": 3, "REM": 4}
def light(s):
    f = "data/Dataset/SN%d.xlsx" % s
    if not os.path.exists(f): f = "data/zenodo/SN%d.xlsx" % s
    wb = openpyxl.load_workbook(f, read_only=True); ws = wb[[n for n in wb.sheetnames if n.strip().lower() == "light"][0]]
    rows = list(ws.iter_rows(values_only=True)); wb.close(); hdr = [i for i, r in enumerate(rows) if r and r[0] == "Time"][0]
    v = np.array([np.nan if r[1] is None or isinstance(r[1], str) else float(r[1]) for r in rows[hdr + 1:]])
    st = [r[2] if len(r) > 2 else None for r in rows[hdr + 1:]]
    return v, st


def lights_window(v, need=20):
    dark = v <= 1; lit = v >= 5
    run = np.array([dark[i:i + need].all() and i + need <= len(v) for i in range(len(v))])
    cand = np.where(run)[0]
    if not len(cand): return None, "no sustained dark period"
    off = int(cand[0])
    if not lit[:off].any(): return None, "dark from recording start (lights-off time unknown)"
    last = int(cand[-1] + need - 1)
    on = int(last + 1)
    return (off, on), "ok"


LW = {}; align_mismatch = []
for i, t in enumerate(D):
    v, st = light(t["s"]); rows = t["rows"]
    assert rows.max() < len(v), t["s"]
    ys = np.array([STG.get(str(st[r]).strip(), -9) if st[r] is not None else -9 for r in rows])
    align_mismatch.append(float((ys != t["y"]).mean()))
    LW[i] = (lights_window(v), rows[0], rows[-1], len(v))
J["light_alignment_check"] = dict(max_mismatch_light_sheet_stage_vs_labels=float(max(align_mismatch)), median=float(np.median(align_mismatch)))
reasons = {}
for i, (w, r0, r1, n) in LW.items(): reasons[w[1]] = reasons.get(w[1], 0) + 1
J["light_eligibility"] = reasons

TIB_E, TIB_M, REC_E, REC_M, offs_start, offs_end, elig = [], [], [], [], [], [], []
def tib_params(h, rows, off, on):
    m = (rows >= off) & (rows < on); hh = h[m]; rr = rows[m]; tib = (on - off) * .5
    sl = np.where(hh > 0)[0]
    if not len(sl): return dict(SOL=np.nan, TST=0.0, SE=0.0, WASO=np.nan)
    a, b = sl[0], sl[-1]
    return dict(SOL=(rr[a] - off) * .5, TST=(hh > 0).sum() * .5, SE=100 * (hh > 0).sum() * .5 / tib, WASO=(hh[a:b + 1] == 0).sum() * .5)
for i, t in enumerate(D):
    (w, why), r0, r1, n = LW[i]
    if w is None: elig.append(False); continue
    off, on = w; elig.append(True)
    offs_start.append((off - r0) * .5); offs_end.append((on - (r1 + 1)) * .5)
    TIB_E.append(tib_params(t["y"], t["rows"], off, on)); TIB_M.append(tib_params(t["h"], t["rows"], off, on))
elig = np.array(elig)
PE = [params(t["y"]) for t in D]; PM = [params(t["h"]) for t in D]
def fill(lst, key):
    out = np.full(99, np.nan); j = 0
    for i in range(99):
        if elig[i]: out[i] = lst[j][key]; j += 1
    return out
TL = {}
for key, rk in (("SOL", "SOL (min)"), ("TST", "TST (min)"), ("SE", "SE (%)"), ("WASO", "WASO (min)")):
    TL[key + "_lights"] = agree1(fill(TIB_E, key), fill(TIB_M, key), sel=elig)
    TL[key + "_recording_same_nights"] = agree1([x[rk] for x in PE], [x[rk] for x in PM], sel=elig)
TL["n_eligible"] = int(elig.sum()); TL["n_patients"] = int(len(set(PAT[elig])))
TL["lights_off_minus_scoring_start_min"] = dict(median=float(np.median(offs_start)), iqr=[float(x) for x in np.percentile(offs_start, [25, 75])],
                                                 within_5min=int((np.abs(offs_start) <= 5).sum()), after_gt30=int((np.array(offs_start) > 30).sum()), before_lt_minus30=int((np.array(offs_start) < -30).sum()))
TL["lights_on_minus_scoring_end_min"] = dict(median=float(np.median(offs_end)), iqr=[float(x) for x in np.percentile(offs_end, [25, 75])])
TL["expert_SOL_lights_median"] = float(np.nanmedian(fill(TIB_E, "SOL"))); TL["expert_SE_lights_median"] = float(np.nanmedian(fill(TIB_E, "SE")))
J["time_in_bed_light_sensor"] = TL

EE = [elapsed(t["y"], t["rows"]) for t in D]; EM = [elapsed(t["h"], t["rows"]) for t in D]
J["elapsed_time"] = dict(SOL=agree1([x["sol"] for x in EE], [x["sol"] for x in EM]), REM_latency=agree1([x["reml"] for x in EE], [x["reml"] for x in EM]),
                         SOL_compressed=agree1([x["SOL (min)"] for x in PE], [x["SOL (min)"] for x in PM]),
                         REM_latency_compressed=agree1([x["REM latency (min)"] for x in PE], [x["REM latency (min)"] for x in PM]),
                         nights_where_expert_SOL_differs=int(sum(abs(a["sol"] - b["SOL (min)"]) > 0 for a, b in zip(EE, PE))),
                         max_expert_SOL_difference_min=float(max(abs(a["sol"] - b["SOL (min)"]) for a, b in zip(EE, PE))),
                         scoring_duration_min=dict(scored_median=float(np.median([len(t["y"]) * .5 for t in D])), elapsed_median=float(np.median([(t["rows"][-1] - t["rows"][0] + 1) * .5 for t in D]))))

err = np.array([PM[i]["SOL (min)"] - PE[i]["SOL (min)"] for i in range(99)]); top = np.argsort(-np.abs(err))[:4]
BIG = []
for i in top:
    t = D[i]; y, h, rows = t["y"], t["h"], t["rows"]; a = np.where(y > 0)[0][0]; am = np.where(h > 0)[0][0]
    v, _ = light(t["s"]); pre = slice(0, a)
    BIG.append(dict(s=int(t["s"]), expert_sol=PE[i]["SOL (min)"], model_sol=PM[i]["SOL (min)"], elapsed_expert_sol=EE[i]["sol"],
                    gaps_before_expert_onset=int((np.diff(rows[:a + 1]) > 1).sum()) if a > 0 else 0,
                    model_stage_share_before_expert_onset={nm: float((h[pre] == c).mean()) for c, nm in enumerate(["W", "N1", "N2", "N3", "REM"])} if a > 0 else None,
                    lux_before_expert_onset_share_dark=float(np.nanmean(v[rows[pre]] <= 1)) if a > 0 else None,
                    light_window=LW[i][0][0], scoring_start_row=int(rows[0])))
J["largest_sol_errors"] = BIG

def adj(y, rows=None):
    a = np.zeros(len(y), bool); ch = y[1:] != y[:-1]
    if rows is not None: ch = ch & (np.diff(rows) == 1)
    w = np.where(ch)[0]; a[w] = True; a[w + 1] = True; return a
def gapnb(rows):
    g = np.diff(rows) > 1; m = np.zeros(len(rows), bool); w = np.where(g)[0]; m[w] = True; m[w + 1] = True; return m
TE = {}
for lab, gap_aware in (("compressed", False), ("gap_aware_excl_gap_neighbours", True)):
    ea, es, na, ns = [], [], [], []
    for t in D:
        a = adj(t["y"], t["rows"] if gap_aware else None); e = t["y"] != t["h"]; keep = ~gapnb(t["rows"]) if gap_aware else np.ones(len(e), bool)
        ea.append(e[a & keep].sum()); na.append((a & keep).sum()); es.append(e[~a & keep].sum()); ns.append((~a & keep).sum())
    ea, es, na, ns = map(np.array, (ea, es, na, ns))
    TE[lab] = dict(adjacent_error=float(ea.sum() / na.sum()), stable_error=float(es.sum() / ns.sum()),
                   adjacent_error_ci=ci([ea[b].sum() / na[b].sum() for b in BOOT]), stable_error_ci=ci([es[b].sum() / ns[b].sum() for b in BOOT]), n_epochs=int(na.sum() + ns.sum()))
J["transition_errors_gap_check"] = TE
def rem_edges(y, rows=None):
    edge = np.zeros(len(y), bool); brk = np.r_[True, (y[1:] != y[:-1]) | ((np.diff(rows) > 1) if rows is not None else False)]
    starts = np.where(brk)[0]; ends = np.r_[starts[1:] - 1, len(y) - 1]
    for s0, e0 in zip(starts, ends):
        if y[s0] == 4: edge[s0:min(s0 + 2, e0 + 1)] = True; edge[max(e0 - 1, s0):e0 + 1] = True
    return edge
RB = {}
for lab, ga in (("compressed", False), ("runs_split_at_gaps", True)):
    en, em, nr, nm = [], [], [], []
    for t in D:
        y, h = t["y"], t["h"]
        if (y == 4).sum() < 20: continue
        ed = rem_edges(y, t["rows"] if ga else None); r = y == 4; ms = r & (h != 4)
        en.append((ed & r).sum()); em.append((ed & ms).sum()); nr.append(r.sum()); nm.append(ms.sum())
    en, em, nr, nm = map(np.array, (en, em, nr, nm))
    RB[lab] = dict(edge_share_of_rem=float(en.sum() / nr.sum()), edge_share_of_missed=float(em.sum() / nm.sum()), error_edge=float(em.sum() / en.sum()),
                   error_interior=float((nm - em).sum() / (nr - en).sum()))
J["rem_boundary_gap_check"] = RB

A = []
for i, t in enumerate(D):
    y = t["y"]
    if (y == 4).sum() < 20: continue
    Fz = (t["F"] - t["F"].mean(0)) / (t["F"].std(0) + 1e-9); r_, n2 = y == 4, y == 2
    rr = t["resp"] > 0; near = rr | np.r_[rr[1:], False] | np.r_[False, rr[:-1]]
    ok = (r_ & ~near).sum() >= 10 and (n2 & ~near).sum() >= 10
    A.append(dict(i=i, s=t["s"], pat=t["pat"], first=bool(FIRST[i]), sens=float((t["h"][r_] == 4).mean()),
                  emg=float(Fz[r_, 185].mean() - Fz[n2, 185].mean()),
                  emg_noresp=float(Fz[r_ & ~near, 185].mean() - Fz[n2 & ~near, 185].mean()) if ok else np.nan,
                  rem_excluded_share=float((r_ & near).sum() / r_.sum())))
e = np.array([a["emg"] for a in A]); se = np.array([a["sens"] for a in A]); en = np.array([a["emg_noresp"] for a in A]); Ap = np.array([a["pat"] for a in A])
Aup = sorted(set(Ap)); aidx = {p: np.where(Ap == p)[0] for p in Aup}
rs2 = np.random.RandomState(2); AB = [np.concatenate([aidx[Aup[j]] for j in rs2.choice(len(Aup), len(Aup))]) for _ in range(2000)]
sub = ~np.isnan(en)
def rho_ci(x, yv, sel):
    vals = []
    for b in AB:
        bb = b[sel[b]]
        vals.append(spearmanr(x[bb], yv[bb])[0] if len(bb) > 5 else np.nan)
    return ci(vals)
RM = dict(n_all=len(A), n_patients_all=len(Aup), rho_all=float(spearmanr(e, se)[0]), rho_all_ci=rho_ci(e, se, np.ones(len(A), bool)),
          n_subset=int(sub.sum()), n_patients_subset=int(len(set(Ap[sub]))),
          rho_unfiltered_same_subset=float(spearmanr(e[sub], se[sub])[0]), p_unfiltered_same_subset=float(spearmanr(e[sub], se[sub])[1]),
          rho_unfiltered_same_subset_ci=rho_ci(e, se, sub),
          rho_filtered=float(spearmanr(en[sub], se[sub])[0]), p_filtered=float(spearmanr(en[sub], se[sub])[1]), rho_filtered_ci=rho_ci(en, se, sub),
          median_rem_share_excluded=float(np.median([a["rem_excluded_share"] for a in A if not np.isnan(a["emg_noresp"])])),
          n_excluded_from_subset=int((~sub).sum()))
RM["diff_filtered_minus_unfiltered_ci"] = ci([spearmanr(en[b[sub[b]]], se[b[sub[b]]])[0] - spearmanr(e[b[sub[b]]], se[b[sub[b]]])[0] for b in AB])
elig_first = {}
for j, a in enumerate(A):
    if a["pat"] not in elig_first or a["s"] < A[elig_first[a["pat"]]]["s"]: elig_first[a["pat"]] = j
ef = np.array(sorted(elig_first.values())); r1 = spearmanr(e[ef], se[ef])
firstflag = np.array([a["first"] for a in A])
RM["earliest_eligible"] = dict(n=int(len(ef)), rho=float(r1[0]), p=float(r1[1]),
                               n_earliest_overall_among_eligible=int(firstflag.sum()),
                               patients_whose_earliest_recording_is_ineligible=int(len(Aup) - len(set(Ap[firstflag]))),
                               rho_ci=ci([spearmanr(e[ef][b], se[ef][b])[0] for b in [np.random.RandomState(5 + q).randint(0, len(ef), len(ef)) for q in range(2000)]]))
J["rem"] = RM

def fitb(Lg, y, lam):
    f = lambda b: (-(Lg + b)[np.arange(len(y)), y] + np.log(np.exp(Lg + b).sum(1))).mean() + lam * (b ** 2).sum()
    return minimize(f, np.zeros(5), method="L-BFGS-B").x
KEYS = ["TST (min)", "SE (%)", "SOL (min)", "WASO (min)", "N1 (%)", "N3 (%)", "REM (%)"]
V = {c: np.zeros((99, 3, len(KEYS))) for c in ("i", "ii", "iii", "iv")}
for i, t in enumerate(D):
    Lg = np.log(t["p"] + 1e-8); nn = len(t["y"]); mm = max(1, int(round(0.02 * nn)))
    for sd in range(3):
        idx = np.random.RandomState(sd * 1000 + nn).choice(nn, mm, replace=False)
        b = fitb(Lg[idx], t["y"][idx], 0.01); h0 = t["h"]; h1 = (Lg + b).argmax(1)
        w0 = h0.copy(); w0[idx] = t["y"][idx]; w1 = h1.copy(); w1[idx] = t["y"][idx]
        for c, hh in (("i", h0), ("ii", w0), ("iii", h1), ("iv", w1)):
            pp = params(hh); V[c][i, sd] = [pp[k] for k in KEYS]
big2 = np.argsort(-np.array([PE[i]["SOL (min)"] for i in range(99)]))[:2]
no2 = np.ones(99, bool); no2[big2] = False
CAL = {"long_sol_nights": [int(D[i]["s"]) for i in big2], "expert_sol_of_those": [PE[i]["SOL (min)"] for i in big2]}
for c in V:
    M = V[c].mean(1)
    CAL[c] = {k: agree1([x[k] for x in PE], M[:, j]) for j, k in enumerate(KEYS)}
    CAL[c + "_without_2_long_sol"] = {k: {q: v for q, v in agree1([x[k] for x in PE], M[:, KEYS.index(k)], sel=no2).items() if q in ("icc", "bias", "loa", "n")} for k in ("SOL (min)", "WASO (min)")}
CAL["long_sol_nights_model_sol"] = {c: [float(V[c][i, :, 2].mean()) for i in big2] for c in V}
J["calibration_decomposition"] = CAL
json.dump(J, open(OUT, "w"), indent=1, default=float); print("FINAL DONE")
