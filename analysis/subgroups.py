import json, sys, numpy as np, pandas as pd
from scipy.stats import kruskal, spearmanr, wilcoxon
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
PD, OUTF = sys.argv[1], sys.argv[2]
R = "stroke_model"
pid = {}
for i, g in enumerate(gf.GROUPS):
    for s in g: pid[s] = i
D = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = np.load(PD + "/fold%d/test_probs.npz" % k)
    for s in sp["te"]:
        y = np.load(R + "/cache_ftf/fold0/SN%d.npz" % s)["y"].astype(int); h = P["SN%d" % s].argmax(1)
        D.append(dict(k=k, s=s, y=y, h=h, pat=pid.get(s, 1000 + s)))
assert len(D) == 99
S = [t["s"] for t in D]; PAT = np.array([t["pat"] for t in D]); UP = sorted(set(PAT))
idx_of = {p: np.where(PAT == p)[0] for p in UP}
rs = np.random.RandomState(0); BOOT = [np.concatenate([idx_of[UP[j]] for j in rs.choice(len(UP), len(UP))]) for _ in range(2000)]
FIRST = np.array([min(idx_of[p], key=lambda i: S[i]) for p in UP])
ok = [t["h"] == t["y"] for t in D]; racc = np.array([100 * o.mean() for o in ok])
J = {"probs_dir": PD, "label": "TEST folds, per-recording accuracy; CIs resample patients (2000)"}

X = pd.read_excel("data/Dataset/subject_description.xlsx"); X["s"] = np.arange(1, len(X) + 1); X = X.set_index("s")
LES = json.load(open(R + "/kgal/lesion.json"))
ahi = pd.to_numeric(pd.Series([X.loc[s, "AHI_1_B"] for s in S]), errors="coerce").values
nih = pd.to_numeric(pd.Series([X.loc[s, "NIHSS_scale"] for s in S]), errors="coerce").values
side = np.array([str(LES[str(s)][0]) for s in S])
sex = np.array([X.loc[s, "sex"] for s in S]); age = pd.to_numeric(pd.Series([X.loc[s, "Age_1.2"] for s in S]), errors="coerce").values
J["nihss_lesion_json_nonmissing"] = int((~np.isnan(nih)).sum()); J["nihss_zero"] = int((nih == 0).sum())


def groups(masks, names):
    g = [racc[m] for m in masks]
    means = [float(x.mean()) for x in g]; lo, hi = int(np.argmin(means)), int(np.argmax(means))
    bd = []
    for b in BOOT:
        a, c = racc[b][masks[hi][b]], racc[b][masks[lo][b]]
        if len(a) and len(c): bd.append(a.mean() - c.mean())
    return dict(names=names, n=[int(m.sum()) for m in masks], means=means, p_kruskal=float(kruskal(*g).pvalue),
                largest_diff=float(means[hi] - means[lo]), largest_diff_groups=[names[hi], names[lo]], largest_diff_ci=[float(x) for x in np.percentile(bd, [2.5, 97.5])])


ag = np.digitize(ahi, [5, 15, 30]); okA = ~np.isnan(ahi)
J["AHI"] = groups([(ag == g) & okA for g in range(4)], ["<5", "5-15", "15-30", ">=30"])
J["NIHSS"] = groups([nih == 0, (nih >= 1) & (nih <= 4), nih >= 5], ["0", "1-4", ">=5"])
J["lesion_side"] = groups([side == c for c in ("R", "L", "B")], ["right", "left", "bilateral"])
J["sex"] = groups([sex != 1, sex == 1], ["female", "male"])
oka = ~np.isnan(age); rr = [spearmanr(age[b][oka[b]], racc[b][oka[b]])[0] for b in BOOT]
J["age"] = dict(rho=float(spearmanr(age[oka], racc[oka])[0]), p=float(spearmanr(age[oka], racc[oka])[1]), ci=[float(x) for x in np.percentile(rr, [2.5, 97.5])])

J["one_per_patient"] = dict(n=len(FIRST), pooled_acc=float(100 * np.concatenate([ok[i] for i in FIRST]).mean()), mean_rec_acc=float(racc[FIRST].mean()))
J["all_recordings"] = dict(pooled_acc=float(100 * np.concatenate(ok).mean()), mean_rec_acc=float(racc.mean()))

dirs = {"rand1": ["atbilstm14", "chambon", "resnetse14", "seres14", "tinysleepnet14"], "rand2": ["sleeptransformer14", "usleep"], "rand3": ["deepsleepnet14"], "rand4": ["attnsleep14"]}
comp = {"retrained:" + m: "comparators/out/%s/%s_fold%%d.npz" % (d_, m) for d_, ms in dirs.items() for m in ms}
comp.update({"pretrained:" + m: "comparators/out/pretrained/%s_fold%%d.npz" % m for m in ["atbilstm14", "resnetse14", "tinysleepnet14", "usleep"]})
J["patients_better"] = {}
for name, pat in comp.items():
    H = {}
    for k in range(10):
        z = np.load(pat % k)
        for n in [n for n in z.files if n.startswith("SN")]: H[int(n[2:])] = z[n].argmax(1)
    cok = [H[t["s"]] == t["y"] for t in D]
    dp = np.array([np.concatenate([ok[i] for i in idx_of[p]]).mean() - np.concatenate([cok[i] for i in idx_of[p]]).mean() for p in UP])
    J["patients_better"][name] = dict(better=int((dp > 0).sum()), patient_wilcoxon_p=float(wilcoxon(dp).pvalue))

nrem = np.array([(t["y"] == 4).sum() for t in D]); nn3 = np.array([(t["y"] == 3).sum() for t in D])
J["subsets"] = dict(rem_ge20=int((nrem >= 20).sum()), n3_ge20=int((nn3 >= 20).sum()), any_rem_expert=int((nrem > 0).sum()),
                    recordings_of_repeat_patients=int(sum(len(idx_of[p]) for p in UP if len(idx_of[p]) > 1)), n_epochs=int(sum(len(t["y"]) for t in D)))
fs = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k))
    fs.append({q: [len({pid.get(s, 1000 + s) for s in sp[q]}), len(sp[q])] for q in ("tr", "va", "te")})
J["fold_sizes"] = fs
json.dump(J, open(OUTF, "w"), indent=1)
print("REVIEW2 DONE")
