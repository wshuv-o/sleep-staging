import json, sys, numpy as np
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
R = "stroke_model"; pid = {s: i for i, g in enumerate(gf.GROUPS) for s in g}
M = {"final": ("ftf_test", "probs"), "frozen_head": ("e1finb_test", "probs"), "enc_pre": ("e1fin_test", "probs"), "noprt": ("ftrand_test", "probs")}
D = []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = {m: np.load(R + "/%s/fold%d/test_probs.npz" % (v[0], k)) for m, v in M.items()}
    for s in sp["te"]:
        c = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s)); y = c["y"].astype(int)
        t = dict(k=k, s=s, y=y, pat=pid.get(s, 1000 + s), enc_ft=c["own"].argmax(1))
        for m in M: t[m] = P[m]["SN%d" % s].argmax(1); assert len(t[m]) == len(y)
        D.append(t)
PAT = np.array([t["pat"] for t in D]); UP = sorted(set(PAT)); rs = np.random.RandomState(0)
idx = {p: np.where(PAT == p)[0] for p in UP}; BOOT = [np.concatenate([idx[UP[j]] for j in rs.choice(len(UP), len(UP))]) for _ in range(2000)]
C = {m: np.array([(t[m] == t["y"]).sum() for t in D]) for m in list(M) + ["enc_ft"]}; N = np.array([len(t["y"]) for t in D])
def fold(m): return [100 * C[m][[i for i, t in enumerate(D) if t["k"] == k]].sum() / N[[i for i, t in enumerate(D) if t["k"] == k]].sum() for k in range(10)]
out = {m: dict(fold_mean=float(np.mean(fold(m))), fold_sd=float(np.std(fold(m), ddof=1)), pooled=float(100 * C[m].sum() / N.sum())) for m in C}
for a, b in (("final", "frozen_head"), ("frozen_head", "enc_pre"), ("final", "enc_ft"), ("final", "noprt")):
    d = 100 * C[a].sum() / N.sum() - 100 * C[b].sum() / N.sum(); bd = [100 * (C[a][x].sum() - C[b][x].sum()) / N[x].sum() for x in BOOT]
    fa, fb = np.array(fold(a)), np.array(fold(b)); pa = np.array([C[a][idx[p]].sum() / N[idx[p]].sum() for p in UP]); pb = np.array([C[b][idx[p]].sum() / N[idx[p]].sum() for p in UP])
    out[a + "_minus_" + b] = dict(pooled_diff=float(d), ci=[float(x) for x in np.percentile(bd, [2.5, 97.5])], folds_better=int((fa > fb).sum()), patients_better=int((pa > pb).sum()))
print(json.dumps(out, indent=1)); json.dump(out, open(R + "/own_results_final/ablation_ci.json", "w"), indent=1)
