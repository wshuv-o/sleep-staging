import json, sys, numpy as np
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
R = "stroke_model"; A, B = R + "/ftf_test", R + "/ftrand_test"
pid = {s: i for i, g in enumerate(gf.GROUPS) for s in g}
oa, ob, K, PAT = [], [], [], []
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); PA = np.load(A + "/fold%d/test_probs.npz" % k); PB = np.load(B + "/fold%d/test_probs.npz" % k)
    for s in sp["te"]:
        y = np.load(R + "/cache_ftf/fold0/SN%d.npz" % s)["y"].astype(int)
        oa.append(PA["SN%d" % s].argmax(1) == y); ob.append(PB["SN%d" % s].argmax(1) == y); K.append(k); PAT.append(pid.get(s, 1000 + s))
PAT = np.array(PAT); UP = sorted(set(PAT)); idx = {p: np.where(PAT == p)[0] for p in UP}
rs = np.random.RandomState(0); BOOT = [np.concatenate([idx[UP[j]] for j in rs.choice(len(UP), len(UP))]) for _ in range(2000)]
pool = lambda ix, L: 100 * np.concatenate([L[i] for i in ix]).mean()
fa = np.array([100 * np.concatenate([oa[i] for i in range(99) if K[i] == k]).mean() for k in range(10)])
fb = np.array([100 * np.concatenate([ob[i] for i in range(99) if K[i] == k]).mean() for k in range(10)])
bd = [pool(b, oa) - pool(b, ob) for b in BOOT]
out = dict(label="TEST; final (ftf) minus no-pretraining (ftrand); pooled diff with patient bootstrap", fold_mean_a=fa.mean(), fold_mean_b=fb.mean(),
           fold_mean_diff=(fa - fb).mean(), folds_better=int((fa > fb).sum()), pooled_diff=pool(range(99), oa) - pool(range(99), ob),
           pooled_diff_ci=list(np.percentile(bd, [2.5, 97.5])))
json.dump(out, open(R + "/own_results_final/no_pretraining_delta.json", "w"), indent=1, default=float); print(out)
