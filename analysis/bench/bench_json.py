import json, sys, numpy as np
def folds(d):
    if "per_fold" in d: return [(f["acc"], f["mf1"], f["kappa"]) for f in d["per_fold"]]
    if "per_seed" in d: return [(f["raw"]["acc"], f["raw"]["mf1"], f["raw"]["kappa"]) for v in d["per_seed"].values() for f in v]
    for k in ("folds", "raw_folds", "results"):
        if k in d: return d[k]
    return None
for p in sys.argv[1:]:
    d = json.load(open(p)); F = folds(d)
    if F and isinstance(F[0], (tuple, list)):
        a = np.array(F, float); print(p.split("/")[-1], "n=%d" % len(a), " ".join("%.3f±%.3f" % (a[:, i].mean(), a[:, i].std(ddof=1)) for i in range(3)))
    else: print(p.split("/")[-1], "keys", list(d)[:15])
