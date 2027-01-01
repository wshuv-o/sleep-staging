import glob, json, sys
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
HEAD, which = sys.argv[1], sys.argv[2]
assert which in ("val", "test")
A = []
for p in sorted(glob.glob(HEAD + "/fold*/%s_probs.npz" % which)):
    z = np.load(p)
    for k in z.files:
        if not k.startswith("SN"): continue
        s = int(k[2:]); y = z["Y%d" % s].astype(int); h = z[k].argmax(1); e = z["EMG%d" % s].astype(float)
        e = (e - e.mean()) / (e.std() + 1e-9); r, n2 = y == 4, y == 2
        if r.sum() < 20 or n2.sum() == 0: continue
        A.append(dict(s=s, rbd=s <= 22, sens=float((h[r] == 4).mean()), emg=float(e[r].mean() - e[n2].mean()), n_rem=int(r.sum())))
g = lambda key, m=None: np.array([a[key] for a in A if m is None or a["rbd"] == m])
out = dict(which=which, n=len(A), n_rbd=int(sum(a["rbd"] for a in A)), n_ctrl=int(sum(not a["rbd"] for a in A)))
if out["n_rbd"] and out["n_ctrl"]:
    out.update(sens_rbd=float(g("sens", True).mean()), sens_ctrl=float(g("sens", False).mean()),
               p_sens=float(mannwhitneyu(g("sens", True), g("sens", False)).pvalue),
               chin_rbd=float(g("emg", True).mean()), chin_ctrl=float(g("emg", False).mean()),
               p_chin=float(mannwhitneyu(g("emg", True), g("emg", False)).pvalue))
if len(A) > 3:
    r = spearmanr(g("emg"), g("sens")); out.update(rho=float(r[0]), p_rho=float(r[1]))
print(json.dumps(out, indent=1))
