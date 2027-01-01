import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
R = "stroke_model"; FE = "data/aligned/mm_features/SN%d.npz"
X = pd.read_excel("data/Dataset/subject_description.xlsx"); age_of = dict(zip(range(1, len(X) + 1), X["Age_1.2"]))
rk = lambda v: pd.Series(v).rank().values
def partial(a, b, z):
    Z = np.c_[np.ones(len(a)), rk(z)]; r = lambda v: rk(v) - Z @ np.linalg.lstsq(Z, rk(v), rcond=None)[0]
    q = spearmanr(r(a), r(b)); return dict(partial_rho_age=float(q[0]), partial_p=float(q[1]))
def sp(a, b):
    q = spearmanr(a, b); return dict(rho=float(q[0]), p=float(q[1]), n=int(len(a)))
N3, N2 = [], []
for k in range(10):
    sp_ = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = np.load(R + "/ftf_test/fold%d/test_probs.npz" % k)
    for s in sp_["te"]:
        y = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s))["y"]; h = P["SN%d" % s].argmax(1); F = np.load(FE % s)["Feeg"].astype(float)
        if (y == 3).sum() >= 20: m = y == 3; N3.append((s, (h[m] == 2).mean(), F[m][:, 7:11].mean(), F[m, 164].mean(), age_of[s], int(m.sum())))
        if (y == 2).sum() >= 20: m = y == 2; N2.append((s, (h[m] == 3).mean(), F[m][:, 7:11].mean(), F[m, 164].mean(), age_of[s]))
A = np.array(N3, float); B = np.array(N2, float); out = {"label": "TEST, patient-grouped 10 folds, final model (ftf), per recording"}
out["N3_as_N2"] = {"n_recordings_ge20_N3": len(A), "median_prop": float(np.median(A[:, 1])), "pooled_note": "pooled N3->N2 in numbers.json errors_ftf",
    "vs_N3_rel_delta": {**sp(A[:, 2], A[:, 1]), **partial(A[:, 2], A[:, 1], A[:, 4])},
    "vs_N3_sw_p2p_C4": {**sp(A[:, 3], A[:, 1]), **partial(A[:, 3], A[:, 1], A[:, 4])},
    "vs_age": sp(A[:, 4], A[:, 1]), "age_vs_N3_rel_delta": sp(A[:, 4], A[:, 2]), "age_vs_N3_sw_p2p": sp(A[:, 4], A[:, 3])}
out["N2_as_N3"] = {"n_recordings_ge20_N2": len(B), "vs_N2_rel_delta": {**sp(B[:, 2], B[:, 1]), **partial(B[:, 2], B[:, 1], B[:, 4])},
    "vs_N2_sw_p2p_C4": {**sp(B[:, 3], B[:, 1]), **partial(B[:, 3], B[:, 1], B[:, 4])}, "vs_age": sp(B[:, 4], B[:, 1])}
json.dump(out, open(R + "/own_results_final/n3_boundary.json", "w"), indent=1); print(json.dumps(out, indent=1))
