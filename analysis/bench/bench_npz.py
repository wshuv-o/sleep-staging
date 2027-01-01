import glob, json, os, sys, numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from scipy.stats import wilcoxon
R = "stroke_model"; D = sys.argv[1]; out = {}
ours = {}
for k in range(10):
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); Q = np.load(R + "/ftf_test/fold%d/test_probs.npz" % k)
    for s in sp["te"]: ours[s] = (k, np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s))["y"].astype(int), Q["SN%d" % s].argmax(1))
models = sorted({os.path.basename(f).rsplit("_fold", 1)[0] for f in glob.glob(D + "/*_fold*.npz")})
for m in models:
    fs = [D + "/%s_fold%d.npz" % (m, k) for k in range(10)]
    if not all(os.path.exists(f) for f in fs): print(m, "incomplete"); continue
    fa, fk, ff, win, diffs, mism = [], [], [], 0, [], 0
    for k, f in enumerate(fs):
        z = np.load(f); ys, hs = [], []
        for n in [n for n in z.files if n.startswith("SN")]:
            s = int(n[2:]); y = z["Y" + n[2:]].astype(int); h = z[n].argmax(1); ys.append(y); hs.append(h)
            ko, yo, ho = ours[s]; assert ko == k, (m, s, k, ko)
            if len(yo) != len(y) or (yo != y).mean() > 0.01: mism += 1; continue
            a_b = (h == y).mean() * 100; a_o = (ho == yo).mean() * 100; diffs.append(a_o - a_b); win += a_o > a_b
        y = np.concatenate(ys); h = np.concatenate(hs)
        fa.append(accuracy_score(y, h)); fk.append(cohen_kappa_score(y, h)); ff.append(f1_score(y, h, average="macro"))
    sd = lambda v: float(np.std(v, ddof=1))
    out[m] = dict(acc=[float(np.mean(fa)), sd(fa)], mf1=[float(np.mean(ff)), sd(ff)], kappa=[float(np.mean(fk)), sd(fk)],
                  ours_better_recs=int(win), n_recs=len(diffs), label_mismatch_recs=mism, mean_rec_diff=float(np.mean(diffs)),
                  wilcoxon_p=float(wilcoxon(diffs).pvalue))
    print("%-20s acc %.3f±%.3f mF1 %.3f±%.3f k %.3f±%.3f | ours better %d/%d (mismatch %d) p=%.1e" % (m, *out[m]["acc"], *out[m]["mf1"], *out[m]["kappa"], win, len(diffs), mism, out[m]["wilcoxon_p"]))
json.dump(out, open(R + "/own_results_final/bench/" + os.path.basename(D.rstrip("/")) + ".json", "w"), indent=1)
