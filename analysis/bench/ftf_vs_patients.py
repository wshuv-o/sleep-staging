import json, sys, numpy as np
from scipy.stats import wilcoxon
R = "stroke_model"; D = sys.argv[1]; models = sys.argv[2:]
GROUPS = [[31,61],[15,28,38],[5,17],[29,46],[53,89],[4,26],[30,56],[92,93],[12,22],[2,57,59],[74,75],[49,50]]
pid = {s: min(g) for g in GROUPS for s in g}
for m in models:
    d = {}; fo, fb = [], []
    for k in range(10):
        sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); Q = np.load(R + "/ftf_test/fold%d/test_probs.npz" % k); Z = np.load(D + "/%s_fold%d.npz" % (m, k))
        A, B = [], []
        for s in sp["te"]:
            yo = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s))["y"].astype(int); ho = Q["SN%d" % s].argmax(1)
            yb = Z["Y%03d" % s].astype(int); hb = Z["SN%03d" % s].argmax(1); assert len(yo) == len(yb) and (yo != yb).mean() < 0.01
            d[s] = (100 * (ho == yo).mean(), 100 * (hb == yb).mean()); A.append(ho == yo); B.append(hb == yb)
        fo.append(100 * np.concatenate(A).mean()); fb.append(100 * np.concatenate(B).mean())
    diff = np.array([a - b for a, b in d.values()]); pp = {}
    for s, (a, b) in d.items(): pp.setdefault(pid.get(s, s), []).append(a - b)
    pdiff = np.array([np.mean(v) for v in pp.values()])
    rs = np.random.RandomState(0); boot = [np.mean(rs.choice(pdiff, len(pdiff))) for _ in range(5000)]
    print("%s: ours %.2f vs %.2f | diff %.2f (patient bootstrap CI %.2f to %.2f) | folds %d/10 | recordings %d/%d p=%.1e | patients %d/%d p=%.1e" % (
        m, np.mean(fo), np.mean(fb), np.mean(fo) - np.mean(fb), *np.percentile(boot, [2.5, 97.5]), sum(a > b for a, b in zip(fo, fb)),
        (diff > 0).sum(), len(diff), wilcoxon(diff).pvalue, (pdiff > 0).sum(), len(pdiff), wilcoxon(pdiff).pvalue))
