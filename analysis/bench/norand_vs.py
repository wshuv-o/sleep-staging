import json, sys, numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, "analysis/out")
R = "stroke_model"; D = sys.argv[1]; models = sys.argv[2:]
GROUPS = [[31,61],[15,28,38],[5,17],[29,46],[53,89],[4,26],[30,56],[92,93],[12,22],[2,57,59],[74,75],[49,50]]
pid = {s: min(g) for g in GROUPS for s in g}
for m in models:
    d, fo, fb = {}, [], []
    for k in range(10):
        try: P = np.load(R + "/ftrand_test/fold%d/test_probs.npz" % k)
        except FileNotFoundError: continue
        sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); Z = np.load(D + "/%s_fold%d.npz" % (m, k))
        yo_all, ho_all, yb_all, hb_all = [], [], [], []
        for s in sp["te"]:
            yo = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s))["y"].astype(int); ho = P["SN%d" % s].argmax(1)
            yb = Z["Y%03d" % s].astype(int); hb = Z["SN%03d" % s].argmax(1); assert len(yo) == len(yb) and (yo != yb).mean() < 0.01
            d[s] = (100 * (ho == yo).mean(), 100 * (hb == yb).mean())
            yo_all.append(yo); ho_all.append(ho); yb_all.append(yb); hb_all.append(hb)
        fo.append(100 * (np.concatenate(ho_all) == np.concatenate(yo_all)).mean()); fb.append(100 * (np.concatenate(hb_all) == np.concatenate(yb_all)).mean())
    diff = np.array([a - b for a, b in d.values()])
    pp = {}
    for s, (a, b) in d.items(): pp.setdefault(pid.get(s, s), []).append(a - b)
    pdiff = np.array([np.mean(v) for v in pp.values()])
    print("%s, %d folds: ours-no-pretraining %.2f vs %.2f (fold means) | folds better %d/%d | recordings %d/%d p=%.1e | patients %d/%d p=%.1e" % (
        m, len(fo), np.mean(fo), np.mean(fb), sum(a > b for a, b in zip(fo, fb)), len(fo), (diff > 0).sum(), len(diff), wilcoxon(diff).pvalue,
        (pdiff > 0).sum(), len(pdiff), wilcoxon(pdiff).pvalue))
