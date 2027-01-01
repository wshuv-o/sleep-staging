import json, sys, numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, "stroke_model"); import grouped_folds as g
R = "stroke_model"; pid = {}
for i, grp in enumerate(g.GROUPS):
    for s in grp: pid[s] = "G%d" % i
def load(tag):
    out = {}
    for k in range(10):
        f = R + "/%s/fold%d/test_probs.npz" % (tag, k)
        try: P = np.load(f)
        except FileNotFoundError: continue
        sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k))
        for s in sp["te"]:
            y = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s))["y"].astype(int); out[s] = (y, P["SN%d" % s].argmax(1))
    return out
def bench(m, d):
    out = {}
    for k in range(10):
        z = np.load("%s/%s_fold%d.npz" % (d, m, k))
        for n in [n for n in z.files if n.startswith("SN")]: out[int(n[2:])] = (z["Y" + n[2:]].astype(int), z[n].argmax(1))
    return out
def per_patient(A):
    acc = {}
    for s, (y, h) in A.items():
        p = pid.get(s, "S%d" % s); c = acc.setdefault(p, [0, 0]); c[0] += (y == h).sum(); c[1] += len(y)
    return {p: 100 * a / n for p, (a, n) in acc.items()}
def cmp(name, A, B):
    a, b = per_patient(A), per_patient(B); ps = sorted(set(a) & set(b)); d = np.array([a[p] - b[p] for p in ps])
    print("%-32s patients %d  mean diff %+.2f  better %d/%d  Wilcoxon p=%.1e" % (name, len(ps), d.mean(), (d > 0).sum(), len(ps), wilcoxon(d).pvalue))
F = load("ftf_test")
cmp("final vs no pretraining", F, load("ftrand_test"))
cmp("final vs frozen (e1fin)", F, load("e1fin_test"))
cmp("final vs ResNet-SE-LSTM 14ch", F, bench("resnetse14", "comparators/out/rand1"))
cmp("final vs AT-BiLSTM 14ch", F, bench("atbilstm14", "comparators/out/rand1"))
