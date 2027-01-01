import glob, json, os, sys
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score
name, which, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
assert which in ("val", "test")
files = {}
for d in dirs:
    for p in glob.glob(d + "/fold*/%s_probs.npz" % which):
        k = int(os.path.basename(os.path.dirname(p))[4:])
        assert k not in files, "fold %d found twice" % k
        files[k] = p
assert sorted(files) == list(range(10)), sorted(files)
fold_acc, Y, P, night, seen = [], [], [], {}, set()
for k in range(10):
    z = np.load(files[k]); c = n = 0
    for s in [x for x in z.files if x.startswith("SN")]:
        if which == "test": assert s not in seen, "night %s twice" % s
        seen.add(s)
        y = z["Y" + s[2:]].astype(int); p = z[s].argmax(1); m = y >= 0
        c += (p[m] == y[m]).sum(); n += m.sum(); Y.append(y[m]); P.append(p[m])
        night[s] = float((p[m] == y[m]).mean() * 100)
    fold_acc.append(100 * c / n)
Y, P = np.concatenate(Y), np.concatenate(P)
out = dict(cohort=name, split=which, folds=10, nights=len(night), epochs=int(len(Y)),
           acc_mean=float(np.mean(fold_acc)), acc_sd=float(np.std(fold_acc, ddof=1)), fold_acc=[round(a, 2) for a in fold_acc],
           pooled_acc=float((Y == P).mean() * 100), kappa=float(cohen_kappa_score(Y, P)), mf1=float(f1_score(Y, P, average="macro")),
           f1_WN1N2N3R=[round(float(x), 3) for x in f1_score(Y, P, average=None, labels=[0, 1, 2, 3, 4])],
           sens_WN1N2N3R=[round(float(x), 3) for x in recall_score(Y, P, average=None, labels=[0, 1, 2, 3, 4])],
           night_acc_mean=float(np.mean(list(night.values()))), night_acc_sd=float(np.std(list(night.values()), ddof=1)))
print(json.dumps(out, indent=1))
json.dump(dict(out, per_night=night), open(os.path.join(os.environ.get("EXT_OUT", "."), "score_%s_%s.json" % (name, which)), "w"), indent=1)
