import numpy as np

GROUPS = [[31, 61], [15, 28, 38], [5, 17], [29, 46], [53, 89], [4, 26], [30, 56], [92, 93], [12, 22],
          [2, 57, 59], [74, 75], [49, 50]]


def patients(subs):
    subs = sorted(int(s) for s in subs)
    seen, out = set(), []
    for g in GROUPS:
        g = [s for s in g if s in subs]
        if g:
            out.append(g); seen.update(g)
    out += [[s] for s in subs if s not in seen]
    return out


def split(subs, fold, k=10, seed=42):
    pats = patients(subs)
    r = np.random.RandomState(seed); order = list(range(len(pats))); r.shuffle(order)
    folds, size = [[] for _ in range(k)], [0] * k
    for i in order:
        j = int(np.argmin(size)); folds[j].append(i); size[j] += len(pats[i])
    test_p = folds[fold]
    rest = [i for j, f in enumerate(folds) if j != fold for i in f]
    r = np.random.RandomState(100 + fold); r.shuffle(rest)
    n_rest = sum(len(pats[i]) for i in rest)
    nv = max(10, n_rest // 9)
    va_p, n = [], 0
    for i in rest:
        if n >= nv:
            break
        va_p.append(i); n += len(pats[i])
    tr_p = [i for i in rest if i not in va_p]
    flat = lambda ps: sorted(s for i in ps for s in pats[i])
    return flat(va_p), flat(tr_p), flat(test_p)


if __name__ == "__main__":
    import sys
    subs = [s for s in range(1, 101) if s != 28]
    allt = []
    for f in range(10):
        va, tr, te = split(subs, f)
        P = lambda xs: {tuple(g) for g in patients(subs) for s in xs if s in g}
        assert not (P(va) & P(tr)) and not (P(va) & P(te)) and not (P(tr) & P(te)), f
        assert sorted(va + tr + te) == sorted(subs)
        allt += te
        print("fold %d train %d val %d test %d" % (f, len(tr), len(va), len(te)))
    assert sorted(allt) == sorted(subs); print("OK: patient-disjoint, every recording tested once")
