import glob, os, re, sys, time

import warnings; warnings.simplefilter("ignore")
import numpy as np, torch, mne
mne.set_log_level("ERROR")
from prep_utils import zf
from features_v2 import extract_features_v2
from cardio import cardio_feats


def read_edf(path):
    with open(path, "rb") as f:
        head = f.read(256); n_rec = int(head[236:244]); dur = float(head[244:252]); ns = int(head[252:256])
        fld = lambda w: [f.read(w).decode("ascii", "ignore").strip() for _ in range(ns)]
        lab, trd, dim = fld(16), fld(80), fld(8)
        pmin, pmax, dmin, dmax = (np.array([float(x) for x in fld(8)]) for _ in range(4))
        fld(80); nsr = np.array([int(x) for x in fld(8)]); f.read(32 * ns)
        raw = np.fromfile(f, dtype="<i2")
    per = int(nsr.sum()); n_rec = min(n_rec, len(raw) // per); raw = raw[:n_rec * per].reshape(n_rec, per)
    sc = (pmax - pmin) / np.where(dmax - dmin == 0, 1, dmax - dmin); sig, off = [], 0
    for i in range(ns):
        sig.append(((raw[:, off:off + nsr[i]].astype(np.float64) - dmin[i]) * sc[i] + pmin[i]).ravel()); off += nsr[i]
    return lab, trd, dim, nsr / dur, sig


def nl(s): return re.sub(r"\s+", "", s.upper()).replace("A1", "M1").replace("A2", "M2")


def pick(lab, trd):
    L = [nl(x) for x in lab]; T = [t.upper() for t in trd]
    def find(labels=(), tr=()):
        for want in labels:
            for i, x in enumerate(L):
                if x == want: return i
        for want in tr:
            for i, t in enumerate(T):
                if t.startswith(want): return i
        return None
    return {"F4": find(("F4-M1",)), "F3": find(("F3-M2",)), "C4": find(("C4-M1",)), "C3": find(("C3-M2",)),
            "O2": find(("O2-M1",)), "O1": find(("O1-M2",)), "E1": find(("LOC-M2", "E1-M2")), "E2": find(("ROC-M1", "E2-M1", "E2-M2")),
            "Thor": find(("X8", "THOR", "THORAX"), ("EFFORT_",)), "Abd": find(("X7", "ABD", "ABDOMEN"), ("EFFORT2",)),
            "Flow": find(("X6", "FLOW"), ("FLOW",)), "Pres": None,
            "ECG": find(("X2", "ECG", "EKG"), ("EKG", "ECG")), "EMG": find(("X1", "CHIN", "EMG"), ("CHIN",)),
            "SpO2": find(("SAO2", "SPO2"), ("SAO2", "SPO2"))}


SLOTS = ["F4", "F3", "C4", "C3", "O2", "O1", "E1", "E2", "Thor", "Abd", "Flow", "Pres", "ECG", "EMG"]
BANDED = {"F4", "F3", "C4", "C3", "O2", "O1", "E1", "E2", "ECG", "EMG"}
UV = {"UV": 1.0, "MV": 1e3, "V": 1e6}


def res(x, fs, to):
    return mne.filter.resample(x, up=float(to), down=float(fs), npad="auto")


def labels(rec):
    base = rec[:-4]
    out = []
    for k in (1, 2):
        p = base + "_%d.txt" % k
        if not os.path.exists(p): out.append(None); continue
        v = [int(t) for t in open(p).read().split() if t.strip().lstrip("-").isdigit()]
        out.append(np.array([{0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}.get(t, -1) for t in v], np.int64))
    return out


def prepare(rec):
    lab, trd, dim, fs, sig = read_edf(rec)
    ix = pick(lab, trd); y1, y2 = labels(rec)
    nep = min(len(y1), int(len(sig[ix["C4"] if ix["C4"] is not None else 0]) / fs[ix["C4"] if ix["C4"] is not None else 0] // 30))
    y1 = y1[:nep]; y2 = y2[:nep] if y2 is not None and len(y2) >= nep else np.full(nep, -1)
    X = np.zeros((nep, 14, 3840), np.float32); pres = np.zeros(14, bool); cache = {}
    def band(name):
        if name in cache: return cache[name]
        i = ix[name]; x = sig[i] * UV.get(dim[i].upper(), 1.0); f = fs[i]
        if name in BANDED:
            x = mne.filter.filter_data(x, f, 0.3, None); x = mne.filter.filter_data(x, f, None, 35.0)
        cache[name] = (x, f); return cache[name]
    for c, name in enumerate(SLOTS):
        if ix.get(name) is None: continue
        x, f = band(name); v = res(x, f, 128)[: nep * 3840]
        if len(v) < nep * 3840 or v.std() == 0: continue
        X[:, c] = np.clip((v - v.mean()) / v.std(), -1000, 1000).reshape(nep, 3840); pres[c] = True
    eeg = np.zeros((nep, 7, 3000), np.float32)
    for j, name in enumerate(["C4", "C3", "O2", "O1", "E1", "E2", "EMG"]):
        if ix.get(name) is None: continue
        x, f = band(name); v = res(x, f, 100)[: nep * 3000]
        if len(v) == nep * 3000: eeg[:, j] = v.reshape(nep, 3000)
    card = np.zeros((nep, 7, 750), np.float32)
    for j, name in enumerate(["ECG", "Flow", "Thor", "Abd", None, "SpO2", None]):
        if name is None or ix.get(name) is None: continue
        x, f = band(name) if name in BANDED else (sig[ix[name]], fs[ix[name]])
        v = res(x, f, 25)[: nep * 750]
        if len(v) == nep * 750: card[:, j] = v.reshape(nep, 750)
    Fe, _ = extract_features_v2(eeg, fs=100)
    side = np.concatenate([zf(Fe), zf(cardio_feats(card))], 1).astype(np.float32)
    chans = ["%s=%s|%s|%s" % (k, lab[v], trd[v][:12], dim[v]) if v is not None else "%s=-" % k for k, v in ix.items()]
    return X, y1, y2, pres, side, chans


start, step, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
SG = int(os.environ["ISRUC_SG"])
os.makedirs(OUT, exist_ok=True)
recs = []
for p in sorted(glob.glob(os.environ.get("ISRUC_ROOT", "data/isruc") + "/**/ISURC_%d/**/*.rec" % SG, recursive=True)):
    parts = p.split("/ISURC_%d/" % SG)[1].split("/")
    subj = int(parts[0]); sess = int(os.path.basename(p)[:-4]) if SG == 2 else 1
    recs.append((subj * 10 + sess if SG == 2 else subj, subj, p))
recs.sort()
assert len(set(r[0] for r in recs)) == len(recs), "duplicate ids"
if start == 1: print(len(recs), "recordings in subgroup", SG, [r[0] for r in recs][:20], flush=True)
for k, subj, p in recs[start - 1::step]:
    name = "SN%03d" % k
    if os.path.exists("%s/%s_meta.npz" % (OUT, name)): continue
    try:
        X, y, y2, pres, side, chans = prepare(p)
        np.save("%s/%s_x.tmp.npy" % (OUT, name), X.astype(np.float16)); os.replace("%s/%s_x.tmp.npy" % (OUT, name), "%s/%s_x.npy" % (OUT, name))
        np.savez("%s/%s_meta.npz" % (OUT, name), y=y, present=pres, side=side, subj=subj, path=p)
        print(name, p, len(y), "epochs", flush=True)
    except Exception as ex:
        print(name, p, "FAILED", type(ex).__name__, ex, flush=True)
print("PREPDONE", start, flush=True)
