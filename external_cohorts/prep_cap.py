import glob, os, re, subprocess, sys, time, warnings
import numpy as np, torch, mne
from prep_utils import zf
from features_v2 import extract_features_v2
from cardio import cardio_feats
warnings.simplefilter("ignore"); mne.set_log_level("ERROR")
dev = "cuda"; T0 = time.time()
ALIAS = [["F4-M1","F4-A1","F4A1"],["F3-M2","F3-A2","F3A2"],["C4-M1","C4-A1","C4A1"],["C3-M2","C3-A2","C3A2"],
         ["O2-M1","O2-A1","O2A1"],["O1-M2","O1-A2","O1A2"],["E1-M2","ROC-LOC","EOG-L","LOC-A2","EOG SX"],["E2-M1","E2-M2","EOG-R","ROC-A1","EOG DX"],
         ["THOR","TORACE"],["ABD","ADDOME"],["FLOW","FLUSSO"],["PRES"],["ECG","EKG"],["CHIN","EMG1-EMG2","EMG CHIN","EMG"]]
F7 = [2, 3, 4, 5, 6, 7, 13]
SM = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4}
SMC = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4, "S0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 3, "MT": -1}


def norm(n): return re.sub(r"^(EEG|EOG|EMG) ", "", n.upper()).replace(" ", "")


def prepare(edf, scf):
    raw = mne.io.read_raw_edf(edf, preload=False)
    names = raw.ch_names; nn = [norm(n) for n in names]; pick = []
    for alts in ALIAS:
        hit = None
        for a in alts:
            a2 = a.upper().replace(" ", "")
            for n, k in zip(names, nn):
                if k == a2 or (a2 == "CHIN" and "CHIN" in k) or (a2 in ("THOR", "ABD", "FLOW", "PRES") and k.startswith(a2)):
                    hit = n; break
            if hit: break
        pick.append(hit)
    rows = []; hdr = None
    for line in open(scf, errors="ignore"):
        p = line.rstrip("\n").split("\t")
        if hdr is None:
            if p and p[0].strip().lower().startswith("sleep stage"): hdr = [h.strip().lower() for h in p]
            continue
        if len(p) < len(hdr): continue
        d = dict(zip(hdr, [q.strip() for q in p])); ev = d.get("event", "")
        if not ev.startswith("SLEEP-"): continue
        tkey = [k for k in hdr if k.startswith("time")][0]
        hh, mm, ss = [int(float(v)) for v in re.split("[:.]", d[tkey])[:3]]
        rows.append((hh * 3600 + mm * 60 + ss, d["sleep stage"], int(float(d.get("duration[s]", 30)))))
    st = raw.info["meas_date"]; t0 = st.hour * 3600 + st.minute * 60 + st.second
    lab = {}
    for t, sname, dur in rows:
        off = (t - t0) % 86400
        for j in range(max(1, dur // 30)):
            lab[int(round(off / 30)) + j] = SMC.get(sname.upper(), -1)
    nep = int(raw.n_times / raw.info["sfreq"] // 30)
    y = np.full(nep, -1, np.int64)
    for k, v in lab.items():
        if 0 <= k < nep: y[k] = v
    raw = raw.pick([n for n in pick if n]).load_data()
    raw.filter(0.3, None); raw.filter(None, 35.0)
    r128 = raw.copy().resample(128, npad="auto")
    X = np.zeros((nep, 14, 3840), np.float32); pres = np.zeros(14, bool)
    for c, n in enumerate(pick):
        if not n: continue
        v = r128.get_data(picks=[n])[0][: nep * 3840]
        s = v.std()
        if s == 0: continue
        X[:, c] = np.clip((v - v.mean()) / s, -1000, 1000).reshape(nep, 3840); pres[c] = True
    del r128
    r100 = raw.copy().resample(100, npad="auto")
    eeg = np.zeros((nep, 7, 3000), np.float32)
    for j, c in enumerate(F7):
        if pick[c]:
            eeg[:, j] = (r100.get_data(picks=[pick[c]])[0][: nep * 3000] * 1e6).reshape(nep, 3000)
    del r100
    card = np.zeros((nep, 7, 750), np.float32)
    if pick[12]:
        r25 = raw.copy().pick([pick[12]]).resample(25, npad="auto")
        card[:, 0] = (r25.get_data()[0][: nep * 750] * 1e6).reshape(nep, 750)
    keep = np.where(y >= 0)[0]; a, b = keep.min(), keep.max() + 1
    X, y, eeg, card = X[a:b], y[a:b], eeg[a:b], card[a:b]
    Fe, _ = extract_features_v2(eeg, fs=100)
    side = np.concatenate([zf(Fe), zf(cardio_feats(card))], 1).astype(np.float32)
    return X, y, pres, side, [str(n) for n in pick]


import numpy as np
start, step, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
os.makedirs(OUT, exist_ok=True); dl = "/tmp/cdl%d" % start; os.makedirs(dl, exist_ok=True)
B = "https://physionet.org/files/capslpdb/1.0.0/"
recs = ["rbd%d" % i for i in range(1, 23)] + ["n%d" % i for i in range(1, 17)]
for j, r in enumerate(recs):
    if j % step != start - 1: continue
    k = j + 1; name = "SN%03d" % k
    if os.path.exists("%s/%s_meta.npz" % (OUT, name)): continue
    e, t = "%s/%s.edf" % (dl, r), "%s/%s.txt" % (dl, r)
    if not all(subprocess.run(["curl", "-sfL", "--retry", "5", "-o", f, B + os.path.basename(f)]).returncode == 0 for f in (e, t)):
        print(name, r, "download failed", flush=True); continue
    try:
        X, y, pres, side, chans = prepare(e, t)
        np.save("%s/%s_x.npy" % (OUT, name), X.astype(np.float16)); np.savez("%s/%s_meta.npz" % (OUT, name), y=y, present=pres, side=side, subj=k, rec=r)
        print(name, r, len(y), "epochs", np.bincount(y[y >= 0], minlength=5), pres.sum(), "ch", chans, flush=True)
    except Exception as ex:
        import traceback; print(name, r, "FAILED", type(ex).__name__, ex, traceback.format_exc()[-600:], flush=True)
    for f in (e, t):
        if os.path.exists(f): os.remove(f)
print("PREPDONE", start, flush=True)
