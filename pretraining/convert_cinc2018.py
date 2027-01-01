import os, sys, json, zlib, urllib.request, shutil
import numpy as np, wfdb
from math import gcd
from scipy.signal import resample_poly
OUT, START, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BASE = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/"
FS = 128; EP = 30 * FS
STAGE = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
SLOTS = ["F4-M1", "F3-M2", "C4-M1", "C3-M2", "O2-M1", "O1-M2", "E1-M2", None, "CHEST", "ABD", "AIRFLOW", None, "ECG", "Chin1-Chin2"]
def get(url, dst):
    for t in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
            return
        except Exception as ex:
            err = ex
    raise err
def one(rec):
    sid = rec.split("/")[-1]; tmp = os.environ.get("CTMP", "/tmp/cinc") + "/" + sid; os.makedirs(tmp, exist_ok=True)
    try:
        for e in ("hea", "mat", "arousal"):
            get(BASE + rec + "." + e, "%s/%s.%s" % (tmp, sid, e))
        r = wfdb.rdrecord("%s/%s" % (tmp, sid)); fs = r.fs; sig = r.p_signal; names = r.sig_name
        a = wfdb.rdann("%s/%s" % (tmp, sid), "arousal")
        st = [(int(s), STAGE[n]) for s, n in zip(a.sample, a.aux_note) if n in STAGE]
        ep_in = int(round(30 * fs)); n = sig.shape[0] // ep_in
        if not st or n < 10: return None, "no stages"
        y = np.full(n, -1, np.int64)
        for k, (s, v) in enumerate(st):
            e0 = s // ep_in; e1 = st[k + 1][0] // ep_in if k + 1 < len(st) else n
            y[e0:e1] = v
        x = np.zeros((n, 14, EP), np.float16); present = np.zeros(14, bool); used = []
        fr = int(round(fs)); g = gcd(FS, fr)
        for c, nm in enumerate(SLOTS):
            if nm is None or nm not in names: used.append(None); continue
            v = sig[: n * ep_in, names.index(nm)].astype(np.float64)
            v = np.nan_to_num(v)
            v = resample_poly(v, FS // g, fr // g)[: n * EP]
            if len(v) < n * EP: v = np.pad(v, (0, n * EP - len(v)))
            m, sd = v.mean(), v.std()
            if sd == 0: used.append(None); continue
            x[:, c] = np.clip((v - m) / sd, -1000, 1000).reshape(n, EP).astype(np.float16)
            present[c] = True; used.append(nm)
        if not present[:6].any(): return None, "no EEG"
        b = x.view(np.uint8).reshape(-1, 2).T.copy()
        np.savez(os.path.join(OUT, sid + ".npz"), xz=np.frombuffer(zlib.compress(b.tobytes(), 3), np.uint8), shape=np.array(x.shape), y=y, present=present, offset=np.array(0.0))
        return dict(n=n, scored=int((y >= 0).sum()), fs=fs, cnt=np.bincount(y[y >= 0], minlength=5).tolist(), used=used, aligned=all(s % ep_in == 0 for s, _ in st)), None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
def safe(rec):
    try:
        return one(rec)
    except Exception as ex:
        return None, "%s %s" % (type(ex).__name__, str(ex)[:200])
def main():
    os.makedirs(OUT, exist_ok=True)
    with urllib.request.urlopen(BASE + "RECORDS", timeout=120) as r:
        recs = [l.strip() for l in r.read().decode().split() if l.startswith("training/")]
    recs = recs[START:START + N]
    from multiprocessing import Pool
    log = {}
    with Pool(4) as pool:
        for i, (rec, (info, err)) in enumerate(zip(recs, pool.imap(safe, recs))):
            log[rec] = info or err
            print(i, rec, (info["n"], info["scored"], info["cnt"], info["aligned"], sum(u is not None for u in info["used"])) if info else err, flush=True)
    json.dump(log, open(os.path.join(OUT, "convert_log_cinc_%d.json" % START), "w"), indent=1)
    print("CONVDONE", len(recs), sum(isinstance(v, dict) for v in log.values()), flush=True)
if __name__ == "__main__":
    main()
