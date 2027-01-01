import glob, os, sys, zlib, json
import numpy as np, pyedflib
from math import gcd
from scipy.signal import resample_poly
SITE, OUT = sys.argv[1], sys.argv[2]; START = int(sys.argv[3]) if len(sys.argv) > 3 else 0; N = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
ROOT = os.path.dirname(glob.glob(os.environ.get("HSP_ROOT", "data/hsp_raw") + "/**/physiological_data", recursive=True)[0])
FS = 128; EP = 30 * FS
STAGE = {5: 0, 3: 1, 2: 2, 1: 3, 4: 4}
SLOTS = [["F4-M1", ("F4", "M1")], ["F3-M2", ("F3", "M2")], ["C4-M1", ("C4", "M1")], ["C3-M2", ("C3", "M2")],
         ["O2-M1", ("O2", "M1")], ["O1-M2", ("O1", "M2")], ["E1-M2", "E1", ("E1", "M2")], ["E2-M2", "E2-M1", "E2", ("E2", "M2")],
         ["Thorax", "CHEST", "THORACIC"], ["Abdomen", "ABD", "ABDOMINAL"], ["Thermistor", "THERM", "AIRFLOW", "AirFlow"],
         ["Nasal Pressure", "NPT", "PTAF", "Pressure"], ["EKG", "ECG-LA"],
         ["CHIN1-CHIN2", "Chin1-Chin2", "CHIN", ("ChinL", "ChinR"), ("ChinA", "ChinL"), ("CHIN1", "CHIN2")]]
def read(e, idx, name):
    i = idx[name]; v = e.readSignal(i).astype(np.float64); fs = e.getSampleFrequency(i)
    if abs(fs - FS) > 1e-6:
        fr = int(round(fs)); g = gcd(FS, fr); v = resample_poly(v, FS // g, fr // g)
    return v
def one(f):
    sid = os.path.basename(f)[:-4]
    ann = glob.glob(os.path.join(ROOT, "human_annotations", SITE, sid + "_expert_annotations.edf"))
    if not ann: return None, "no human annotation"
    a = pyedflib.EdfReader(ann[0]); k = a.getSignalLabels().index("stage_expert")
    st = np.round(a.readSignal(k)).astype(int); a0 = a.getStartdatetime(); a.close()
    e = pyedflib.EdfReader(f); idx = {l: i for i, l in enumerate(e.getSignalLabels())}; t0 = e.getStartdatetime()
    hdr = (a0 - t0).total_seconds()
    off = 0.0
    psg_h = e.getFileDuration() / 3600
    n = len(st); x = np.zeros((n, 14, EP), np.float16); present = np.zeros(14, bool); used = []
    for c, cands in enumerate(SLOTS):
        d = next((d for d in cands if (d in idx if isinstance(d, str) else (d[0] in idx and d[1] in idx))), None)
        if d is None: used.append(None); continue
        v = read(e, idx, d) if isinstance(d, str) else read(e, idx, d[0]) - read(e, idx, d[1])
        s0 = int(round(off * FS)); need = n * EP
        w = np.zeros(need); l, r = max(s0, 0), min(s0 + need, len(v))
        if r > l: w[l - s0:r - s0] = v[l:r]
        m, sd = v.mean(), v.std()
        if sd == 0: used.append(None); continue
        x[:, c] = np.clip((w - m) / sd, -1000, 1000).reshape(n, EP).astype(np.float16)
        x[:, c][np.arange(need).reshape(n, EP)[:, 0] + s0 >= len(v)] = 0
        present[c] = True; used.append(d if isinstance(d, str) else "%s-%s" % d)
    e.close()
    y = np.array([STAGE.get(int(s), -1) for s in st], np.int64)
    if not present[:6].any(): return None, "no EEG"
    b = x.view(np.uint8).reshape(-1, 2).T.copy()
    np.savez(os.path.join(OUT, sid + ".npz"), xz=np.frombuffer(zlib.compress(b.tobytes(), 3), np.uint8), shape=np.array(x.shape), y=y, present=present, offset=np.array(off))
    return dict(n=n, scored=int((y >= 0).sum()), off=off, hdr_diff=hdr, psg_h=psg_h, ann_h=n / 120, used=used), None
os.makedirs(OUT, exist_ok=True)
fs = sorted(glob.glob(os.path.join(ROOT, "physiological_data", SITE, "**", "*.edf"), recursive=True))[START:START + N]
log = {}
def safe(f):
    try:
        return one(f)
    except Exception as ex:
        return None, "%s %s" % (type(ex).__name__, str(ex)[:200])
from multiprocessing import Pool
with Pool(4) as pool:
    results = pool.map(safe, fs, chunksize=1)
for i, (f, (info, err)) in enumerate(zip(fs, results)):
    log[os.path.basename(f)] = info or err
    print(i, os.path.basename(f), (info["n"], info["scored"], round(info["psg_h"], 3), round(info["ann_h"], 3)) if info else err, flush=True)
json.dump(log, open(os.path.join(OUT, "convert_log_%s_%d.json" % (SITE, START)), "w"), indent=1)
print("CONVDONE", len(fs), sum(isinstance(v, dict) for v in log.values()))
