import gc, glob, os, sys, warnings

import numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common", "preprocessing"))
import mne
from staging_preprocess import StagingPreprocess
from channel_mapping import CHANNEL_MAPPING, LABEL_MAPPING

warnings.simplefilter("ignore")
mne.set_log_level("ERROR")
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "data")
SLOTS = [("BAS", ["F4:M1", "F4:A1"]), ("BAS", ["F3:M2", "F3:A2"]), ("BAS", ["C4:M1", "C4:A1"]),
         ("BAS", ["C3:M2", "C3:A2"]), ("BAS", ["O2:M1", "O2:A1"]), ("BAS", ["O1:M2", "O1:A2"]),
         ("BAS", ["E1:M2", "EOG1:A2"]), ("BAS", ["E2:M2", "EOG2:A2"]),
         ("RESP", ["Thorax", "RIP Thorax"]), ("RESP", ["Abdomen", "RIP Abdomen"]),
         ("RESP", ["Flow Th"]), ("RESP", ["Pressure Flow"]),
         ("EKG", ["ECG 2"]), ("EMG", ["EMG", "Chin 1", "EMG2", "Chin 2"])]
WANT = {n: CHANNEL_MAPPING[n] for _, names in SLOTS for n in names if n in CHANNEL_MAPPING}
TYPES = sorted(set(WANT.values()))


def one(sid, edf):
    ref = np.load("%s/processed7/SN%d.npz" % (DATA, sid))
    ann = os.path.join(os.path.dirname(edf), "SN%d.xlsx" % sid)
    import staging_preprocess as SP
    SP_map = dict(WANT)
    ds = StagingPreprocess(edf, ann, SP_map, modality=TYPES, window_size=30.0, sfreq=128, preload=True)
    names = ds.raw.ch_names
    pick = [next((n for n in alts if n in names), None) for _, alts in SLOTS]
    stats = {}
    for n in pick:
        if n is not None:
            x = ds.raw.get_data(picks=[n])[0]
            stats[n] = (x.mean(), x.std())
    ep = StagingPreprocess.create_windows(ds.raw, ds.description, window_size=30.0, window_stride=30.0,
                                          label_mapping=LABEL_MAPPING, drop_last=True, drop_bad=True)
    y = ep.metadata["target"].to_numpy().astype(np.int64)
    assert np.array_equal(y, ref["y"]), "labels differ from processed7"
    x = np.zeros((len(y), len(SLOTS), 3840), np.float16)
    present = np.zeros(len(SLOTS), bool)
    for c, n in enumerate(pick):
        if n is None or stats[n][1] == 0:
            continue
        v = ep.get_data(picks=[n])[:, 0]
        x[:, c] = np.clip((v - stats[n][0]) / stats[n][1], -1000, 1000)
        present[c] = True
    c4 = resample_poly(x[:, 2].astype(np.float32), 25, 32, axis=1)[::7].ravel()
    r = float(np.corrcoef(c4, ref["x"][::7, 0].astype(np.float32).ravel())[0, 1])
    assert r > 0.95, "C4 does not match processed7 (r=%.3f)" % r
    np.save("%s/SN%d_x.tmp.npy" % (OUT, sid), x)
    os.replace("%s/SN%d_x.tmp.npy" % (OUT, sid), "%s/SN%d_x.npy" % (OUT, sid))
    np.savez("%s/SN%d_meta.npz" % (OUT, sid), y=y, present=present)
    print("[ok] SN%d %d epochs, channels %d/14, C4 r=%.3f" % (sid, len(y), present.sum(), r), flush=True)


edfs = {}
for rd in (DATA + "/zenodo", DATA + "/Dataset"):
    for p in glob.glob(rd + "/SN*.edf"):
        edfs.setdefault(int(os.path.basename(p)[2:-4]), p)
os.makedirs(OUT, exist_ok=True)
for sid in [int(a) for a in sys.argv[1:]] or sorted(edfs):
    if os.path.exists("%s/SN%d_meta.npz" % (OUT, sid)) or not os.path.exists("%s/processed7/SN%d.npz" % (DATA, sid)):
        continue
    try:
        one(sid, edfs[sid])
    except Exception as e:
        print("[FAIL] SN%d %s: %s" % (sid, type(e).__name__, e), flush=True)
    gc.collect()
print("EXTRACTDONE", flush=True)
