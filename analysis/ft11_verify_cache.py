import sys, glob, json, numpy as np
k = sys.argv[1]; d = "stroke_model/cache_ft11/fold%s" % k
fs = sorted(glob.glob(d + "/SN*.npz")); assert fs, "no cache files"
cols = [188,189,190,191,192,193,200]; bad = 0; width = set()
for f in fs:
    s = np.load(f)["side"].astype(np.float32); width.add(s.shape[1])
    if np.abs(s[:, cols]).max() != 0: bad += 1
    if np.abs(np.delete(s, cols, 1)).max() == 0: bad += 1
print("VERIFY fold", k, "files", len(fs), "side width", width, "files with nonzero dropped cols or empty rest:", bad)
assert bad == 0
import os
os.environ["SFM_DATA"] = "stroke_model/data_al1"
sp = json.load(open(d + "/split.json")); s = sp["tr"][0]
meta = np.load("stroke_model/data_al1/SN%d_meta.npz" % s)
print("raw present[0,1,11] for SN%d:" % s, meta["present"][[0,1,11]].tolist(), "(forced False by SFM_DROP11 in training/cache)")
