import numpy as np, pandas as pd, glob, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data"); M = {"Wake": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}
OUT = os.path.join(HERE, "data_al1"); os.makedirs(OUT, exist_ok=True); allY = {}
for f in sorted(glob.glob(os.path.join(HERE, "data_al", "SN*_meta.npz"))):
    s = int(os.path.basename(f)[2:-9]); m = np.load(f); y = m["y"]; rows = np.load(DATA + "/aligned/rows/SN%d.npy" % s)
    p = next(p for rd in (DATA + "/zenodo", DATA + "/Dataset") for p in glob.glob(rd + "/SN%d.xlsx" % s))
    st = np.array([M.get(t, -1) for t in pd.read_excel(p, sheet_name="Sleep profile", header=None).iloc[8:, 1].astype(str).str.strip().values])
    assert np.array_equal(st[rows + 1], y), s
    new = st[rows].copy(); new[new < 0] = y[new < 0]
    np.savez("%s/SN%d_meta.npz" % (OUT, s), y=new.astype(y.dtype), present=m["present"], offset=m["offset"], y_old=y)
    allY["SN%d" % s] = new.astype(y.dtype)
    dst = "%s/SN%d_x.npy" % (OUT, s)
    if not os.path.exists(dst):
        os.link(f.replace("_meta.npz", "_x.npy"), dst)
np.savez_compressed(os.path.join(HERE, "labels_fix.npz"), **allY)
print("done", len(allY))
