import glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "stroke_model", "data_al1")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "labfix.npz")
d = {}
for f in sorted(glob.glob(os.path.join(src, "SN*_meta.npz"))):
    s = os.path.basename(f)[:-9]
    m = np.load(f)
    d[s] = m["y"].astype(np.int64)
    d["old_" + s] = m["y_old"].astype(np.int64)
np.savez_compressed(out, **d)
print("wrote", out, len(d) // 2, "recordings")
