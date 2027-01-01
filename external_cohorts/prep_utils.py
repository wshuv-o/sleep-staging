import numpy as np


def zf(v):
    v = np.nan_to_num(np.asarray(v, np.float64))
    o = (v - v.mean(0)) / (v.std(0) + 1e-6)
    o[:, v.std(0) == 0] = 0.0
    return o.astype(np.float32)
