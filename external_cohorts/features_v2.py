import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import extract_features


def _bp(x, lo, hi, fs=100):
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def event_features(x, fs=100):
    n = x.shape[0]; feats = []; names = []
    for c in range(4):
        xc = x[:, c, :]
        sig = _bp(xc, 11, 16, fs)
        env = np.abs(hilbert(sig, axis=-1))
        thr = np.percentile(env, 90, axis=-1, keepdims=True)
        above = env > thr
        onsets = (above[:, 1:] & ~above[:, :-1]).sum(-1)
        feats += [onsets.astype(np.float32), env.mean(-1), env.std(-1)]
        names += [f"spindle_dens_c{c}", f"spindle_amp_c{c}", f"spindle_var_c{c}"]
        sw = _bp(xc, 0.5, 4, fs)
        feats += [np.ptp(sw, axis=-1), np.abs(sw).mean(-1)]
        names += [f"sw_p2p_c{c}", f"sw_amp_c{c}"]
    for c in (4, 5):
        d = np.diff(x[:, c, :], axis=-1)
        feats += [np.log((d ** 2).mean(-1) + 1e-6), np.percentile(np.abs(d), 95, axis=-1)]
        names += [f"eog_mov_c{c}", f"eog_p95_c{c}"]
    emg = x[:, 6, :]
    feats += [np.log(np.sqrt((emg ** 2).mean(-1)) + 1e-6),
              np.percentile(np.abs(emg), 90, axis=-1),
              np.log(np.var(np.diff(emg, axis=-1), axis=-1) + 1e-6)]
    names += ["emg_logrms", "emg_p90", "emg_diffvar"]
    F = np.stack(feats, axis=1).astype(np.float32)
    return np.nan_to_num(F), names


def extract_features_v2(x, fs=100):
    Fb, nb = extract_features(x, fs=fs)
    Fe, ne = event_features(x, fs=fs)
    return np.concatenate([Fb, Fe], axis=1), nb + ne


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from datasets import load_subject
    d = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "processed7", "SN1.npz"), allow_pickle=True)
    x = d["x"].astype(np.float32)
    F, names = extract_features_v2(x)
    print("x", x.shape, "-> features", F.shape, f"({len(names)} total; base + {len([n for n in names if 'spindle' in n or 'sw_' in n or 'eog' in n or 'emg' in n])} event)")
    ev = [n for n in names if any(k in n for k in ("spindle", "sw_", "eog", "emg"))]
    print("event features:", ev)
