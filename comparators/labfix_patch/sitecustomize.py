import os, re, sys
_P = os.environ.get("SSP_LABFIX")
if _P:
    import numpy as _np
    _FIX = dict(_np.load(_P))
    _orig = _np.load
    _N = [0]

    class _Fixed:
        def __init__(self, z, s):
            self._z, self._s = z, s
        def __getitem__(self, k):
            if k == "y":
                y = self._z["y"]; old = _FIX["old_" + self._s]
                if len(y) != len(old) or not (_np.asarray(y).astype(_np.int64) == old).all():
                    raise RuntimeError("SSP_LABFIX: stored y of %s is not the released-alignment y_old" % self._s)
                _N[0] += 1
                if _N[0] <= 3 or _N[0] % 50 == 0:
                    print("[labfix] corrected labels for %s (%d files so far)" % (self._s, _N[0]), file=sys.stderr, flush=True)
                return _FIX[self._s].astype(_np.asarray(y).dtype)
            return self._z[k]
        def __contains__(self, k): return k in self._z
        def __iter__(self): return iter(self._z)
        def __len__(self): return len(self._z)
        def __enter__(self): return self
        def __exit__(self, *a): self._z.close()
        def __getattr__(self, n): return getattr(self._z, n)

    def _load(file, *a, **k):
        z = _orig(file, *a, **k)
        if isinstance(file, (str, os.PathLike)):
            m = re.fullmatch(r"(SN\d+)\.npz", os.path.basename(os.fspath(file)))
            if m and hasattr(z, "files") and "y" in z.files and m.group(1) in _FIX:
                return _Fixed(z, m.group(1))
        return z
    _np.load = _load
    print("[labfix] active: %s" % _P, file=sys.stderr, flush=True)
