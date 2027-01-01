import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)
import build_multimodal as B

OUT = os.path.join(DATA, "pressure_flow")


def main():
    os.makedirs(OUT, exist_ok=True)
    B.CARD = [("PressureFlow", ["Pressure Flow"])]
    edf = {}
    for p in (glob.glob(os.path.join(DATA, "Dataset", "**", "*.edf"), recursive=True)
              + glob.glob(os.path.join(DATA, "zenodo", "*.edf"))):
        edf.setdefault(B.sid_of(p), p)
    done = missing = 0
    for p7 in sorted(glob.glob(os.path.join(DATA, "processed7", "SN*.npz")),
                     key=lambda p: int(os.path.basename(p)[2:-4])):
        sid = os.path.basename(p7)[:-4]
        dst = os.path.join(OUT, sid + ".npz")
        if os.path.exists(dst) or sid not in edf:
            if sid not in edf:
                print("[no edf] %s" % sid)
            continue
        n = len(np.load(p7, allow_pickle=True)["y"])
        x, valid = B.read_card(edf[sid], n)
        np.savez_compressed(dst, pflow=x[:, 0].astype(np.float16), valid=bool(valid[0]))
        done += 1; missing += int(not valid[0])
        print("[ok] %s %d epochs, pressure flow %s" % (sid, n, "present" if valid[0] else "ABSENT"),
              flush=True)
    print("wrote %d recordings, %d without the channel -> %s" % (done, missing, OUT))


if __name__ == "__main__":
    main()
