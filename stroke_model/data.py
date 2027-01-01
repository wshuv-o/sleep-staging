import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SFM_DATA", os.path.join(HERE, "data_al1"))
MODALITY = ["BAS"] * 8 + ["RESP"] * 4 + ["EKG", "EMG"]
SLOT_NAMES = ["F4-M1", "F3-M2", "C4-M1", "C3-M2", "O2-M1", "O1-M2", "E1-M2", "E2-M2",
              "Thorax", "Abdomen", "Airflow", "Nasal pressure", "ECG", "Chin EMG"]
DEV = "cuda"


def patient(s):
    meta = np.load("%s/SN%d_meta.npz" % (DATA, s))
    x = np.load("%s/SN%d_x.npy" % (DATA, s), mmap_mode="r")
    return x, meta["y"], meta["present"]
