import numpy as np
CARD = ["ECG", "Flow", "Thorax", "Abdomen", "Effort", "SpO2", "Pulse"]
def cardio_feats(card):
    i = {c: k for k, c in enumerate(CARD)}
    def ll(x): return np.abs(np.diff(x, axis=1)).mean(1)
    sp = card[:, i["SpO2"]]
    f = [sp.mean(1), sp.min(1), sp.std(1), np.median(sp, 1) - sp.min(1),
         card[:, i["Pulse"]].mean(1), card[:, i["Pulse"]].std(1),
         card[:, i["ECG"]].std(1), ll(card[:, i["ECG"]]),
         card[:, i["Flow"]].std(1), ll(card[:, i["Flow"]]),
         card[:, i["Thorax"]].std(1), card[:, i["Abdomen"]].std(1), card[:, i["Effort"]].std(1)]
    th, ab = card[:, i["Thorax"]], card[:, i["Abdomen"]]
    asyn = np.array([np.corrcoef(th[k], ab[k])[0, 1] if th[k].std() > 0 and ab[k].std() > 0 else 0.0
                     for k in range(len(card))])
    f.append(np.nan_to_num(asyn))
    return np.nan_to_num(np.stack(f, 1)).astype(np.float32)
