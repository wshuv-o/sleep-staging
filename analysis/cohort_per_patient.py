import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "stroke_model"); import grouped_folds as gf
X = pd.read_excel("data/Dataset/subject_description.xlsx"); X["s"] = np.arange(1, len(X) + 1); X = X.set_index("s")
S = [s for s in range(1, 101) if s != 28]; pid = {}
for i, g in enumerate(gf.GROUPS):
    for s in g: pid[s] = i
pats = {}
for s in S: pats.setdefault(pid.get(s, 1000 + s), []).append(s)
first = sorted(min(v) for v in pats.values()); assert len(first) == 86, len(first)
num = lambda c: pd.to_numeric(X.loc[first, c], errors="coerce")
J = {"n_patients": len(first), "repeat": {str(k): [v for v in pats.values() if len(v) == k].__len__() for k in (2, 3)}}
a = num("Age_1.2"); J["age"] = [a.mean(), a.std(), a.min(), a.max()]
sx = X.loc[first, "sex"]; J["male"] = [int((sx == 1).sum()), 100 * (sx == 1).mean()]
b = num("BMI2.g.1"); J["bmi"] = [int(b.notna().sum()), b.median(), b.quantile(.25), b.quantile(.75)]
for c, nm in (("Hypertension_2.a", "htn"), ("Diabetes_2.b", "dm")):
    v = num(c); v = v[v.isin([0, 1])]; J[nm] = [int(len(v)), int(v.sum()), 100 * v.mean()]
for c, nm in (("NIHSS_scale", "nihss"), ("MRS_scale", "mrs"), ("Barthel_scale ", "barthel")):
    v = num(c).dropna(); J[nm] = [int(len(v)), v.median(), v.quantile(.25), v.quantile(.75)]
    if nm == "nihss": J["nihss_0"] = int((v == 0).sum()); J["nihss_ge5"] = int((v >= 5).sum())
    if nm == "mrs": J["mrs_ge3"] = int((v >= 3).sum())
v = pd.to_numeric(X.loc[S, "NIHSS_scale"], errors="coerce"); J["rec_nihss_n"] = int(v.notna().sum()); J["rec_nihss_0"] = int((v == 0).sum())
json.dump(J, open(sys.argv[1], "w"), indent=1, default=float); print(json.dumps(J, default=float))
