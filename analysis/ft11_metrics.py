import numpy as np, json, sys
from sklearn.metrics import cohen_kappa_score, f1_score
accs=[]; Y=[]; P=[]; lines=[]
for k in range(10):
    sp=json.load(open("stroke_model/cache_ft11/fold%d/split.json"%k)); te=sp["te"]
    t=np.load("stroke_model/ft11_test/fold%d/test_probs.npz"%k)
    fy=[];fp=[]
    for s in te:
        y=np.load("stroke_model/cache_ft11/fold%d/SN%d.npz"%(k,s))["y"]; p=t["SN%d"%s]
        assert len(p)==len(y),(k,s,p.shape,y.shape)
        m=y>=0; pr=p[m].argmax(1); yy=y[m]
        lines.append("SN%d fold %d %d %d"%(s,k,m.sum(),(pr==yy).sum())); fy.append(yy); fp.append(pr)
    fy=np.concatenate(fy); fp=np.concatenate(fp); accs.append((fy==fp).mean()*100); Y.append(fy); P.append(fp)
Y=np.concatenate(Y); P=np.concatenate(P)
print("nights",len(lines),"epochs",len(Y))
print("fold acc:", " ".join("%.2f"%a for a in accs))
print("mean %.2f SD %.2f"%(np.mean(accs),np.std(accs,ddof=1)))
print("pooled acc %.2f kappa %.3f macroF1 %.2f"%((Y==P).mean()*100,cohen_kappa_score(Y,P),f1_score(Y,P,average="macro")*100))
print("per-class F1", np.round(f1_score(Y,P,average=None)*100,2).tolist())
open("stroke_model/grouped11/ft11_test_per_night.txt","w").write("\n".join(lines)+"\n")
