import sys,os,gc,glob
import numpy as np,pandas as pd
Z="--zero" in sys.argv;OUTD=sys.argv[1];ids=[int(a) for a in sys.argv[2:] if a.isdigit()]
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"extract.py")).read();exec(src.split("def one(")[0]);import staging_preprocess as SP
EDF={}
for rd in (DATA+"/zenodo",DATA+"/Dataset"):
    for p in glob.glob(rd+"/SN*.edf"): EDF.setdefault(int(os.path.basename(p)[2:-4]),p)
def offset(edf):
    with open(edf,"rb") as f: h=f.read(256)
    H,M,S=map(int,h[176:184].decode("latin1").split("."));a=pd.read_excel(edf[:-4]+".xlsx",sheet_name="Sleep profile",header=None);t=a.iloc[1,1];assert a.iloc[8,0]==t
    return (t.hour*3600+t.minute*60+t.second-(H*3600+M*60+S)+43200)%86400-43200
def one(s):
    old=np.load(OUT+"/SN%d_meta.npz"%s);y=old["y"];rows=np.load(DATA+"/aligned/rows/SN%d.npy"%s);assert len(rows)==len(y)
    o=0 if Z else offset(EDF[s]);ds=SP.StagingPreprocess(EDF[s],EDF[s][:-4]+".xlsx",dict(WANT),modality=TYPES,window_size=30.0,sfreq=128,preload=True)
    names=ds.raw.ch_names;x=np.zeros((len(y),14,3840),np.float16);pre=np.zeros(14,bool);st=np.round((rows*30+o)*128).astype(int);miss=0
    for c,(_,alts) in enumerate(SLOTS):
        n=next((n for n in alts if n in names),None)
        if n is None: continue
        v=ds.raw.get_data(picks=[n])[0];m,sd=v.mean(),v.std()
        if sd==0: continue
        v=np.clip((v-m)/sd,-1000,1000).astype(np.float32);pre[c]=True;miss=0
        for j,a in enumerate(st):
            l,r=max(a,0),min(a+3840,len(v));miss+=3840-max(0,r-l)
            if r>l: x[j,c,l-a:r-a]=v[l:r]
    assert np.array_equal(pre,old["present"])
    os.makedirs(OUTD,exist_ok=True)
    if Z: d=np.abs(x.astype(np.float32)-np.load(OUT+"/SN%d_x.npy"%s).astype(np.float32));print("ZEROCHECK SN%d largest difference %.4f"%(s,d.max()),flush=True);return
    np.save(OUTD+"/SN%d_x.tmp.npy"%s,x);os.replace(OUTD+"/SN%d_x.tmp.npy"%s,OUTD+"/SN%d_x.npy"%s);np.savez(OUTD+"/SN%d_meta.npz"%s,y=y,present=pre,offset=o);print("[ok] SN%d shift %d s, padded %.1f s"%(s,o,miss/128),flush=True)
for s in ids or sorted(EDF):
    if not os.path.exists(OUT+"/SN%d_meta.npz"%s) or (not Z and os.path.exists(OUTD+"/SN%d_meta.npz"%s)): continue
    try: one(s)
    except Exception as e: print("[FAIL] SN%d %s %s"%(s,type(e).__name__,e),flush=True)
    gc.collect()
print("EXTRACTDONE")
