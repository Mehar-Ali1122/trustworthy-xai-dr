# Bootstrap 95% CI for test QWK from confusion matrices transcribed from notebook cell outputs.
import numpy as np, json
from sklearn.metrics import cohen_kappa_score
CM = {
 "Swin-T_IDRiD": [[20,4,9,0,1],[3,0,2,0,0],[3,1,16,8,4],[2,0,4,12,1],[0,1,5,3,4]],
 "ViT-B16_IDRiD":[[25,0,9,0,0],[3,0,2,0,0],[5,0,23,1,3],[2,0,6,5,6],[1,0,5,2,5]],
 "Swin-T_APTOS": [[196,2,1,0,0],[3,18,8,0,1],[0,8,71,6,2],[0,0,9,8,0],[0,3,12,3,15]],
 "ViT-B16_APTOS":[[196,2,1,0,0],[3,14,13,0,0],[1,5,74,6,1],[0,0,8,8,1],[0,1,12,4,16]],
}
REP = {"Swin-T_IDRiD":(0.6002,0.5049),"ViT-B16_IDRiD":(0.6454,0.5631),"Swin-T_APTOS":(0.8858,0.8415),"ViT-B16_APTOS":(0.9070,0.8415)}
rng = np.random.default_rng(0); out = {}
pairs = {}
for k, m in CM.items():
    m = np.array(m); y=[];p=[]
    for i in range(5):
        for j in range(5): y += [i]*m[i,j]; p += [j]*m[i,j]
    y=np.array(y); p=np.array(p); pairs[k]=(y,p)
    q = cohen_kappa_score(y,p,weights="quadratic"); acc=(y==p).mean()
    assert abs(q-REP[k][0])<5e-5 and abs(acc-REP[k][1])<5e-5, (k,q,acc)
    bs=[]
    for _ in range(5000):
        ix=rng.integers(0,len(y),len(y)); bs.append(cohen_kappa_score(y[ix],p[ix],weights="quadratic"))
    lo,hi=np.percentile(bs,[2.5,97.5]); out[k]=dict(qwk=round(q,4),acc=round(acc,4),n=int(len(y)),ci95=[round(lo,3),round(hi,3)])
    print(k,out[k])
json.dump(out,open("results/qwk_bootstrap_ci.json","w"),indent=1)
