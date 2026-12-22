import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, time
from sklearn.metrics import average_precision_score as aps, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(4)
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; src=d['src']; dst=d['dst']; N=len(X)
tr=(ts<=29)&(y>=0); va=(ts>=30)&(ts<=34)&(y>=0); te=(ts>=35)&(y>=0)
yte=y[te]; tste=ts[te]; yva=y[va]
def save(tag, pv, pt): np.save(B+f'/cache/final_{tag}_val.npy',pv.astype(np.float32)); np.save(B+f'/cache/final_{tag}_test.npy',pt.astype(np.float32))
# LR
sc=StandardScaler().fit(X[tr]); lr=LogisticRegression(max_iter=2000,class_weight='balanced').fit(sc.transform(X[tr]),y[tr])
save('lr', lr.predict_proba(sc.transform(X[va]))[:,1], lr.predict_proba(sc.transform(X[te]))[:,1])
# RF
rf=RandomForestClassifier(n_estimators=400,n_jobs=4,random_state=0,class_weight='balanced_subsample').fit(X[tr],y[tr])
save('rf', rf.predict_proba(X[va])[:,1], rf.predict_proba(X[te])[:,1])
# GNN
def make_adj(kind):
    s=np.concatenate([src,np.arange(N)]); t=np.concatenate([dst,np.arange(N)])
    idx=torch.tensor(np.stack([s,t]),dtype=torch.long)
    A=torch.sparse_coo_tensor(idx,torch.ones(idx.shape[1]),size=(N,N)).coalesce()
    ind=A.indices(); val=A.values(); deg=torch.zeros(N).scatter_add_(0,ind[0],val)
    di=deg.pow(-0.5 if kind=='gcn' else -1.0); di[torch.isinf(di)]=0
    val=(di[ind[0]]*val*di[ind[1]]) if kind=='gcn' else (di[ind[0]]*val)
    return torch.sparse_coo_tensor(ind,val,size=(N,N)).coalesce()
class G(nn.Module):
    def __init__(self):
        super().__init__(); self.l1=nn.Linear(X.shape[1],64); self.l2=nn.Linear(64,1); self.drop=nn.Dropout(0.3)
    def forward(self,A,X):
        h=torch.sparse.mm(A,X); h=F.relu(self.l1(h)); h=self.drop(h)
        h=torch.sparse.mm(A,h); return self.l2(h).squeeze(1)
Xt=torch.tensor(X,dtype=torch.float32)
for kind,sd in [('gcn',0),('sage',2)]:
    A=make_adj(kind); m=G(); m.load_state_dict(torch.load(B+f'/cache/gnn_{kind}_s{sd}.pt')); m.eval()
    with torch.no_grad():
        out=torch.sigmoid(m(A,Xt)).numpy()
    save(kind+'_s%d'%sd, out[va], out[te])
# LightGBM seed3
save('lgbm', np.load(B+'/cache/lgbm_s3_predval.npy'), np.load(B+'/cache/lgbm_s3_predtest.npy'))
models={'LR':'lr','RF':'rf','LightGBM':'lgbm','GCN':'gcn_s0','GraphSAGE':'sage_s2'}
def f1(p,t): pr=p>=t; tp=((pr)&(yte==1)).sum(); return 2*tp/(pr.sum()+yte.sum()) if (pr.sum()+yte.sum()) else 0
def P(p,t): pr=p>=t; return ((pr)&(yte==1)).sum()/pr.sum() if pr.sum() else 0
def R(p,t): return ((p>=t)&(yte==1)).sum()/yte.sum()
out={}
for name,tag in models.items():
    pv=np.load(B+f'/cache/final_{tag}_val.npy'); pt=np.load(B+f'/cache/final_{tag}_test.npy')
    # val-tuned threshold maximizing F1
    cand=np.unique(np.round(pv,4)); best=(0,-1)
    for t in cand:
        pr=pv>=t; tp=((pr)&(yva==1)).sum(); f=2*tp/(pr.sum()+yva.sum()+1e-12)
        if f>best[1]: best=(t,f)
    thr=best[0]
    r=dict(ap=aps(yte,pt), auc=roc_auc_score(yte,pt), p05=P(pt,0.5), r05=R(pt,0.5), f105=f1(pt,0.5),
           thr=thr, pv_thr=P(pt,thr), rv_thr=R(pt,thr), f1v_thr=f1(pt,thr), valap=aps(yva,pv))
    # per period
    for nm,lo,hi in [('early',35,42),('late',43,49)]:
        m=(tste>=lo)&(tste<=hi); r[nm+'_ap']=aps(yte[m],pt[m]); r[nm+'_n']=int(m.sum()); r[nm+'_ill']=int(yte[m].sum())
    out[name]=r
    print(name, {k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
# bootstrap
rng=np.random.default_rng(123); Bn=1000
def boot_ap(yt,pt,keys):
    vals=[]
    for _ in range(Bn):
        i=rng.integers(0,len(yt),len(yt)); 
        if yt[i].sum()==0: continue
        vals.append([aps(yt[i],pt[i]) if k=='full' else aps(yt[i][mask[i]],pt[i][mask[i]]) for k,mask in keys])
    return np.percentile(vals,[2.5,97.5],axis=0)
earlym=(tste>=35)&(tste<=42); latem=(tste>=43)&(tste<=49)
keys=[('full',np.ones(len(yte),bool)),('early',earlym),('late',latem)]
boot={}
for name,tag in models.items():
    pt=np.load(B+f'/cache/final_{tag}_test.npy')
    ci=boot_ap(yte,pt,keys); boot[name]=ci.tolist()
    print('CI',name,'AP',np.round(ci[:,0],3),'early',np.round(ci[:,1],3),'late',np.round(ci[:,2],3))
# paired difference LGBM vs RF
pl=np.load(B+'/cache/final_lgbm_test.npy'); pr=np.load(B+'/cache/final_rf_test.npy')
dif=[]; rng=np.random.default_rng(7)
for _ in range(Bn):
    i=rng.integers(0,len(yte),len(yte)); dif.append(aps(yte[i],pl[i])-aps(yte[i],pr[i]))
print('paired diff LGBM-RF', round(np.mean(pl.std()*0+ (aps(yte,pl)-aps(yte,pr))),5), np.round(np.percentile(dif,[2.5,97.5]),4))
json.dump(dict(models=out,boot=boot), open(B+'/cache/final_metrics.json','w'), indent=1, default=float)
