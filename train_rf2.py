import numpy as np, time
from sklearn.metrics import average_precision_score as aps, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
tr=(ts<=29)&(y>=0); te=(ts>=35)&(y>=0)
def rep(tag,m,t0):
    p=m.predict_proba(X[te])[:,1]; pr=p>=0.5
    print(tag,'AP',round(aps(y[te],p),4),'AUC',round(roc_auc_score(y[te],p),4),'P',round((pr&(y[te]==1)).sum()/max(pr.sum(),1),3),'R',round((pr&(y[te]==1)).sum()/y[te].sum(),3),'t',round(time.time()-t0,1))
for cw in ['balanced_subsample']:
    for mf in ['sqrt','log2',0.8]:
        t0=time.time(); m=RandomForestClassifier(n_estimators=400,n_jobs=4,random_state=0,class_weight=cw,max_features=mf).fit(X[tr],y[tr]); rep(f'RF {cw} {mf}',m,t0)
for seed in [1,2]:
    t0=time.time(); m=RandomForestClassifier(n_estimators=400,n_jobs=4,random_state=seed,class_weight='balanced',max_features='sqrt').fit(X[tr],y[tr]); rep(f'RF bal seed{seed}',m,t0)
