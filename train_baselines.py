import numpy as np, time
from sklearn.metrics import average_precision_score as aps, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
tr=(ts<=29)&(y>=0); va=(ts>=30)&(ts<=34)&(y>=0); te=(ts>=35)&(y>=0)
for cw in [None,'balanced']:
    t0=time.time(); m=RandomForestClassifier(n_estimators=400,n_jobs=4,random_state=0,class_weight=cw)
    m.fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]
    pr=p>=0.5
    print('RF cw',cw,'AP',round(aps(y[te],p),4),'AUC',round(roc_auc_score(y[te],p),4),
          'P',round((pr&(y[te]==1)).sum()/max(pr.sum(),1),3),'R',round((pr&(y[te]==1)).sum()/y[te].sum(),3),'t',round(time.time()-t0,1))
    np.save(B+f'/cache/rf_pred_{cw}.npy',p)
for cw in [None,'balanced']:
    sc=StandardScaler().fit(X[tr]); Xtr=sc.transform(X[tr]); Xte=sc.transform(X[te])
    for C in [1.0]:
        t0=time.time(); m=LogisticRegression(max_iter=2000,class_weight=cw,C=C)
        m.fit(Xtr,y[tr]); p=m.predict_proba(Xte)[:,1]; pr=p>=0.5
        print('LR cw',cw,'AP',round(aps(y[te],p),4),'AUC',round(roc_auc_score(y[te],p),4),
              'P@.5',round((pr&(y[te]==1)).sum()/max(pr.sum(),1),3),'R@.5',round((pr&(y[te]==1)).sum()/y[te].sum(),3),'t',round(time.time()-t0,1))
        np.save(B+f'/cache/lr_pred_{cw}.npy',p)
