import numpy as np, lightgbm as lgb, time
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
te=(ts>=35)&(y>=0); Xte=X[te]; yte=y[te]
m=lgb.Booster(model_file=B+'/cache/lgbm_s3.txt')
t0=time.time(); sv=m.predict(Xte,pred_contrib=True); print('shap',sv.shape,round(time.time()-t0,1))
np.save(B+'/cache/lgbm_s3_shap_full.npy', sv.astype(np.float32))
# balanced sample 1000/1000
rng=np.random.default_rng(0); ill=np.where(yte==1)[0]; lic=np.where(yte==0)[0]
bal=np.concatenate([rng.choice(ill,1000,replace=False), rng.choice(lic,1000,replace=False)])
np.save(B+'/cache/sample2000_bal.npy', bal)
t0=time.time(); svb=m.predict(Xte[bal],pred_contrib=True); print('bal shap',svb.shape,round(time.time()-t0,1))
np.save(B+'/cache/lgbm_s3_shap_bal.npy', svb.astype(np.float32))
# global importance seed3 full test
A=sv[:,:165]; gi=np.abs(A).mean(0); np.save(B+'/cache/lgbm_s3_global_imp.npy',gi)
idx=np.argsort(-gi); print('top15',idx[:15].tolist()); print('top10share',round(float(gi[idx[:10]].sum()/gi.sum()),4),'top1share',round(float(gi[idx[0]]/gi.sum()),4),'f59?',idx[0])
