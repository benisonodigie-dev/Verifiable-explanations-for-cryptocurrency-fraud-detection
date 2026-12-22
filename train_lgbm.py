import numpy as np, lightgbm as lgb, time, json
from sklearn.metrics import average_precision_score, roc_auc_score
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
tr=(ts<=29)&(y>=0); va=(ts>=30)&(ts<=34)&(y>=0); te=(ts>=35)&(y>=0)
def ap(yy,pp): return average_precision_score(yy,pp)
params=dict(objective='binary', num_leaves=63, learning_rate=0.05, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, scale_pos_weight=8.19,
            min_data_in_leaf=20, verbosity=-1, seed=42, num_threads=4, deterministic=True)
t0=time.time()
dtr=lgb.Dataset(X[tr],label=y[tr]); dva=lgb.Dataset(X[va],label=y[va],reference=dtr)
m=lgb.train(params,dtr,num_boost_round=2000,valid_sets=[dva],
            callbacks=[lgb.early_stopping(100,first_metric_only=True,verbose=False)])
print('trees',m.best_iteration,'time',round(time.time()-t0,1))
p=m.predict(X[te]); np.save(B+'/cache/lgbm_pred_test.npy',p); m.save_model(B+'/cache/lgbm_model.txt')
yt=y[te]; tst=ts[te]
print('val AP',round(ap(y[va],m.predict(X[va])),4),'test AP',round(ap(yt,p),4),'AUC',round(roc_auc_score(yt,p),4))
for name,lo,hi in [('early',35,42),('late',43,49)]:
    mm=(tst>=lo)&(tst<=hi); print(name, mm.sum(), int(yt[mm].sum()), round(ap(yt[mm],p[mm]),4))
print({int(s): round(ap(yt[tst==s],p[tst==s]),3) for s in range(35,50)})
pr=p>=0.5; tp=((pr)&(yt==1)).sum(); print('th0.5 P',round(tp/pr.sum(),3),'R',round(tp/yt.sum(),3),'F1',round(2*tp/(pr.sum()+yt.sum()),3))
print('mean p overall', p.mean(), 'mean p illicit', p[yt==1].mean(), 'mean p licit', p[yt==0].mean())
