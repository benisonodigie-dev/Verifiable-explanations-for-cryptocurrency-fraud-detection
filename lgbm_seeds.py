import numpy as np, lightgbm as lgb, time, json
from sklearn.metrics import average_precision_score as aps, roc_auc_score
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
tr=(ts<=29)&(y>=0); va=(ts>=30)&(ts<=34)&(y>=0); te=(ts>=35)&(y>=0)
te_idx=np.where(te)[0]; yte=y[te]; tste=ts[te]
# fixed 2,000-node stratified sample: 130 illicit + 1,870 licit (test proportions)
rng=np.random.default_rng(0)
ill=np.where(yte==1)[0]; lic=np.where(yte==0)[0]
sample_local=np.concatenate([rng.choice(ill,130,replace=False), rng.choice(lic,1870,replace=False)])
np.save(B+'/cache/sample2000_local.npy', sample_local)
print('sample',len(sample_local),'ill',int(yte[sample_local].sum()),'mean p check later')
params=dict(objective='binary', num_leaves=63, learning_rate=0.05, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, scale_pos_weight=8.19,
            min_data_in_leaf=20, verbosity=-1, num_threads=4)
res={}
for s in range(8):
    t0=time.time()
    p=dict(params); p['seed']=s; p['bagging_seed']=s; p['feature_fraction_seed']=s
    dtr=lgb.Dataset(X[tr],label=y[tr]); dva=lgb.Dataset(X[va],label=y[va],reference=dtr)
    m=lgb.train(p,dtr,num_boost_round=2000,valid_sets=[dva],
                callbacks=[lgb.early_stopping(100,first_metric_only=True,verbose=False)])
    pv=m.predict(X[va]); pt=m.predict(X[te])
    # SHAP on 2,000 sample
    sv=m.predict(X[te][sample_local], pred_contrib=True)[:,:165]
    np.save(B+f'/cache/lgbm_s{s}_shap2000.npy', sv.astype(np.float32))
    np.save(B+f'/cache/lgbm_s{s}_predtest.npy', pt.astype(np.float32))
    np.save(B+f'/cache/lgbm_s{s}_predval.npy', pv.astype(np.float32))
    m.save_model(B+f'/cache/lgbm_s{s}.txt')
    res[s]=dict(trees=int(m.best_iteration), ap=float(aps(yte,pt)), auc=float(roc_auc_score(yte,pt)),
                valap=float(aps(y[va],pv)), meanp=float(pt.mean()))
    print(s, res[s], round(time.time()-t0,1),'s',flush=True)
json.dump(res, open(B+'/cache/lgbm_seeds_summary.json','w'), indent=1)
