import numpy as np, lightgbm as lgb, time, json
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
te=(ts>=35)&(y>=0); Xte=X[te]
m=lgb.Booster(model_file=B+'/cache/lgbm_s3.txt')
x=Xte[:200].copy()
# warmup
for i in range(20): m.predict(x[i:i+1])
t0=time.time()
for i in range(200): m.predict(x[i:i+1])
t_score=(time.time()-t0)/200
t0=time.time()
for i in range(200): m.predict(x[i:i+1],pred_contrib=True)
t_shap=(time.time()-t0)/200
t0=time.time()
for i in range(200): m.predict(x[i:i+1],pred_contrib=True,pred_leaf=False)
print('single score us',round(t_score*1e6,1),'shap us',round(t_shap*1e6,1))
# batch scoring throughput
t0=time.time(); m.predict(Xte); tb=time.time()-t0
print('batch 16670 score ms',round(tb*1e3,1),'per row us',round(tb/len(Xte)*1e6,1))
res=dict(score_single_us=float(t_score*1e6), shap_single_us=float(t_shap*1e6), batch_score_ms=float(tb*1e3))
json.dump(res,open(B+'/cache/latency_results.json','w'))
