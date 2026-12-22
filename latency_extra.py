import numpy as np, lightgbm as lgb, time, json, hashlib
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
te=(ts>=35)&(y>=0); Xte=X[te].astype(np.float32)
m=lgb.Booster(model_file=B+'/cache/lgbm_s3.txt')
t0=time.time(); s=m.predict(Xte); t_score_batch=time.time()-t0
t0=time.time(); sh=m.predict(Xte, pred_contrib=True); t_shap_batch=time.time()-t0
t0=time.time(); m.predict(Xte[:100], pred_contrib=True); t_shap100=time.time()-t0
res=json.load(open(B+'/cache/latency_results.json'))
res['score_batch_us_per_row']=float(t_score_batch/len(Xte)*1e6)
res['shap_batch_s']=float(t_shap_batch); res['shap_batch_ms_per_row']=float(t_shap_batch/len(Xte)*1e3)
res['shap_100_ms_per_row']=float(t_shap100/100*1e3)
# record build cost: canonical JSON + 3 digests + top10
import json as J
rng=np.random.default_rng(0)
idx=rng.choice(len(Xte), 2000, replace=False)
T0=time.time()
for i in idx:
    v=Xte[i]; fd='sha256:'+hashlib.sha256(','.join(format(float(x),'.6f') for x in v).encode()).hexdigest()
    a=sh[i]; top=[[int(k),round(float(a[k]),6)] for k in np.argsort(-np.abs(a))[:10]]
    rec={'tx':int(i),'ts':int(ts[te][i]),'score':round(float(s[i]),6),'model':'tree:sha256:abcdef','method':'TreeSHAP','config':'x'*64,'feature_digest':fd,'attr_digest':'sha256:'+hashlib.sha256(b'x'*165).hexdigest(),'top':top}
    b=J.dumps(rec,sort_keys=True,separators=(',',':')).encode()
t_rec=(time.time()-T0)/len(idx)
res['record_build_us']=float(t_rec*1e6)
res['shap_share_pct']=float(res['shap_batch_ms_per_row']*1000/(res['shap_batch_ms_per_row']*1000+res['record_build_us']+0.7+0.63+res['score_batch_us_per_row'])*100)
res['total_per_alert_ms']=float((res['shap_batch_ms_per_row']*1000+res['record_build_us']+0.7+0.63+res['score_batch_us_per_row'])/1000)
res['million_alerts_min']=float(res['total_per_alert_ms']*1e6/1000/60)
json.dump(res,open(B+'/cache/latency_results.json','w'),indent=1)
print(json.dumps(res,indent=1))
