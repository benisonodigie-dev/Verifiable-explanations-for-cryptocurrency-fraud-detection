import numpy as np, lightgbm as lgb, time, json
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
m=lgb.Booster(model_file=B+'/cache/lgbm_model.txt')
te=(ts>=35)&(y>=0); Xte=X[te]; yte=y[te]; tste=ts[te]
mu=X[(ts<=29)&(y>=0)].mean(0)   # training labelled mean
import os
t0=time.time()
if os.path.exists(B+'/cache/lgbm_shap_test.npy'):
    sv=np.load(B+'/cache/lgbm_shap_test.npy')
else:
    sv=m.predict(Xte, pred_contrib=True)
    np.save(B+'/cache/lgbm_shap_test.npy', sv)
print('shap',sv.shape, round(time.time()-t0,2),'s')
A=sv[:,:165]; bias=sv[:,165]
p=m.predict(Xte)
print('max |shap+bias-p| check:', np.abs((A.sum(1)+bias)-p).max() if False else 'n/a (logit space)')
# deletion helpers
def del_curve(idxs, Xsub, Asub, ps, k=5, mode='abs', seed=0, nrep=20):
    rng=np.random.default_rng(seed)
    order=np.argsort(-np.abs(Asub),axis=1) if mode=='abs' else np.argsort(-Asub,axis=1)
    top=order[:,:k]
    # bottom = most negative attrs? paper "least attributed" -> smallest |a|
    order_abs=np.argsort(np.abs(Asub),axis=1); bot=order_abs[:,:k]
    def apply(sel):
        Xd=Xsub.copy(); rows=np.arange(len(Xsub))[:,None]
        Xd[rows,sel]=mu[sel]
        return p_new(Xd)
    pt=apply(top); dt=ps-pt
    pb_all=[]; pb_b=[]
    for r in range(nrep):
        rs=np.stack([rng.choice(Xsub.shape[1],k,replace=False) for _ in range(len(Xsub))])
        pb_all.append(ps-apply(rs))
    pbot=ps-apply(bot)
    return dt, np.mean(pb_all,0), pbot
def p_new(Xd): return m.predict(Xd)

def report(name, idxs):
    Xs=Xte[idxs]; As=A[idxs]; ps=p[idxs]; ys=yte[idxs]
    print(f"\n== {name}: n={len(idxs)} illicit={int((ys==1).sum())} mean p={ps.mean():.4f} (illicit {ps[ys==1].mean() if (ys==1).any() else float('nan'):.4f}, licit {ps[ys==0].mean() if (ys==0).any() else float('nan'):.4f})")
    for k in [5,10,20]:
        dt, dr, db = del_curve(idxs,Xs,As,ps,k=k)
        print(f"k={k} top drop={dt.mean():.4f} random={dr.mean():.4f} bottom={db.mean():.4f}  top on illicit={dt[ys==1].mean():.4f} top on licit={dt[ys==0].mean():.4f}")
        print("   frac top>0:",round((dt>0).mean(),3),"frac top>rand:",round((dt>dr).mean(),3))

rng=np.random.default_rng(42)
ill=np.where(yte==1)[0]; lic=np.where(yte==0)[0]
sid=np.concatenate([rng.choice(ill,130,replace=False), rng.choice(lic,1870,replace=False)])
report('all test (16670)', np.arange(len(yte)))
report('illicit only (1083)', ill)
report('stratified 2000 (130 ill / 1870 lic)', sid)
report('illicit only, stratified sample subset (130)', np.intersect1d(sid,ill))
report('balanced 130/130', np.concatenate([rng.choice(ill,130,replace=False), rng.choice(lic,130,replace=False)]))
# signed ranking for illicit-only
def signed_report(idxs,k=5):
    Xs=Xte[idxs]; As=A[idxs]; ps=p[idxs]; ys=yte[idxs]
    order=np.argsort(-As,axis=1)[:,:k]; rows=np.arange(len(Xs))[:,None]
    Xd=Xs.copy(); Xd[rows,order]=mu[order]; dt=ps-p_new(Xd)

    print('signed top-pos drop', round(dt.mean(),4), ' frac>0', round((dt>0).mean(),3))
signed_report(ill); signed_report(sid); signed_report(np.arange(len(yte)))
