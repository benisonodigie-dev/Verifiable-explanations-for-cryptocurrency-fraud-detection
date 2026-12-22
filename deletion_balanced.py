import numpy as np, lightgbm as lgb
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']
m=lgb.Booster(model_file=B+'/cache/lgbm_model.txt')
te=(ts>=35)&(y>=0); Xte=X[te]; yte=y[te]
A=np.load(B+'/cache/lgbm_shap_test.npy')[:,:165]
p=m.predict(Xte); mu=X[(ts<=29)&(y>=0)].mean(0)
ill=np.where(yte==1)[0]; lic=np.where(yte==0)[0]

def run(sample, label, klist=(5,10,20), nrep=50, seed=0):
    Xs=Xte[sample]; As=A[sample]; ps=p[sample]
    order_abs=np.argsort(-np.abs(As),axis=1)
    order_bot=np.argsort(np.abs(As),axis=1)
    rng=np.random.default_rng(seed)
    out={}
    for k in klist:
        top=order_abs[:,:k]; bot=order_bot[:,:k]
        rows=np.arange(len(Xs))[:,None]
        Xd=Xs.copy(); Xd[rows,top]=mu[top]; dtop=(ps-m.predict(Xd)).mean()
        Xd=Xs.copy(); Xd[rows,bot]=mu[bot]; dbot=(ps-m.predict(Xd)).mean()
        drs=[]
        for r in range(nrep):
            rs=np.stack([rng.choice(Xs.shape[1],k,replace=False) for _ in range(len(Xs))])
            Xd=Xs.copy(); Xd[rows,rs]=mu[rs]; drs.append((ps-m.predict(Xd)).mean())
        out[k]=(dtop,float(np.mean(drs)),dbot)
        print(f"{label} k={k}: top={dtop:.4f} random={np.mean(drs):.4f} bottom={dbot:.5f}")
    return out

rng=np.random.default_rng(7)
for rep in range(12):
    s=np.concatenate([rng.choice(ill,1000,replace=False), rng.choice(lic,1000,replace=False)])
    o=run(s,f'bal1000 rep{rep}', nrep=20, seed=rep)
    print('   mean p', p[s].mean().round(4))
