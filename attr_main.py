import numpy as np, json, lightgbm as lgb, torch
from scipy.stats import spearmanr
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; N=len(X)
te=(ts>=35)&(y>=0); te_idx=np.where(te)[0]; Xte=X[te]; yte=y[te]
S=np.load(B+'/cache/sample2000_local.npy'); Bal=np.load(B+'/cache/sample2000_bal.npy')
mu=X[(ts<=29)&(y>=0)].mean(0).astype(np.float32)
m=lgb.Booster(model_file=B+'/cache/lgbm_s3.txt')
p_base_lgb=lgb_pred=m.predict(Xte[Bal]); print('LGB base p bal mean',p_base_lgb.mean(),'ill',p_base_lgb[yte[Bal]==1].mean(),'lic',p_base_lgb[yte[Bal]==0].mean())
res={}

def boot_ci(v, n=1000, seed=0):
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(v),(n,len(v)))
    return np.percentile(v[idx].mean(1),[2.5,97.5])

def jacc(a,b):
    sa=set(a); sb=set(b); return len(sa&sb)/len(sa|sb)

# ---------- 1. stability ----------
def stability(shaps, names):
    nseed=len(shaps); gimp=[np.abs(s).mean(0) for s in shaps]
    sp=[]; top=[]; jac=[]; changes=[]; pairlist=[]
    for i in range(nseed):
        for j in range(i+1,nseed):
            sp.append(spearmanr(gimp[i],gimp[j]).statistic)
            t10_i=set(np.argsort(-gimp[i])[:10]); t10_j=set(np.argsort(-gimp[j])[:10])
            top.append(len(t10_i&t10_j)/10)
            A=shaps[i]; Bs=shaps[j]
            oa=np.argsort(-np.abs(A),axis=1)[:,:5]; ob=np.argsort(-np.abs(Bs),axis=1)[:,:5]
            inter=np.array([len(set(a)&set(b)) for a,b in zip(oa,ob)])
            jj=inter/(10-inter); jac.append(jj.mean())
            changes.append(np.array([(inter==5).mean(),(inter==4).mean(),(inter<=3).mean()]))
    changes=np.mean(changes,0)
    print(f'[{names}] pairs={len(sp)} global Spearman mean {np.mean(sp):.3f} min {np.min(sp):.3f} | top10 overlap {np.mean(top):.3f} | Jaccard {np.mean(jac):.3f} | identical {changes[0]*100:.1f}% one-change {changes[1]*100:.1f}% 2+ {changes[2]*100:.1f}%')
    return dict(spearman_mean=float(np.mean(sp)), spearman_min=float(np.min(sp)), top10=float(np.mean(top)),
                jaccard=float(np.mean(jac)), ident=float(changes[0]), one=float(changes[1]), two=float(changes[2]))
lgb_shaps=[np.load(B+f'/cache/lgbm_s{s}_shap2000.npy') for s in range(8)]
res['stab_lgbm']=stability(lgb_shaps,'LightGBM')
sage_attr=[np.load(B+f'/cache/sage_s{s}_attr_test.npy')[S] for s in [0,1,2,3]]
res['stab_sage']=stability(sage_attr,'GraphSAGE')

# ---------- 2. deletion: LightGBM (balanced sample) ----------
def del_lgb(attr_rows, sign_mode):
    out={}
    rows=np.arange(len(Bal))[:,None]
    for k in [5,10,20]:
        if sign_mode=='signed':
            top=np.argsort(-attr_rows,axis=1)[:,:k]     # most positive contribution
            bot=np.argsort(attr_rows,axis=1)[:,:k]      # most negative contribution
        else:
            top=np.argsort(-np.abs(attr_rows),axis=1)[:,:k]
            bot=np.argsort(np.abs(attr_rows),axis=1)[:,:k]
        Xd=Xte[Bal].copy(); Xd[rows,top]=mu[top]; dtop=p_base_lgb-m.predict(Xd)
        Xd=Xte[Bal].copy(); Xd[rows,bot]=mu[bot]; dbot=p_base_lgb-m.predict(Xd)
        rng=np.random.default_rng(10+k); drs=[]
        for _ in range(20):
            rs=np.stack([rng.choice(165,k,replace=False) for _ in range(len(Bal))])
            Xd=Xte[Bal].copy(); Xd[rows,rs]=mu[rs]; drs.append(p_base_lgb-m.predict(Xd))
        dr=np.mean(drs,0)
        out[k]=dict(top=float(dtop.mean()), top_ci=boot_ci(dtop).tolist(), bot=float(dbot.mean()), bot_ci=boot_ci(dbot).tolist(),
                    rnd=float(dr.mean()), rnd_ci=boot_ci(dr).tolist(), pos=float((dtop>0).mean()),
                    top_gt_rnd=float((dtop>dr).mean()))
        print(f'LGB [{sign_mode}] k={k} top {dtop.mean():.4f} [{out[k]["top_ci"][0]:.3f},{out[k]["top_ci"][1]:.3f}] bot {dbot.mean():.4f} rnd {dr.mean():.4f} pos {out[k]["pos"]:.3f} top>rnd {out[k]["top_gt_rnd"]:.3f}')
    return out
shap_bal=np.load(B+'/cache/lgbm_s3_shap_bal.npy')[:,:165]
res['del_lgb_signed']=del_lgb(shap_bal,'signed')
res['del_lgb_abs']=del_lgb(shap_bal,'abs')

# ---------- 3. deletion: GraphSAGE (balanced sample), local exact formula ----------
sd=torch.load(B+'/cache/gnn_sage_s2.pt')
W1=sd['l1.weight'].numpy().astype(np.float32); b1=sd['l1.bias'].numpy().astype(np.float32)
w2=sd['l2.weight'].numpy().ravel().astype(np.float32); b2=float(sd['l2.bias'].numpy().ravel()[0])
s=np.concatenate([d['src'],np.arange(N)]); t=np.concatenate([d['dst'],np.arange(N)])
import scipy.sparse as sp
Adj=sp.csr_matrix((np.ones(len(s),dtype=np.float32),(s,t)),shape=(N,N))
diag=1.0/np.maximum(np.asarray(Adj.sum(1)).ravel(),1e-12).astype(np.float32)
Z=np.load(B+'/cache/sage_s2_Z.npy'); logit=np.load(B+'/cache/sage_s2_logit.npy')
idx_all=np.where(te)[0]; bal_nodes=idx_all[Bal]
def sage_p(delta_x, nodes):
    # delta_x: (n,F) change applied to node's own features
    dz=diag[nodes][:,None]*(delta_x@W1.T)
    hi=np.maximum(Z[nodes],0); hp=np.maximum(Z[nodes]+dz,0)
    dl=diag[nodes]*((hp-hi)@w2)
    return 1/(1+np.exp(-(logit[nodes]+dl)))
sage_base=sage_p(np.zeros((len(bal_nodes),165),np.float32), bal_nodes)
print('SAGE base p bal',sage_base.mean(),'ill',sage_base[yte[Bal]==1].mean(),'lic',sage_base[yte[Bal]==0].mean())
attr_bal=np.load(B+'/cache/sage_s2_attr_test.npy')[Bal]
def del_sage(attr_rows, sign_mode):
    out={}
    Xb=Xte[Bal]
    for k in [5,10,20]:
        if sign_mode=='signed':
            top=np.argsort(-attr_rows,axis=1)[:,:k]; bot=np.argsort(attr_rows,axis=1)[:,:k]
        else:
            top=np.argsort(-np.abs(attr_rows),axis=1)[:,:k]; bot=np.argsort(np.abs(attr_rows),axis=1)[:,:k]
        def drop_for(sel):
            dx=np.zeros_like(Xb); rows=np.arange(len(Xb))[:,None]; dx[rows,sel]=mu[sel]-Xb[rows,sel]
            return sage_base - sage_p(dx,bal_nodes)
        dtop=drop_for(top); dbot=drop_for(bot)
        rng=np.random.default_rng(30+k); drs=[]
        for _ in range(20):
            rs=np.stack([rng.choice(165,k,replace=False) for _ in range(len(Xb))]); drs.append(drop_for(rs))
        dr=np.mean(drs,0)
        out[k]=dict(top=float(dtop.mean()), top_ci=boot_ci(dtop).tolist(), bot=float(dbot.mean()), bot_ci=boot_ci(dbot).tolist(),
                    rnd=float(dr.mean()), rnd_ci=boot_ci(dr).tolist(), pos=float((dtop>0).mean()), top_gt_rnd=float((dtop>dr).mean()))
        print(f'SAGE [{sign_mode}] k={k} top {dtop.mean():.4f} [{out[k]["top_ci"][0]:.3f},{out[k]["top_ci"][1]:.3f}] bot {dbot.mean():.4f} rnd {dr.mean():.4f} pos {out[k]["pos"]:.3f} top>rnd {out[k]["top_gt_rnd"]:.3f}')
    return out
res['del_sage_signed']=del_sage(attr_bal,'signed')
res['del_sage_abs']=del_sage(attr_bal,'abs')
json.dump(res,open(B+'/cache/attr_results_part1.json','w'),indent=1)
print('saved part1')
