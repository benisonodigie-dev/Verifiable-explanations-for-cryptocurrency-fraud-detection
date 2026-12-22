import numpy as np, json, lightgbm as lgb, torch, scipy.sparse as sp
from scipy.stats import spearmanr
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; N=len(X)
te=(ts>=35)&(y>=0); te_idx=np.where(te)[0]; Xte=X[te]; yte=y[te]
S=np.load(B+'/cache/sample2000_local.npy'); mu=X[(ts<=29)&(y>=0)].mean(0).astype(np.float32)
shap=np.load(B+'/cache/lgbm_s3_shap2000.npy')[:,:165]      # S rows
grad=np.load(B+'/cache/sage_s2_attr_test.npy')[S]           # S rows
print('shapes',shap.shape,grad.shape)
# 1. per-node spearman + top5 jaccard
rhos=[]; jac=[]
for i in range(len(S)):
    r=spearmanr(shap[i],grad[i]).statistic
    if np.isfinite(r): rhos.append(r)
    a=set(np.argsort(-np.abs(shap[i]))[:5]); b=set(np.argsort(-np.abs(grad[i]))[:5])
    jac.append(len(a&b)/len(a|b))
rhos=np.array(rhos); jac=np.array(jac)
res=dict(pair_spearman_mean=float(rhos.mean()), pair_spearman_median=float(np.median(rhos)), pair_positive_share=float((rhos>0).mean()),
         pair_jaccard_mean=float(jac.mean()), pair_jaccard_median=float(np.median(jac)))
print('TreeSHAP vs grad: mean rho',round(rhos.mean(),3),'median',round(np.median(rhos),3),'pos',round((rhos>0).mean(),3),'jaccard',round(jac.mean(),3))
# global
gs=np.abs(shap).mean(0); gg=np.abs(grad).mean(0)
res['global_spearman']=float(spearmanr(gs,gg).statistic)
res['global_top10_overlap']=float(len(set(np.argsort(-gs)[:10])&set(np.argsort(-gg)[:10]))/10)
print('global spearman',round(res['global_spearman'],3),'top10 overlap',res['global_top10_overlap'])
# 2. single-feature deletion attribution, both models, same sample S
m=lgb.Booster(model_file=B+'/cache/lgbm_s3.txt')
Xb=Xte[S]; pbase=m.predict(Xb)
D_lgb=np.zeros((len(S),165),dtype=np.float32)
for c0 in range(0,len(S),40):
    c1=min(c0+40,len(S)); n=c1-c0; base=Xb[c0:c1]
    Xrep=np.tile(base,(165,1)); 
    for f in range(165): Xrep[f*n:(f+1)*n, f]=mu[f]
    pp=m.predict(Xrep).reshape(165,n).T
    D_lgb[c0:c1]=(pbase[c0:c1][:,None]-pp)
print('lgb deletion matrix done',D_lgb.shape)
# SAGE single-feature deletion via local formula
sd=torch.load(B+'/cache/gnn_sage_s2.pt')
W1=sd['l1.weight'].numpy().astype(np.float32); w2=sd['l2.weight'].numpy().ravel().astype(np.float32)
s=np.concatenate([d['src'],np.arange(N)]); t=np.concatenate([d['dst'],np.arange(N)])
Adj=sp.csr_matrix((np.ones(len(s),dtype=np.float32),(s,t)),shape=(N,N))
diag=(1.0/np.maximum(np.asarray(Adj.sum(1)).ravel(),1e-12)).astype(np.float32)
Z=np.load(B+'/cache/sage_s2_Z.npy'); logit=np.load(B+'/cache/sage_s2_logit.npy')
nodes=te_idx[S]
D_sage=np.zeros((len(S),165),dtype=np.float32)
for k,i in enumerate(nodes):
    dxi=(mu-X[i])                      # (165,)
    dz=diag[i]*(dxi[:,None]*W1.T)  # (165,64): rows=features
    zi=Z[i]; hi=np.maximum(zi,0)
    hp=np.maximum(zi[None,:]+dz,0)
    dl=diag[i]*((hp-hi[None,:])@w2)
    p=1/(1+np.exp(-(logit[i]+dl)))
    D_sage[k]=1/(1+np.exp(-logit[i]))-p
print('sage deletion matrix done',D_sage.shape)
np.save(B+'/cache/D_lgb_single.npy',D_lgb); np.save(B+'/cache/D_sage_single.npy',D_sage)
# agreement of deletion attributions
rhos2=[]; jac2=[]; ties=0
for i in range(len(S)):
    r=spearmanr(D_lgb[i],D_sage[i]).statistic
    if np.isfinite(r): rhos2.append(r)
    else: ties+=1
    a=set(np.argsort(-np.abs(D_lgb[i]))[:5]); b=set(np.argsort(-np.abs(D_sage[i]))[:5])
    jac2.append(len(a&b)/len(a|b))
rhos2=np.array(rhos2); jac2=np.array(jac2)
res['deletion_same_method']=dict(spearman_mean=float(rhos2.mean()), spearman_median=float(np.median(rhos2)),
    positive_share=float((rhos2>0).mean()), jaccard_mean=float(jac2.mean()), jaccard_median=float(np.median(jac2)), ties=int(ties))
print('SAME-METHOD (single-feature deletion) agreement: mean rho',round(rhos2.mean(),3),'median',round(np.median(rhos2),3),'pos',round((rhos2>0).mean(),3),'jaccard',round(jac2.mean(),3))
# global same-method
gd_l=np.abs(D_lgb).mean(0); gd_s=np.abs(D_sage).mean(0)
res['deletion_global_spearman']=float(spearmanr(gd_l,gd_s).statistic)
res['deletion_global_top10_overlap']=float(len(set(np.argsort(-gd_l)[:10])&set(np.argsort(-gd_s)[:10]))/10)
print('global same-method spearman',round(res['deletion_global_spearman'],3),'top10',res['deletion_global_top10_overlap'])
# sanity: TreeSHAP vs LGB deletion, gradient vs SAGE deletion
r1=np.array([spearmanr(shap[i],D_lgb[i]).statistic for i in range(0,2000,4)]); r2=np.array([spearmanr(grad[i],D_sage[i]).statistic for i in range(0,2000,4)])
print('sanity TreeSHAP vs lgb-deletion',round(float(np.nanmean(r1)),3),' grad vs sage-deletion',round(float(np.nanmean(r2)),3))
res['sanity_shap_lgbdel']=float(np.nanmean(r1)); res['sanity_grad_sagedel']=float(np.nanmean(r2))
json.dump(res,open(B+'/cache/agreement_results.json','w'),indent=1)
print('saved')
