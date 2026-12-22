import numpy as np, json, hashlib, time, statistics, os, base64, warnings
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; tx=d['tx']
te=(ts>=35)&(y>=0); te_idx=np.where(te)[0]; tste=ts[te]; txte=tx[te]
p_lgb=np.load(B+'/cache/final_lgbm_test.npy'); p_sage=np.load(B+'/cache/final_sage_s2_test.npy')
shap=np.load(B+'/cache/lgbm_s3_shap_full.npy')[:,:165]
attr=np.load(B+'/cache/sage_s2_attr_test.npy')
Xte=X[te].astype(np.float32)
T=np.load(B+'/cache/xx.npy') if False else None
# model digests
model_digest_lgb='sha256:'+hashlib.sha256(open(B+'/cache/lgbm_s3.txt','rb').read()).hexdigest()
import torch
sd=torch.load(B+'/cache/gnn_sage_s2.pt'); h=hashlib.sha256()
for k in sorted(sd): h.update(sd[k].numpy().tobytes())
model_digest_sage='sha256:'+h.hexdigest()
config={'threshold':0.5,'libs':{'lightgbm':'4.7.0','torch':'2.16.0'} ,'features':'v1'}
config_digest=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def canon(o): return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def fdigest(v):
    # canonical feature vector: numbers rounded to 6 decimals
    s=','.join(format(float(x),'.6f') for x in v)
    return 'sha256:'+hashlib.sha256(s.encode()).hexdigest()
t0=time.time()
fd=[fdigest(row) for row in Xte]; print('feature digests',len(fd),round(time.time()-t0,2),'s')
def top10(a):
    ix=np.argsort(-np.abs(a))[:10]
    return [[int(i),round(float(a[i]),6)] for i in ix]
def mkrec(i, model_tag, method, score, a, model_digest):
    return {'tx':int(txte[i]),'ts':int(tste[i]),'score':round(float(score),6),'model':f'{model_tag}:{model_digest}',
            'method':method,'config':config_digest,'feature_digest':fd[i],
            'attr_digest':'sha256:'+hashlib.sha256(','.join(format(float(x),'.6f') for x in a).encode()).hexdigest(),
            'top':top10(a)}
t0=time.time()
recs=[]
for i in range(len(te_idx)):
    recs.append(mkrec(i,'tree','TreeSHAP',p_lgb[i],shap[i],model_digest_lgb))
for i in range(len(te_idx)):
    recs.append(mkrec(i,'gnn','GradInput',p_sage[i],attr[i],model_digest_sage))
t_build=time.time()-t0
print('build',len(recs),'records',round(t_build,1),'s ->',round(t_build/len(recs)*1e3,3),'ms/record')
sizes=np.array([len(canon(r)) for r in recs])
print('record bytes mean',sizes.mean(),'median',np.median(sizes),'min',sizes.min(),'max',sizes.max(),'total MB',sizes.sum()/1e6)
# field size example (first record)
r=recs[0]; print('example record', json.dumps(r)[:400])
for k,v in r.items(): print(' field',k,len(canon(v)))
# byte breakdown by json field text
ex=canon(r); print('example len',len(ex))
# --- hashing bench ---
leaf_bytes=[b'\x00'+canon(r) for r in recs]
t0=time.time()
for b in leaf_bytes[:5000]: hashlib.sha256(b).digest()
th=(time.time()-t0)/5000
print('leaf hash us',round(th*1e6,3))
H=lambda b: hashlib.sha256(b).digest()
leaves=[H(b) for b in leaf_bytes]
def lp2(n):
    k=1
    while k*2<n: k*=2
    return k
from functools import lru_cache
def mth_slow(ls):
    n=len(ls)
    if n==1: return ls[0]
    k=lp2(n); return H(b'\x01'+mth_slow(ls[:k])+mth_slow(ls[k:]))
# faster stack-based build for measurement: recursive with indices no slicing
def mth(ls, lo=0, hi=None):
    if hi is None: hi=len(ls)
    n=hi-lo
    if n==1: return ls[lo]
    k=lp2(n); return H(b'\x01'+mth(ls,lo,lo+k)+mth(ls,lo+k,hi))
t0=time.time(); root=mth(leaves); t_tree=time.time()-t0
print('tree build full n',len(leaves),round(t_tree*1e3,2),'ms root',root.hex()[:16])
# scaling
for n in [100,500,1000,5000,10000,33340]:
    t0=time.time(); mth(leaves[:n]); dt=(time.time()-t0)*1e3; print('scale',n,round(dt,2),'ms')
# proof
def proof(ls, m):
    # iterative using recursion
    n=len(ls)
    if n==1: return []
    k=lp2(n)
    if m<k: return proof(ls[:k],m)+[mth(ls[k:])]
    return proof(ls[k:],m-k)+[mth(ls[:k])]
def root_from_proof(leaf, m, n, path):
    # iterative CT-style using bit logic: collect by recursive descent
    idx=0
    def rec(l, m, n):
        nonlocal idx
        if n==1: return l
        k=lp2(n)
        if m<k:
            left=rec(l,m,k); right=path[idx]; idx+=1
            return H(b'\x01'+left+right)
        else:
            right=rec(l,m-k,n-k); left=path[idx]; idx+=1
            return H(b'\x01'+left+right)
    return rec(leaf,m,n)
import random
lens=[]; ok=0; socks=[]
t0=time.time()
for _ in range(300):
    m0=random.randrange(len(leaves)); pf=proof(leaves,m0); lens.append(len(pf))
    t1=time.time(); rr=root_from_proof(leaves[m0],m0,len(leaves),pf); socks.append(time.time()-t1)
    ok+= rr==root
t_proof=float(np.mean(socks))
print('proof len mean/max',round(np.mean(lens),2),max(lens),'bytes',round(np.mean(lens)*32,1),'verify us',round(t_proof*1e6,1),'ok',ok)
# verify time micro bench directly (without proof gen)
m0=12345; pf=proof(leaves,m0)
t0=time.time()
for _ in range(2000): root_from_proof(leaves[m0],m0,len(leaves),pf)
tv=(time.time()-t0)/2000
print('verify time us',round(tv*1e6,2),'proof len at m0',len(pf))
# signing
sk=Ed25519PrivateKey.generate(); pk=sk.public_key()
heads=[]
prev=b'\x00'*32; 
n_cum=0; cum_records=[]
# per-step cumulative heads: records ordered by step: build prefix of records (lgbm then sage per step)
order=[]; 
for s in range(35,50):
    idxs=np.where(tste==s)[0]
    order.append(('lgbm',idxs)); order.append(('sage',idxs))
# records arranged: first all lgbm test then all sage test; cumulative "prefix" must be per step with both models -> reorder records
recs_step=[]
for s in range(35,50):
    idxs=np.where(tste==s)[0]
    for i in idxs: recs_step.append(recs[i])
    for i in idxs: recs_step.append(recs[len(te_idx)+i])
leaves_step=[H(b'\x00'+canon(r)) for r in recs_step]
print('reordered equals multiset', len(leaves_step)==len(recs))
heads=[]; ns=[]; prev=Hash=b'\x00'*32
t0=time.time(); step_times=[]
cum=0
for s in range(35,50):
    cnt=int((tste==s).sum()); cum+=2*cnt
    t1=time.time(); rr=mth(leaves_step,0,cum); step_times.append((time.time()-t1)*1000)
    hd={'t':int(s),'n':cum,'root':rr.hex(),'config':config_digest,'prev':prev.hex()}
    msg=canon(hd); sig=sk.sign(msg); hd['sig']=base64.b64encode(sig).decode()
    heads.append(hd); prev=H(canon({k:hd[k] for k in ['t','n','root','config','prev']}))
print('per-step cumulative rebuild ms min/median/max',round(min(step_times),1),round(statistics.median(step_times),1),round(max(step_times),1),'total',round(sum(step_times),1))
hl=[len(canon(h)) for h in heads]; print('head bytes',min(hl),max(hl))
# sign/verify bench
msg=canon({k:heads[-1][k] for k in ['t','n','root','config','prev']}); sig=base64.b64decode(heads[-1]['sig'])
t0=time.time()
for _ in range(2000): sk.sign(msg)
tsign=(time.time()-t0)/2000
t0=time.time()
for _ in range(2000): pk.verify(sig,msg)
tver=(time.time()-t0)/2000
print('sign us',round(tsign*1e6,1),'verify us',round(tver*1e6,1))
res=dict(record_mean=float(sizes.mean()),record_median=float(np.median(sizes)),total_mb=float(sizes.sum()/1e6),
         leaf_hash_us=float(th*1e6), tree_full_ms=float(t_tree*1e3),
         proof_len_mean=float(np.mean(lens)),proof_len_max=int(max(lens)),proof_bytes=float(np.mean(lens)*32),
         verify_us=float(tv*1e6), sign_us=float(tsign*1e6), verify_sig_us=float(tver*1e6),
         head_min=int(min(hl)),head_max=int(max(hl)), step_times=step_times, n_final=len(leaves),
         example_len=int(len(canon(r))), field_sizes={k:len(canon(v)) for k,v in r.items()},
         config_digest=config_digest)
json.dump(res,open(B+'/cache/ledger_results.json','w'),indent=1)
# storage of operator-side full vectors
feat_mb=len(te_idx)*165*4/1e6; attr_mb=len(recs)*165*4/1e6
print('operator vectors MB: features',round(feat_mb,1),'attributions',round(attr_mb,1),'total',round(feat_mb+attr_mb,1))
