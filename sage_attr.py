import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, scipy.sparse as sp, json, time
from sklearn.metrics import average_precision_score as aps
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; src=d['src']; dst=d['dst']; N=len(X)
s=np.concatenate([src,np.arange(N)]); t=np.concatenate([dst,np.arange(N)])
A=sp.csr_matrix((np.ones(len(s),dtype=np.float32),(s,t)),shape=(N,N))
deg=np.asarray(A.sum(1)).ravel(); diag=1.0/np.maximum(deg,1e-12)
A=sp.diags(diag).dot(A).tocsr()
te=(ts>=35)&(y>=0); te_idx=np.where(te)[0]
print('test',len(te_idx))

def load_params(seed):
    sd=torch.load(B+f'/cache/gnn_sage_s{seed}.pt')
    W1=sd['l1.weight'].numpy().astype(np.float32); b1=sd['l1.bias'].numpy().astype(np.float32)
    w2=sd['l2.weight'].numpy().ravel().astype(np.float32); b2=float(sd['l2.bias'].numpy().ravel()[0])
    return W1,b1,w2,b2

def compute_attr(seed):
    W1,b1,w2,b2=load_params(seed)
    Z=A.dot(X.dot(W1.T))+b1
    active=(Z>0).astype(np.float32)
    U=(active*w2[None,:]).dot(W1)
    G=(diag.astype(np.float32)**2)[:,None]*U   # M is diagonal: A_ii^2
    attr=G*X
    return attr, G, Z, W1,b1,w2,b2

allattr={}
for seed in [0,1,2,3]:
    attr,G,Z,W1,b1,w2,b2=compute_attr(seed)
    np.save(B+f'/cache/sage_s{seed}_attr_test.npy', attr[te_idx].astype(np.float32))
    np.save(B+f'/cache/sage_s{seed}_G_test.npy', G[te_idx].astype(np.float32))
    if seed==2:
        np.save(B+'/cache/sage_s2_Z.npy', Z.astype(np.float32))
        np.save(B+'/cache/sage_s2_logit.npy', (A.dot(np.maximum(Z,0)).dot(w2)+b2).astype(np.float32))
    p=torch.sigmoid(torch.tensor(A.dot(np.maximum(Z,0)).dot(w2)+b2)).numpy()
    print(seed,'test AP check',round(aps(y[te],p[te]),4),flush=True)
# global importance on test (labeled)
g_imp={}
for seed in [0,1,2,3]:
    a=np.load(B+f'/cache/sage_s{seed}_attr_test.npy'); g_imp[seed]=np.abs(a).mean(0)
json.dump({str(k):v.tolist() for k,v in g_imp.items()}, open(B+'/cache/sage_global_imp.json','w'))
print('top10 seed2:', np.argsort(-g_imp[2])[:12].tolist(), 'top10 share', round(float(np.sort(g_imp[2])[::-1][:10].sum()/g_imp[2].sum()),3))
np.save(B+'/cache/sage_global_imp_s2.npy', g_imp[2])
