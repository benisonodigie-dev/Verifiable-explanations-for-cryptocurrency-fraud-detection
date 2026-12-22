import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; src=d['src']; dst=d['dst']; N=len(X)
s=np.concatenate([src,np.arange(N)]); t=np.concatenate([dst,np.arange(N)])
idx=torch.tensor(np.stack([s,t]),dtype=torch.long)
A=torch.sparse_coo_tensor(idx,torch.ones(idx.shape[1]),size=(N,N)).coalesce()
ind=A.indices(); val=A.values(); deg=torch.zeros(N).scatter_add_(0,ind[0],val); di=deg.pow(-1.0); di[torch.isinf(di)]=0
A=torch.sparse_coo_tensor(ind,di[ind[0]]*val,size=(N,N)).coalesce()
class G(nn.Module):
    def __init__(self):
        super().__init__(); self.l1=nn.Linear(X.shape[1],64); self.l2=nn.Linear(64,1); self.drop=nn.Dropout(0.3)
    def forward(self,A,X):
        h=torch.sparse.mm(A,X); h=F.relu(self.l1(h)); h=self.drop(h)
        h=torch.sparse.mm(A,h); return self.l2(h).squeeze(1)
torch.manual_seed(0); Xt=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
tr=torch.tensor((ts<=29)&(y>=0))
model=G(); opt=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=5e-4); lf=nn.BCEWithLogitsLoss()
# quick train 5 epochs
for ep in range(5):
    opt.zero_grad(); out=model(A,Xt); l=lf(out[tr],yt[tr]); l.backward(); opt.step()
model.eval()
Xg=Xt.clone().requires_grad_(True)
t0=time.time(); out=model(A,Xg); print('fwd',round(time.time()-t0,3),'s')
nodes=np.where((ts>=35)&(y>=0))[0][:10]
t0=time.time()
for i in nodes:
    g,=torch.autograd.grad(out[i], Xg, retain_graph=True)
    gi=g[i].detach().numpy()
print('10 per-node grads full graph:',round(time.time()-t0,3),'s -> per node',round((time.time()-t0)/10,3))
# local subgraph approach: 2-hop in-neighborhood of i
from collections import defaultdict
rows=ind[0].numpy(); cols=ind[1].numpy()  # A[rows,cols]: rows = dest? we built idx [s,t] with A[s,t]=1
# in-neighbors of i: nodes u with A[u,i]=1 -> cols==i
import scipy.sparse as sp
As=sp.csr_matrix((np.ones(len(s)),(s,t)),shape=(N,N))
t0=time.time()
for i in nodes[:5]:
    hop1=As.indices[As.indptr[i]:As.indptr[i+1]]  # out-neighbors (A[i,j])
    # for gradient of y_i wrt x_i, need nodes j that influence y_i: j in out-neighbors of i (since A[i,j]) and further...
    mem=set([i]); front=np.array([i])
    for _ in range(2):
        nxt=set()
        for u in front: nxt.update(As.indices[As.indptr[u]:As.indptr[u+1]].tolist())
        nxt=nxt-mem; mem.update(nxt); front=np.array(list(nxt))
print('local subgraph sizes', [len(mem) for _ in [0]])
