import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, itertools
from sklearn.metrics import average_precision_score as aps
torch.set_num_threads(4)
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; src=d['src']; dst=d['dst']; N=len(X)
tr=torch.tensor((ts<=29)&(y>=0)); va=torch.tensor((ts>=30)&(ts<=34)&(y>=0)); te=torch.tensor((ts>=35)&(y>=0))

def make_adj(kind, selfloops=True, sym=False):
    s=src; t=dst
    if selfloops: s=np.concatenate([s,np.arange(N)]); t=np.concatenate([t,np.arange(N)])
    if sym: s2=np.concatenate([s,t]); t2=np.concatenate([t,s]); s,t=s2,t2
    idx=torch.tensor(np.stack([s,t]),dtype=torch.long)
    A=torch.sparse_coo_tensor(idx,torch.ones(idx.shape[1]),size=(N,N)).coalesce()
    ind=A.indices(); val=A.values()
    deg=torch.zeros(N).scatter_add_(0,ind[0],val)
    if kind=='sym':
        di=deg.pow(-0.5); di[torch.isinf(di)]=0; val=di[ind[0]]*val*di[ind[1]]
    else:
        di=deg.pow(-1.0); di[torch.isinf(di)]=0; val=di[ind[0]]*val
    return torch.sparse_coo_tensor(ind,val,size=(N,N)).coalesce()

class G(nn.Module):
    def __init__(self):
        super().__init__(); self.l1=nn.Linear(X.shape[1],64); self.l2=nn.Linear(64,1); self.drop=nn.Dropout(0.3)
    def forward(self,A,X):
        h=torch.sparse.mm(A,X); h=F.relu(self.l1(h)); h=self.drop(h)
        h=torch.sparse.mm(A,h); return self.l2(h).squeeze(1)

def run(tag, A, pw, seed=0, maxep=160):
    torch.manual_seed(seed)
    Xt=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    model=G(); opt=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=5e-4)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    best=-1; bad=0; bs=None; bep=0
    for ep in range(1,maxep+1):
        model.train(); opt.zero_grad(); out=model(A,Xt); loss=lossf(out[tr],yt[tr]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): pv=torch.sigmoid(out[va]).numpy(); ap=aps(y[va.numpy()],pv)
        if ap>best: best=ap; bad=0; bs={k:v.clone() for k,v in model.state_dict().items()}; bep=ep
        else: bad+=1
        if bad>=30: break
    model.load_state_dict(bs); model.eval()
    with torch.no_grad(): pt=torch.sigmoid(model(A,Xt)[te]).numpy()
    print(f'{tag}: ep{bep} val {best:.4f} test {aps(y[te.numpy()],pt):.4f}',flush=True)

for pw in [1.0, 3.0]:
    run(f'sage row pw{pw}', make_adj('row'), pw)
run('sage sym pw8.19', make_adj('sym'), 8.19)
run('sage row noself pw8.19', make_adj('row',selfloops=False), 8.19)
run('sage sym noself pw8.19', make_adj('sym',selfloops=False), 8.19)
