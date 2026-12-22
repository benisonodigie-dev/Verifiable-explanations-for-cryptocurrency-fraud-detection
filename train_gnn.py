import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, sys, json
from sklearn.metrics import average_precision_score as aps, roc_auc_score
torch.set_num_threads(4)
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; src=d['src']; dst=d['dst']
N=len(X)
def make_adj(kind):
    # add self loops
    s=np.concatenate([src,np.arange(N)]); t=np.concatenate([dst,np.arange(N)])
    idx=torch.tensor(np.stack([s,t]),dtype=torch.long)
    A=torch.sparse_coo_tensor(idx,torch.ones(idx.shape[1]),size=(N,N)).coalesce()
    ind=A.indices(); val=A.values()
    if kind=='gcn':
        deg=torch.zeros(N).scatter_add_(0,ind[0],val)
        dinv=deg.pow(-0.5); dinv[torch.isinf(dinv)]=0
        val=dinv[ind[0]]*val*dinv[ind[1]]
    elif kind=='sage':
        deg=torch.zeros(N).scatter_add_(0,ind[0],val); dinv=deg.pow(-1.0); dinv[torch.isinf(dinv)]=0
        val=dinv[ind[0]]*val
    return torch.sparse_coo_tensor(ind,val,size=(N,N)).coalesce()

class GNN(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        self.l1=nn.Linear(X.shape[1],64); self.l2=nn.Linear(64,1); self.drop=nn.Dropout(0.3)
    def forward(self,A,X):
        h=torch.sparse.mm(A,X); h=self.l1(h); h=F.relu(h); h=self.drop(h)
        h=torch.sparse.mm(A,h); return self.l2(h).squeeze(1)

def main(kind='sage', pos_weight=8.19, seed=0, epochs=300, patience=30, save=None):
    torch.manual_seed(seed); np.random.seed(seed)
    A=make_adj(kind); Xt=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    tr=torch.tensor((ts<=29)&(y>=0)); va=torch.tensor((ts>=30)&(ts<=34)&(y>=0)); te=torch.tensor((ts>=35)&(y>=0))
    model=GNN(kind); opt=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=5e-4)
    lossf=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    best=-1; bad=0; bstate=None; t0=time.time()
    for ep in range(1,epochs+1):
        model.train(); opt.zero_grad()
        out=model(A,Xt); loss=lossf(out[tr],yt[tr]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): p=torch.sigmoid(out[va]).numpy()
        ap=aps(y[va.numpy()],p)
        if ap>best: best=ap; bad=0; bstate={k:v.clone() for k,v in model.state_dict().items()}; bep=ep
        else: bad+=1
        if ep%10==0 or ep==1: print(f'ep{ep} loss {loss.item():.4f} valAP {ap:.4f} best {best:.4f}@{bep} t {time.time()-t0:.0f}s',flush=True)
        if bad>=patience: break
    model.load_state_dict(bstate); model.eval()
    with torch.no_grad():
        out=model(A,Xt); pt=torch.sigmoid(out[te]).numpy(); pv=torch.sigmoid(out[va]).numpy()
    yt_n=y[te.numpy()]; ts_t=ts[te.numpy()]
    print(f'RESULT {kind} seed{seed} pw{pos_weight} bestep {bep} valAP {aps(y[va.numpy()],pv):.4f} testAP {aps(yt_n,pt):.4f} AUC {roc_auc_score(yt_n,pt):.4f}')
    for nm,lo,hi in [('early',35,42),('late',43,49)]:
        m=(ts_t>=lo)&(ts_t<=hi); print(' ',nm,int(yt_n[m].sum()),round(aps(yt_n[m],pt[m]),4))
    if save:
        torch.save(model.state_dict(), B+f'/cache/gnn_{kind}_s{seed}.pt')
        np.save(B+f'/cache/gnn_{kind}_s{seed}_pred.npy',pt)
    return model

if __name__=='__main__':
    kind=sys.argv[1] if len(sys.argv)>1 else 'sage'
    pw=float(sys.argv[2]) if len(sys.argv)>2 else 8.19
    seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
    main(kind,pw,seed,save=True)
