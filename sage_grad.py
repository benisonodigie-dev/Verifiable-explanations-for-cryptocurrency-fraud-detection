import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, scipy.sparse as sp, time, json
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; src=d['src']; dst=d['dst']; N=len(X)
# adjacency: row-normalised (A + I), same as training
s=np.concatenate([src,np.arange(N)]); t=np.concatenate([dst,np.arange(N)])
A=sp.csr_matrix((np.ones(len(s),dtype=np.float32),(s,t)),shape=(N,N))
deg=np.asarray(A.sum(1)).ravel(); dinv=1.0/np.maximum(deg,1e-12)
A=sp.diags(dinv).dot(A).tocsr()
AT=A.T.tocsr()
M=A.multiply(AT).tocsr()   # elementwise product: mutual edges incl self-loops
print('A nnz',A.nnz,'M nnz',M.nnz)

class SageNet(nn.Module):
    def __init__(self):
        super().__init__(); self.l1=nn.Linear(X.shape[1],64); self.l2=nn.Linear(64,1); self.drop=nn.Dropout(0.3)
    def forward(self,A,X):
        h=torch.sparse.mm(A,X); h=F.relu(self.l1(h)); h=self.drop(h)
        h=torch.sparse.mm(A,h); return self.l2(h).squeeze(1)

def closed_form(seed):
    sd=torch.load(B+f'/cache/gnn_sage_s{seed}.pt')
    W1=sd['l1.weight'].numpy().astype(np.float32); b1=sd['l1.bias'].numpy().astype(np.float32)
    w2=sd['l2.weight'].numpy().ravel().astype(np.float32); b2=float(sd['l2.bias'].numpy().ravel()[0])
    Z=A.dot(X.dot(W1.T))+b1
    active=(Z>0).astype(np.float32)
    U=(active*w2[None,:]).dot(W1)          # N x F
    G=M.dot(U)                              # N x F
    return G, Z, W1, b1, w2, b2

if __name__=='__main__':
    G,Z,W1,b1,w2,b2=closed_form(2)
    print('G shape',G.shape,'nonzero frac', (G!=0).mean())
    # validate against autograd for a few nodes
    A_t=torch.sparse_coo_tensor(torch.tensor(np.stack([A.tocoo().row,A.tocoo().col])),torch.tensor(A.tocoo().data),
                                size=(N,N)).coalesce()
    pass
    from importlib import import_module
    m=SageNet(); m.load_state_dict(torch.load(B+'/cache/gnn_sage_s2.pt')); m.eval()
    Xt=torch.tensor(X,dtype=torch.float32,requires_grad=True)
    out=m(A_t,Xt)
    test_nodes=np.where((ts>=35)&(y>=0))[0][:8]
    errs=[]
    for i in test_nodes:
        g,=torch.autograd.grad(out[i],Xt,retain_graph=True)
        errs.append(np.abs(g[i].detach().numpy()-G[i]).max()/max(np.abs(G[i]).max(),1e-12))
    print('relative errors',np.round(errs,8))
    np.save(B+'/cache/sage_s2_G.npy',G.astype(np.float32))
