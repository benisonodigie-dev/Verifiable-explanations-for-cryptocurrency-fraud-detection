import numpy as np, torch, torch.nn.functional as F, scipy.sparse as sp, json, time
torch.set_num_threads(4)
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro'
d=np.load(B+'/cache/data.npz'); X=d['X']; y=d['y']; ts=d['ts']; src=d['src']; dst=d['dst']; N=len(X)
te=(ts>=35)&(y>=0); te_idx=np.where(te)[0]; tste=ts[te]
s=np.concatenate([src,np.arange(N)]); t=np.concatenate([dst,np.arange(N)])
A=sp.csr_matrix((np.ones(len(s),dtype=np.float32),(s,t)),shape=(N,N))
deg=np.asarray(A.sum(1)).ravel(); A=sp.diags((1.0/np.maximum(deg,1e-12)).astype(np.float32)).dot(A).tocsr()
sd=torch.load(B+'/cache/gnn_sage_s2.pt')
W1=sd['l1.weight'].numpy().astype(np.float32); b1=sd['l1.bias'].numpy().astype(np.float32)
w2=sd['l2.weight'].numpy().ravel().astype(np.float32); b2=float(sd['l2.bias'].numpy().ravel()[0])
P_all=(X@W1.T).astype(np.float32)
b1_t=torch.tensor(b1); w2_t=torch.tensor(w2); b2_t=torch.tensor(b2,dtype=torch.float32)
# sample 60 illicit test nodes
rng=np.random.default_rng(123)
ill=np.where(yte_:=y[te]==1)[0]
S60=rng.choice(ill,60,replace=False)
print('60 sampled illicit nodes; global ids',len(S60))

def subgraph_local(gi):
    out=A.indices[A.indptr[gi]:A.indptr[gi+1]]
    S1=list(out)
    rows=[]; cols=[]; ws=[]
    for k in S1:
        js=A.indices[A.indptr[k]:A.indptr[k+1]]; ww=A.data[A.indptr[k]:A.indptr[k+1]]
        rows += [k]*len(js); cols += list(js); ws += list(ww)
    nodes=sorted(set(rows)|set(cols))
    mp={g:i for i,g in enumerate(nodes)}
    r=torch.tensor([mp[x] for x in rows]); c=torch.tensor([mp[x] for x in cols])
    w=torch.tensor(ws,dtype=torch.float32)
    locate_i=nodes.index(gi); rows_i=(r==locate_i)
    P=torch.tensor(P_all[nodes],dtype=torch.float32)
    return dict(P=P, r=r, c=c, w=w, rows_i=rows_i, n_edges=len(rows), n_nodes=len(nodes), S1=len(S1), gi=gi)

def y_of(bundle, mask):
    P,r,c,w,ri=bundle['P'],bundle['r'],bundle['c'],bundle['w'],bundle['rows_i']
    ww=w*mask
    Z=torch.zeros(P.shape[0],64); Z.index_add_(0,r,ww[:,None]*P[c]); Z=Z+b1_t
    H=torch.relu(Z); val=(H[c]@w2_t)
    return (ww*val)[ri].sum()+b2_t

def run_node(gi, lam=0.1, steps=120, seed=0, nrnd=20):
    bundle=subgraph_local(gi)
    torch.manual_seed(seed)
    logit=(torch.randn(bundle['n_edges'])*0.01).requires_grad_(True)
    opt=torch.optim.Adam([logit],lr=0.05)
    for st in range(steps):
        opt.zero_grad(); m=torch.sigmoid(logit); yy=y_of(bundle,m)
        loss=-torch.nn.functional.logsigmoid(yy)+lam*m.sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        m=torch.sigmoid(logit); sel=m>0.5
        p_base=torch.sigmoid(y_of(bundle,torch.ones_like(m))).item()
        p_sel=torch.sigmoid(y_of(bundle,(~sel).float())).item()
        drop=p_base-p_sel
        k=int(sel.sum())
        # random removal baseline
        rng2=np.random.default_rng(1000+gi)
        rd=[]
        for _ in range(nrnd):
            rm=torch.zeros_like(m); idx=rng2.choice(bundle['n_edges'],k,replace=False) if k>0 else []
            keep=torch.ones_like(m); keep[idx]=0
            rd.append(p_base-torch.sigmoid(y_of(bundle,keep)).item())
        return dict(gi=int(gi),edges=bundle['n_edges'],selected=k,frac=k/max(bundle['n_edges'],1),
                    drop=drop, rnd=float(np.mean(rd)), p_base=p_base, p_sel=p_sel)
if __name__=='__main__':
    # quick check base predictions match full model
    import scipy
    for gi_local in S60[:3]:
        gi=te_idx[gi_local]; b=subgraph_local(gi)
        with torch.no_grad(): yy=y_of(b,torch.ones(b['n_edges']))
        print('check node',gi,'local y',round(yy.item(),4),'full',round(float(np.load(B+'/cache/sage_s2_logit.npy')[gi]),4),'edges',b['n_edges'])
    t0=time.time(); r=run_node(te_idx[S60[0]],lam=0.1,steps=120,seed=0)
    print('one node',r,round(time.time()-t0,2),'s')
