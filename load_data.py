import pandas as pd, numpy as np, time, json
from pathlib import Path
B=Path('/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work')
D=B/'elliptic'; OUT=B/'repro'/'cache'; OUT.mkdir(parents=True, exist_ok=True)
t0=time.time()
feat=pd.read_csv(D/'elliptic_txs_features.csv', header=None)
print('read features', feat.shape, time.time()-t0)
tx=feat.iloc[:,0].astype('int64').values
ts=feat.iloc[:,1].astype('int32').values
X=feat.iloc[:,2:].values.astype(np.float32)
print('X', X.shape, 'nan', np.isnan(X).sum())
cls=pd.read_csv(D/'elliptic_txs_classes.csv')
lab=cls['class'].astype(str).values
y=np.where(lab=='1',1,np.where(lab=='2',0,-1)).astype(np.int8)
# align order of classes to features
m=dict(zip(cls['txId'].astype('int64'), y))
y=np.array([m[int(t)] for t in tx], dtype=np.int8)
ed=pd.read_csv(D/'elliptic_txs_edgelist.csv')
idx={int(t):i for i,t in enumerate(tx)}
src=np.array([idx[int(a)] for a in ed['txId1']], dtype=np.int64)
dst=np.array([idx[int(a)] for a in ed['txId2']], dtype=np.int64)
np.savez_compressed(OUT/'data.npz', tx=tx, ts=ts, X=X, y=y, src=src, dst=dst)
meta=dict(n_nodes=int(len(tx)), n_edges=int(len(src)), n_features=int(X.shape[1]),
          labelled=int((y>=0).sum()), illicit=int((y==1).sum()), licit=int((y==0).sum()),
          per_step_illicit={str(k):int(v) for k,v in zip(*np.unique(ts[y==1],return_counts=True))})
(OUT/'meta.json').write_text(json.dumps(meta,indent=1))
print(json.dumps(meta)[:500], time.time()-t0)
