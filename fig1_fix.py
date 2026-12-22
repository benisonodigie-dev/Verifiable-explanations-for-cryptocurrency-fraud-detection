import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
F='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/figures'
plt.rcParams.update({'figure.dpi':300,'savefig.dpi':300,'savefig.bbox':'tight'})
fig,ax=plt.subplots(figsize=(7.6,9.4)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
boxes=[('1','Transaction graph','load nodes and payment flows · 203,769 nodes · 234,355 edges · 49 time steps','#dbe5f1'),
       ('2','Feature assembly','165 model inputs per transaction · the time step is kept as metadata','#e4efdc'),
       ('3','Detection','LightGBM · random forest · GraphSAGE · GCN · logistic regression → score','#f6e9c9'),
       ('4','Attribution','TreeSHAP · per-node gradient × input · GNNExplainer edge mask','#f0dce6'),
       ('5','Explanation record','canonical JSON · model, config, feature and attribution digests · top-10 contributions','#dbe5f1'),
       ('6','Merkle tree and inclusion proof','RFC 6962 leaf and internal hashes · inclusion proof for every record','#e4efdc'),
       ('7','Signed head and publication','Ed25519-signed head per epoch · hash-chained to the previous head','#f6e9c9')]
top=0.97; h=0.10; gap=0.028
for i,(num,title,sub,col) in enumerate(boxes):
    yb=top-(i+1)*h-i*gap
    ax.add_patch(FancyBboxPatch((0.02,yb),0.96,h,boxstyle='round,pad=0.004,rounding_size=0.012',fc=col,ec='#333333',lw=1.0))
    ax.text(0.048,yb+h*0.67,num,fontsize=15,fontweight='bold',va='center',ha='left')
    ax.text(0.108,yb+h*0.67,title,fontsize=11.5,fontweight='bold',va='center',ha='left')
    ax.text(0.108,yb+h*0.27,sub,fontsize=8.4,va='center',ha='left')
    if i<6:
        ax.annotate('',xy=(0.5,yb-gap+0.002),xytext=(0.5,yb-0.002),arrowprops=dict(arrowstyle='-|>',lw=1.3,color='#333333'))
ax.text(0.02,0.068,"Stages 1–5 run in the operator's detection pipeline; stages 6–7 in the log service. An auditor verifies a record using\nonly the record, its inclusion proof, the signed head and the public key.",fontsize=8.1,va='top')
ax.text(0.02,0.032,"Operator-side storage: features and full attribution vectors. Published per epoch: one signed head (338–339 bytes).",fontsize=8.1,va='top')
fig.savefig(F+'/fig1_pipeline.png'); plt.close(fig)
