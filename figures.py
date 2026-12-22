import numpy as np, json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import precision_recall_curve, average_precision_score
from scipy.stats import spearmanr
B='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/repro/cache'
F='/mnt/wisdisk-prod/agents/cb7f8601-02ec-4837-882a-5b04b397141f/universal_run-cb7f8601-02ec-4837-882a-5b04b397141f/work/figures'
d=np.load(B+'/../cache/data.npz') if False else np.load(B+'/data.npz')
y=d['y']; ts=d['ts']; te=(ts>=35)&(y>=0); yte=y[te]; tste=ts[te]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.dpi':300,'savefig.bbox':'tight'})
C={'lgbm':'#1f4e79','rf':'#2e7d32','sage':'#b34a2f','gcn':'#8a6d1f','lr':'#6b6b6b'}

# ---------- Fig 1 pipeline ----------
def fig1():
    fig,ax=plt.subplots(figsize=(7.0,8.6)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    boxes=[('1','Transaction graph','load nodes and payment flows · 203,769 nodes · 234,355 edges · 49 time steps','#dbe5f1'),
           ('2','Feature assembly','165 model inputs per transaction · the time step is kept as metadata','#e4efdc'),
           ('3','Detection','LightGBM · random forest · GraphSAGE · GCN · logistic regression → score','#f6e9c9'),
           ('4','Attribution','TreeSHAP · per-node gradient × input · GNNExplainer edge mask','#f0dce6'),
           ('5','Explanation record','canonical JSON · model, config, feature and attribution digests · top-10 signed contributions','#dbe5f1'),
           ('6','Merkle tree and inclusion proof','RFC 6962 leaf and internal hashes · inclusion proof for every record','#e4efdc'),
           ('7','Signed head and publication','Ed25519-signed head per epoch · hash-chained to the previous head','#f6e9c9')]
    ytop=0.965; h=0.105; gap=0.022
    for i,(num,title,sub,col) in enumerate(boxes):
        yb=ytop-(i+1)*h-i*gap
        ax.add_patch(FancyBboxPatch((0.03,yb),0.94,h,boxstyle='round,pad=0.004,rounding_size=0.012',fc=col,ec='#333333',lw=1.0))
        ax.text(0.055,yb+h*0.66,num,fontsize=15,fontweight='bold',va='center',ha='left')
        ax.text(0.115,yb+h*0.66,title,fontsize=11.5,fontweight='bold',va='center',ha='left')
        ax.text(0.115,yb+h*0.27,sub,fontsize=8.6,va='center',ha='left')
        if i<6:
            ax.annotate('',xy=(0.5,yb-0.004),xytext=(0.5,yb-gap+0.004),arrowprops=dict(arrowstyle='-|>',lw=1.2,color='#333333'))
    ax.text(0.03,0.075,'Stages 1–5 run in the operator\'s detection pipeline; stages 6–7 in the log service.  An auditor verifies a record using only the record, its inclusion proof, the signed head and the public key.',fontsize=8.4,va='top')
    ax.text(0.03,0.037,'Operator-side storage: features and full attribution vectors.  Published per epoch: a signed head of 338–339 bytes.',fontsize=8.4,va='top')
    fig.savefig(F+'/fig1_pipeline.png'); plt.close(fig)
fig1()

# ---------- Fig 2 detection ----------
def fig2():
    m=json.load(open(B+'/final_metrics.json'))
    tags={'LightGBM':'lgbm','Random forest':'rf','GraphSAGE':'sage_s2','GCN':'gcn_s0','Logistic regression':'lr'}
    order=['LightGBM','Random forest','GraphSAGE','GCN','Logistic regression']
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={'width_ratios':[1.1,1]})
    ax=axes[0]
    for nm in order:
        p=np.load(B+f'/final_{tags[nm]}_test.npy'); prec,rec,_=precision_recall_curve(yte,p)
        ax.plot(rec,prec,lw=1.8,label=f'{nm} (AP {average_precision_score(yte,p):.3f})',color=C[tags[nm].replace('_s2','').replace('_s0','')])
    ax.axhline(0.065,ls='--',lw=1.2,color='#555'); ax.text(0.02,0.075,'prevalence 6.5%',fontsize=8,color='#555')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_title('(a) Precision–recall, test period',loc='left',fontsize=11)
    ax.legend(fontsize=8,frameon=False,loc='center right'); ax.set_xlim(0,1); ax.set_ylim(0,1.02)
    ax=axes[1]
    names=[n for n in order]; keys={'LR':'LR','RF':'RF','LightGBM':'LightGBM','GCN':'GCN','GraphSAGE':'GraphSAGE','Random forest':'RF','Logistic regression':'LR'}
    vals=[m['models'][keys[n]]['ap'] for n in names]
    err=np.vstack([np.array([m['boot'][keys[n]][0][0] for n in names]), np.array([m['boot'][keys[n]][1][0] for n in names])])
    ypos=np.arange(len(names))[::-1]
    cols=[C[t.replace('_s2','').replace('_s0','')] for t in [tags[n] for n in names]]
    ax.barh(ypos,vals,color=cols,height=0.62,xerr=[np.array(vals)-err[0],err[1]-np.array(vals)],capsize=3,error_kw=dict(lw=1.1))
    for yv,v in zip(ypos,vals): ax.text(v+0.012,yv,f'{v:.3f}',va='center',fontsize=9)
    ax.set_yticks(ypos); ax.set_yticklabels(names); ax.set_xlim(0,1.0); ax.set_xlabel('Average precision')
    ax.set_title('(b) Average precision with 95% bootstrap intervals',loc='left',fontsize=11)
    fig.tight_layout(); fig.savefig(F+'/fig2_detection.png'); plt.close(fig)
fig2()

# ---------- Fig 4 global attribution ----------
def fig4():
    gi=np.load(B+'/lgbm_s3_global_imp.npy'); idx=np.argsort(-gi)[:15][::-1]
    fig,ax=plt.subplots(figsize=(7.2,4.8))
    ax.barh(range(15),gi[idx],color='#1f4e79')
    ax.set_yticks(range(15)); ax.set_yticklabels([f'f{i+1}' for i in idx])
    ax.set_xlabel('Mean |SHAP| (margin units)'); ax.set_title('Global attribution, LightGBM (test period)',loc='left',fontsize=11)
    fig.tight_layout(); fig.savefig(F+'/fig4_global_attribution.png'); plt.close(fig)
fig4()

# ---------- Fig 5 agreement + stability + change distribution ----------
def fig5():
    S=np.load(B+'/sample2000_local.npy')
    shap=np.load(B+'/lgbm_s3_shap2000.npy')[:,:165]; grad=np.load(B+'/sage_s2_attr_test.npy')[S]
    rhos=np.array([spearmanr(shap[i],grad[i]).statistic for i in range(len(S))])
    np.save(B+'/agreement_rhos.npy',rhos)
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),gridspec_kw={'width_ratios':[1.15,1,1]})
    ax=axes[0]; ax.hist(rhos,bins=40,color=C['sage'],alpha=0.85); ax.axvline(0,color='k',lw=1)
    ax.set_xlabel('Per-transaction Spearman ρ (TreeSHAP vs gradient × input)'); ax.set_ylabel('Transactions')
    ax.set_title('(a) Cross-model agreement',loc='left',fontsize=11)
    ax=axes[1]
    metrics=['Global\nSpearman','Top-10\noverlap','Top-5\nJaccard']
    lgbm=[0.976,0.871,0.730]; sage=[0.939,0.900,0.592]
    x=np.arange(3); w=0.37
    ax.bar(x-w/2,lgbm,w,color=C['lgbm'],label='LightGBM'); ax.bar(x+w/2,sage,w,color=C['sage'],label='GraphSAGE')
    ax.set_xticks(x); ax.set_xticklabels(metrics,fontsize=9); ax.set_ylim(0,1.05); ax.legend(fontsize=8,frameon=False)
    ax.set_title('(b) Stability across seeds',loc='left',fontsize=11)
    ax=axes[2]
    cats=['Identical','1 change','2+ changes']; lg=[30.2,54.7,15.0]; sg=[17.5,39.6,42.9]
    left=0; cols=['#c6c6c6','#7a9cc6','#b34a2f']
    for c,a,b in zip(cats,lg,sg):
        pass
    for j,(v1,v2) in enumerate(zip(lg,sg)):
        pass
    ypos=[1,0]
    for ypos_,vals in [(1,lg),(0,sg)]:
        l=0
        for v,c in zip(vals,cols):
            ax.barh(ypos_,v,left=l,color=c,height=0.55); 
            if v>8: ax.text(l+v/2,ypos_,f'{v:.0f}%',ha='center',va='center',fontsize=8,color='white' if c!='#c6c6c6' else 'black')
            l+=v
    ax.set_yticks([1,0]); ax.set_yticklabels(['LightGBM','GraphSAGE']); ax.set_xlim(0,100); ax.set_xlabel('Share of transaction pairs (%)')
    from matplotlib.patches import Patch
    ax.legend([Patch(color=c) for c in cols],cats,fontsize=7.5,frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.42),ncol=3)
    ax.set_title('(c) Top-5 set changes',loc='left',fontsize=11)
    fig.tight_layout(); fig.savefig(F+'/fig5_agreement_stability.png'); plt.close(fig)
fig5()

# ---------- Fig 6 deletion ----------
def fig6():
    A=json.load(open(B+'/attr_results_part1.json'))
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    ks=['5','10','20']; x=[5,10,20]
    for ax,key,title,col in [(axes[0],'del_lgb_signed','(a) LightGBM (TreeSHAP)',C['lgbm']),(axes[1],'del_sage_signed','(b) GraphSAGE (gradient × input)',C['sage'])]:
        T=[A[key][k]['top'] for k in ks]; Bt=[A[key][k]['bot'] for k in ks]; R=[A[key][k]['rnd'] for k in ks]
        Tc=np.array([A[key][k]['top_ci'] for k in ks]); Bc=np.array([A[key][k]['bot_ci'] for k in ks]); Rc=np.array([A[key][k]['rnd_ci'] for k in ks])
        ax.errorbar(x,T,yerr=[np.array(T)-Tc[:,0],Tc[:,1]-np.array(T)],marker='o',color=col,lw=1.8,capsize=3,label='Top-k (most positive)')
        ax.errorbar(x,R,yerr=[np.array(R)-Rc[:,0],Rc[:,1]-np.array(R)],marker='s',ls='--',color='#777',lw=1.5,capsize=3,label='Random-k')
        ax.errorbar(x,Bt,yerr=[np.array(Bt)-Bc[:,0],Bc[:,1]-np.array(Bt)],marker='^',ls=':',color='#aa88cc',lw=1.5,capsize=3,label='Bottom-k (most negative)')
        ax.axhline(0,color='k',lw=0.8); ax.set_xticks(x); ax.set_xlabel('Features replaced by training mean, k')
        ax.set_title(title,loc='left',fontsize=11); ax.legend(fontsize=8,frameon=False)
    axes[0].set_ylabel('Mean drop in illicit probability')
    fig.tight_layout(); fig.savefig(F+'/fig6_deletion.png'); plt.close(fig)
fig6()

# ---------- Fig 7 cost ----------
def fig7():
    L=json.load(open(B+'/ledger_results.json'))
    leaves=[100,500,1000,5000,10000,33340]
    bt=[0.07,0.32,0.64,3.16,6.33,21.1]; pl=[7,9,10,13,14,16]; ps=[v*32 for v in pl]
    fig,axes=plt.subplots(1,3,figsize=(13,3.9))
    axes[0].plot(leaves,ps,'o-',color=C['lgbm']); axes[0].set_xscale('log'); axes[0].set_xlabel('Records in log'); axes[0].set_ylabel('Inclusion-proof size (bytes)'); axes[0].set_title('(a) Proof size',loc='left',fontsize=11)
    axes[1].plot(leaves,bt,'o-',color='#2e7d32'); axes[1].set_xscale('log'); axes[1].set_xlabel('Records in log'); axes[1].set_ylabel('Tree build time (ms)'); axes[1].set_title('(b) Construction cost',loc='left',fontsize=11)
    axes[2].bar(range(35,50),L['step_times'],color=C['sage']); axes[2].set_xlabel('Time step'); axes[2].set_ylabel('Build time (ms)'); axes[2].set_title('(c) Cumulative head per step',loc='left',fontsize=11)
    fig.tight_layout(); fig.savefig(F+'/fig7_cost.png'); plt.close(fig)
fig7()
print('figures done')
