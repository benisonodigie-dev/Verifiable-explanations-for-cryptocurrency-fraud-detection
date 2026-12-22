import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B='work/repro/cache'; F='work/figures'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.dpi':300,'savefig.bbox':'tight'})
C={'lgbm':'#1f4e79','sage':'#b34a2f'}
fig,axes=plt.subplots(2,1,figsize=(8.4,6.4),gridspec_kw={'height_ratios':[1,1]})
for ax,path,col,xlab,title in [
    (axes[0],B+'/lgbm_s3_global_imp.npy',C['lgbm'],'Mean |SHAP| (margin units)','(a) LightGBM (TreeSHAP)'),
    (axes[1],B+'/sage_global_imp_s2.npy',C['sage'],'Mean |gradient × input|','(b) GraphSAGE (gradient × input)')]:
    g=np.load(path); idx=np.argsort(-g)[:10][::-1]
    ax.barh(range(10),g[idx],color=col)
    ax.set_yticks(range(10)); ax.set_yticklabels([f'f{i+1}' for i in idx])
    ax.set_xlabel(xlab); ax.set_title(title,loc='left',fontsize=11)
fig.tight_layout(); fig.savefig(F+'/fig4_global_attribution.png'); plt.close(fig)
print('wrote fig4 two-panel')
