import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.edgecolor':'#666666','axes.labelcolor':'#191919',
                     'xtick.color':'#666666','ytick.color':'#666666','text.color':'#191919'})
blue = LinearSegmentedColormap.from_list('b', ['#f4f8fe','#cce3fd','#84b9f3','#338ced','#2370cd','#1757ac','#0e3d7e'])
import os; D=os.environ.get('PB_RESULTS','results')+'/'; os.makedirs('figures',exist_ok=True)
# Fig 1: mean estimated occluder masks
_m=pd.read_csv(D+'pb1_mean_masks.csv'); M=np.stack([_m[_m.occlusion==n].pivot(index='row',columns='col',values='share_hidden').values for n in [f'{t}_{l}' for t in ['eyeband','mask','random'] for l in [10,25,50]]]); names=['eyeband','mask','random']; lv=[10,25,50]
fig,ax=plt.subplots(3,3,figsize=(4.6,4.9))
for i,t in enumerate(names):
    for j,l in enumerate(lv):
        a=ax[i,j]; im=a.imshow(M[i*3+j],cmap=blue,vmin=0,vmax=1); a.set_xticks([]); a.set_yticks([])
        a.set_title(f'{ {"eyeband":"Eye band","mask":"Mask","random":"Random"}[t]}, {l}%',fontsize=7.5)
        for s in a.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,shrink=0.7,pad=0.03); cb.set_label('share of images in which the pixel is hidden'); cb.outline.set_visible(False)
fig.savefig('figures/Fig1.pdf',bbox_inches='tight'); fig.savefig('figures/Fig1.eps',bbox_inches='tight'); fig.savefig('figures/Fig1.png',dpi=200,bbox_inches='tight')
# Fig 2: retention heat maps
_h=pd.read_csv(D+'pb1_heatmaps.csv'); H={k:_h[_h.heatmap==k].pivot(index='row',columns='col',values='retention').values for k in _h.heatmap.unique()}; keys=['retention_all','ret_eyeband','ret_mask','ret_random']
tit=['All occlusions','Eye band','Mask','Random block']
fig,ax=plt.subplots(1,4,figsize=(7.0,2.2))
for a,k,t in zip(ax,keys,tit):
    im=a.imshow(H[k],cmap=blue,vmin=0,vmax=1); a.set_title(t,fontsize=8); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,shrink=0.85,pad=0.02); cb.set_label('mean retention of J'); cb.outline.set_visible(False)
fig.savefig('figures/Fig2.pdf',bbox_inches='tight'); fig.savefig('figures/Fig2.eps',bbox_inches='tight'); fig.savefig('figures/Fig2.png',dpi=200,bbox_inches='tight')
# Fig 3: where the chosen weak classifiers lie (share by face region), 5 splits mean
p=pd.read_csv(D+'pb3_per.csv')
order=['Normal','Stratified','Random-a','Robust-worst','Full']; lab=['Normal (pre-selected)','Stratified','Random','Robust-worst','Full search']
g=p.groupby('model')[['chosen_upper','chosen_middle','chosen_lower']].mean().loc[order]
cols=['#257de0','#f47230','#00b894']; rn=['Upper third','Middle third','Lower third']
fig,a=plt.subplots(figsize=(5.6,2.3)); y=np.arange(len(order))[::-1]; left=np.zeros(len(order))
for c,col,n in zip(g.columns,cols,rn):
    v=g[c].values*100; a.barh(y,v,left=left,color=col,height=0.62,edgecolor='white',linewidth=2,label=n)
    for yi,lf,vv in zip(y,left,v):
        if vv>=7: a.text(lf+vv/2,yi,f'{vv:.0f}',ha='center',va='center',fontsize=7,color='#191919')
    left+=v
a.set_yticks(y); a.set_yticklabels(lab); a.set_xlim(0,100); a.set_xlabel('share of the 200 weak classifiers (%)')
for s in ['top','right','left']: a.spines[s].set_visible(False)
a.tick_params(axis='y',length=0); a.legend(ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=7)
fig.savefig('figures/Fig3.pdf',bbox_inches='tight'); fig.savefig('figures/Fig3.eps',bbox_inches='tight'); fig.savefig('figures/Fig3.png',dpi=200,bbox_inches='tight')
print(g.round(3))
