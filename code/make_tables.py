import pandas as pd, numpy as np
import os; D=os.environ.get('PB_RESULTS','results')+'/'; out=[]
f=lambda x,d=3: f'{x:.{d}f}'
pc=lambda x: f'{100*x:.1f}'
# Table 1: by feature type
t=pd.read_csv(D+'pb1_by_type.csv'); nm={'2h':'Two-rect., horizontal','2v':'Two-rect., vertical','3h':'Three-rect., horizontal','3v':'Three-rect., vertical','4':'Four-rect.'}
rows=[]
for _,r in t.iterrows():
    rows.append(f"{nm[r.cType]} & {r.n_features:,} & {r.n_used:,} & {f(r.J_pure_median)} & {f(r.J_occ_median)} & {f(r.overlap_median)} & {f(r.retention_all_median)} & {f(r.ret_eyeband_median)} & {f(r.ret_mask_median)} & {f(r.ret_random_median)} \\\\")
out.append(('T1',rows))
# Table 2: by size and by region
rows=[]
for fn,col,lab in [('pb1_by_size.csv','size',{'small':'Small','medium':'Medium','large':'Large'}),('pb1_by_region.csv','region',{'upper':'Upper third','middle':'Middle third','lower':'Lower third'})]:
    t=pd.read_csv(D+fn)
    for _,r in t.iterrows():
        rows.append(f"{lab[r[col]]} & {r.n_features:,} & {r.n_used:,} & {f(r.J_pure_median)} & {f(r.retention_all_median)} & {f(r.ret_eyeband_median)} & {f(r.ret_mask_median)} & {f(r.ret_random_median)} \\\\")
    rows.append('\\midrule')
out.append(('T2',rows[:-1]))
# Table 3: coverage vs retention
t=pd.read_csv(D+'pb1_cov.csv'); mc=pd.read_csv(D+'pb1_mask_check.csv').set_index('group'); rows=[]
gl=lambda g: {'eyeband':'Eye band','mask':'Mask','random':'Random'}[g.split('_')[0]]+', '+g.split('_')[1]+'\\%'
nz=lambda x: '--' if pd.isna(x) else f(x,2)
for _,r in t.iterrows():
    rows.append(f"{gl(r.group)} & {f(mc.loc[r.group,'estimated_hidden_share'],3)} & {f(r.spearman_rho,2)} & {nz(r.ret_median_cov0)} & {nz(r.ret_median_cov_half)} \\\\")
out.append(('T3',rows))
# Table 4: top-K composition
t=pd.read_csv(D+'pb1_topK.csv'); rn={'top_by_J_pure':'$J_{\\mathrm{pure}}$','top_by_J_occ':'$J$, all occlusions','top_by_J_eyeband':'$J$, eye band','top_by_J_mask':'$J$, mask','top_by_J_random':'$J$, random'}; rows=[]
for _,r in t.iterrows():
    rows.append(f"{rn[r.ranking]} & {r.median_area:.0f} & {pc(r.share_2h)} & {pc(r.share_2v)} & {pc(r.share_3h)} & {pc(r.share_3v)} & {pc(r.share_4)} & {pc(r.share_upper)} & {pc(r.share_middle)} & {pc(r.share_lower)} \\\\")
out.append(('T4',rows))
# Table 5: pools - cascade and equal FPR
p3=pd.read_csv(D+'pb3_per.csv'); e3=pd.read_csv(D+'pb3_eq.csv'); p2=pd.read_csv(D+'pb2_per_split.csv'); e2=pd.read_csv(D+'pb2_equal_fpr.csv')
per=pd.concat([p3,p2[p2.model=='Robust-mean']]); eq=pd.concat([e3,e2[e2.model=='Robust-mean']])
order=[('Normal','Normal (lowest initial error)'),('Stratified','Stratified by region'),('Random-a','Random A'),('Random-b','Random B'),('Random-c','Random C'),('Robust-mean','Robust-mean'),('Robust-worst','Robust-worst'),('Full','Full search (no pool)')]
ms=lambda s,m: f"{100*s[m].mean():.1f} $\\pm$ {100*s[m].std():.1f}"
rows=[]
for k,l in order:
    a=per[per.model==k]; b=eq[eq.model==k]
    rows.append(f"{l} & {ms(a,'DR_pure')} & {ms(a,'DR_occluded')} & {100*a.FPR.mean():.2f} & {a.features_per_nonface.mean():.1f} & {ms(b,'DRocc@1%')} & {ms(b,'DRocc@5%')} & {b.AUC_occluded.mean():.3f} \\\\")
out.append(('T5',rows))
# Table 6: DR at 5% FPR by occlusion type/level
o3=pd.read_csv(D+'pb3_occ.csv'); o2=pd.read_csv(D+'pb2_by_occlusion.csv'); oc=pd.concat([o3,o2[o2.model=='Robust-mean']])
oc=oc.assign(m=oc.model.replace({'Random-a':'R','Random-b':'R','Random-c':'R'}))
g=oc.groupby(['type','level','m']).DR_at_5pct_FPR.mean().unstack()
cols=['Normal','Stratified','R','Robust-mean','Robust-worst','Full']; rows=[]
for (t,l),r in g.iterrows():
    rows.append(f"{ {'eyeband':'Eye band','mask':'Mask','random':'Random'}[t]} & {int(round(l*100))}\\% & "+' & '.join(pc(r[c]) for c in cols)+' \\\\')
out.append(('T6',rows))
# Table 7: unseen
u=pd.read_csv(D+'pb2_unseen.csv'); rows=[]
for t in ['eyeband','mask','random']:
    for m,l in [('Normal','Normal'),('Robust-mean-unseen','Robust, type left out')]:
        a=u[(u.unseen_type==t)&(u.model==m)]
        rows.append(f"{ {'eyeband':'Eye band','mask':'Mask','random':'Random'}[t] if m=='Normal' else ''} & {l} & {ms(a,'DRocc@1%')} & {ms(a,'DRocc@5%')} & {a.AUC.mean():.3f} & {100*a.cascade_DR.mean():.1f} & {100*a.cascade_FPR.mean():.2f} \\\\")
    if t!='random': rows.append('\\midrule')
out.append(('T7',rows))
with open('tables_autogen.tex','w') as fh:
    for k,r in out: fh.write(f'%% {k}\n'+'\n'.join(r)+'\n\n')
print(open('tables_autogen.tex').read())
