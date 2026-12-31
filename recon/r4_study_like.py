"""R3: reconstruction experiment = public Kromp (1,878 labelled by the supplementary rule) + byte-unique Roboflow Embryo files (versions 9/11/12, Bad downsampled to 1,200),
Roboflow mapping D5-OK->Good, D3-OK->Fair, D3-NG/D5-NG->Bad (from the authors' response document; unverified). Frozen features, heads A-E, 5 splits.
(1) group-aware ablation A-E; (2) random file-level vs group-aware (C,E); (3) per-source accuracy. NOT the authors' study partition or model."""
import numpy as np, pandas as pd, json, sys, os
src=open('supp/s2_ablation_stats.py').read()
ns={'__name__':'s2'}; exec(src[:src.index("class Net")],ns)
P='outputs/recon/'
u=pd.read_csv(P+'rf_feat_index.csv'); FCr=np.load(P+'rf_feat_cnn.npy'); FSr=np.load(P+'rf_feat_swin.npy')
# study-like composition: versions 9, 11, 12 only; Bad downsampled to 1,200 files (sampling rule of the study unknown: random, seed 0)
allr=pd.read_csv(P+'roboflow_index_all_files.csv'); v=allr[allr.version.isin(['v9','v11','v12'])].drop_duplicates('sha')
keep_sha=set(v[v.rawlabels.isin(['D5-OK','D3-OK'])].sha)
bad=v[v.rawlabels.isin(['D3-NG','D5-NG'])].sample(1200,random_state=0); keep_sha|=set(bad.sha)
msk=u.sha.isin(keep_sha).values; u=u[msk].reset_index(drop=True); FCr=FCr[msk]; FSr=FSr[msk]; print('roboflow subset',len(u),u.rawlabels.value_counts().to_dict(),flush=True)
yr=np.select([u.rawlabels=='D5-OK',u.rawlabels=='D3-OK'],[0,1],2)
gk=ns['grp']; gr=pd.factorize('rf_'+u.sid)[0]+int(gk.max())+1
d=pd.concat([pd.DataFrame(dict(source='kromp',path=ns['d'].path,gid=gk,y=ns['y'])),pd.DataFrame(dict(source='roboflow',path=u.path,gid=gr,y=yr,sid=u.sid,raw=u.rawlabels))],ignore_index=True)
ns['d']=d; ns['FC']=np.concatenate([ns['FC'],FCr]); ns['FS']=np.concatenate([ns['FS'],FSr]); ns['y']=d.y.values.astype(int); ns['grp']=d.gid.values
print('combined',len(d),d.groupby('source').size().to_dict(),'class counts (Good,Fair,Bad)',np.bincount(ns['y']).tolist(),'groups',d.gid.nunique(),flush=True)
print(pd.crosstab(d.source,d.y).to_string(),flush=True)
seg=src[src.index("class Net"):src.index("rows=[]; preds={}")]; exec(seg,ns)
M=ns['M']; fit=ns['fit']; y=ns['y']; grp=ns['grp']; make_split=ns['make_split']; stats=ns['stats']
rows=[]; preds={}; info=[]
for sd in range(5):
    sp=make_split(sd); tr,va,te=[np.where(sp==k)[0] for k in range(3)]
    info.append(dict(seed=sd,train=len(tr),val=len(va),test=len(te),test_counts=np.bincount(y[te],minlength=3).tolist(),test_roboflow=int((d.source.values[te]=='roboflow').sum()),group_overlap=len(set(grp[tr])&set(grp[te]))+len(set(grp[tr])&set(grp[va]))+len(set(grp[va])&set(grp[te]))))
    for cfg in 'ABCDE':
        Pt,Pv,npar,dt,ep=fit(cfg,tr,va,te,sd); s_=M.summary(y[te],Pt)
        rows.append(dict(seed=sd,config=cfg,acc=s_['acc'],macro_f1=s_['macro_f1'],mcc=s_['mcc'],macro_auc=s_['macro_auc'],recall_good=s_['rec'][0],recall_fair=s_['rec'][1],recall_bad=s_['rec'][2],auc_good=s_['auc'][0],auc_fair=s_['auc'][1],auc_bad=s_['auc'][2],head_params=npar,epochs=ep,ece=M.ece(y[te],Pt),brier=M.brier(y[te],Pt)))
        preds[(sd,cfg)]=(te,Pt,Pv,va); print(sd,cfg,round(s_['acc'],3),round(s_['macro_f1'],3),flush=True)
R=pd.DataFrame(rows); R.to_csv(P+'study_like_ablation_per_seed.csv',index=False); agg=R.groupby('config').agg(['mean','std']).drop(columns='seed'); agg.to_csv(P+'study_like_ablation_mean_sd.csv')
tests=[]
for c in 'ABCD':
    for met in ('macro_f1','acc','mcc'):
        a=R[R.config=='E'][met].values; b=R[R.config==c][met].values; tt=stats.ttest_rel(a,b); tests.append(dict(comparison=f'E vs {c}',metric=met,mean_diff=float((a-b).mean()),paired_t_p=float(tt.pvalue)))
pd.DataFrame(tests).to_csv(P+'study_like_paired_tests.csv',index=False)
mc=[]
for sd in range(5):
    for c in 'ABCD':
        te,Pe,_,_=preds[(sd,'E')]; _,Pc,_,_=preds[(sd,c)]; mc.append(dict(seed=sd,comparison=f'E vs {c}',**M.mcnemar(y[te],Pe,Pc)))
pd.DataFrame(mc).to_csv(P+'study_like_mcnemar_per_seed.csv',index=False)
te,Pe,Pv,va=preds[(0,'E')]; rng=np.random.default_rng(0); G=grp[te]; ug=np.unique(G); idxg={g:np.where(G==g)[0] for g in ug}
ba=[]
for _ in range(2000):
    s=np.concatenate([idxg[g] for g in rng.choice(ug,len(ug))]); ba.append((Pe[s].argmax(1)==y[te][s]).mean())
rep=dict(split_info=info,n=len(d),class_counts=np.bincount(y).tolist(),source_counts=d.groupby('source').size().to_dict(),groups=int(d.gid.nunique()),
 seed0_E=dict(summary={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in M.summary(y[te],Pe).items()},bootstrap95_image=M.boot(y[te],Pe,2000),cluster_bootstrap95_acc=[float(np.percentile(ba,2.5)),float(np.percentile(ba,97.5))]))
T_,_=M.temp_scale(y[va],Pv); L=np.log(np.clip(Pe,1e-12,1))/T_; Ps=np.exp(L-L.max(1,keepdims=True)); Ps/=Ps.sum(1,keepdims=True)
rep['calibration_seed0_E']=dict(T=float(T_),ece_before=M.ece(y[te],Pe),ece_after=M.ece(y[te],Ps),brier_before=M.brier(y[te],Pe),brier_after=M.brier(y[te],Ps))
src_acc=[]
for sd in range(5):
    for cfg in 'CE':
        te_,Pt_,_,_=preds[(sd,cfg)]; ok=(Pt_.argmax(1)==y[te_]); 
        for s in ('kromp','roboflow'):
            m=d.source.values[te_]==s; src_acc.append(dict(seed=sd,config=cfg,source=s,n=int(m.sum()),acc=float(ok[m].mean()) if m.sum() else None))
pd.DataFrame(src_acc).to_csv(P+'study_like_accuracy_by_source.csv',index=False)
pd.DataFrame(dict(y_true=y[te],p0=Pe[:,0],p1=Pe[:,1],p2=Pe[:,2],source=d.source.values[te],path=d.path.values[te])).to_csv(P+'study_like_predictions_seed0_E.csv',index=False)
json.dump(rep,open(P+'study_like_seed0_report.json','w'),indent=1,default=float)
print(agg.round(3).to_string()); print(pd.DataFrame(tests).round(4).to_string()); print(rep['calibration_seed0_E'],rep['seed0_E']['cluster_bootstrap95_acc'],flush=True)
# (2) leakage effect: random file-level vs group-aware
lr=[]; n=len(d)
for sd in range(5):
    sp_g=make_split(sd); rg=np.random.default_rng(100+sd); perm=rg.permutation(n); sp_r=np.zeros(n,int); sp_r[perm[int(.7*n):int(.85*n)]]=1; sp_r[perm[int(.85*n):]]=2
    for name,sp in (('random_file_level',sp_r),('group_aware',sp_g)):
        tr,va,te=[np.where(sp==k)[0] for k in range(3)]; shared=float(np.mean([g in set(grp[tr]) for g in grp[te]]))
        for cfg in 'CE':
            Pt,_,_,_,_=fit(cfg,tr,va,te,sd); s_=M.summary(y[te],Pt)
            lr.append(dict(seed=sd,split=name,config=cfg,acc=s_['acc'],macro_f1=s_['macro_f1'],mcc=s_['mcc'],macro_auc=s_['macro_auc'],frac_test_files_whose_group_is_in_train=shared,n_test=len(te)))
        print('leak',sd,name,flush=True)
LR=pd.DataFrame(lr); LR.to_csv(P+'study_like_leakage_effect.csv',index=False)
S=LR.groupby(['config','split'])[['acc','macro_f1','mcc','macro_auc','frac_test_files_whose_group_is_in_train']].agg(['mean','std']); S.to_csv(P+'study_like_leakage_effect_summary.csv'); print(S.round(3).to_string())
tt=[]
for cfg in 'CE':
    a=LR[(LR.config==cfg)&(LR.split=='random_file_level')].sort_values('seed'); b=LR[(LR.config==cfg)&(LR.split=='group_aware')].sort_values('seed')
    for met in ('acc','macro_f1','mcc','macro_auc'):
        t=stats.ttest_rel(a[met].values,b[met].values); tt.append(dict(config=cfg,metric=met,mean_random=a[met].mean(),mean_group=b[met].mean(),diff=a[met].mean()-b[met].mean(),paired_t_p=float(t.pvalue)))
pd.DataFrame(tt).to_csv(P+'study_like_leakage_effect_paired_tests.csv',index=False); print(pd.DataFrame(tt).round(4).to_string()); print('ALLDONE')
