"""S1 step 4: does patient/duplicate leakage change the estimate? Same models, same data, two split rules.
(a) random image-level split vs group-aware split (patient prefix + exact + near duplicates), 5 seeds, configs C and E.
(b) official Kromp split (silver train / gold test): test accuracy on test images that share a patient prefix or a duplicate group with training vs those that do not."""
src=open('supp/s2_ablation_stats.py').read()
exec(src[:src.index("rows=[]; preds={}")])
rows=[]
for sd in range(5):
    sp_g=make_split(sd)
    rng=np.random.default_rng(100+sd); perm=rng.permutation(len(d)); n=len(d); sp_r=np.zeros(n,int); sp_r[perm[int(.7*n):int(.85*n)]]=1; sp_r[perm[int(.85*n):]]=2
    for name,sp in (('random_image_level',sp_r),('group_aware',sp_g)):
        tr,va,te=[np.where(sp==k)[0] for k in range(3)]
        leak=len(set(grp[te])&set(grp[tr])); leakp=len(set(d.pid[te])&set(d.pid[tr]))
        for cfg in 'CE':
            Pt,_,_,_,_=fit(cfg,tr,va,te,sd); s_=M.summary(y[te],Pt)
            rows.append(dict(seed=sd,split=name,config=cfg,acc=s_['acc'],macro_f1=s_['macro_f1'],mcc=s_['mcc'],macro_auc=s_['macro_auc'],test_groups_shared_with_train=leak,test_patient_prefixes_shared_with_train=leakp,n_test=len(te)))
        print(sd,name,flush=True)
R=pd.DataFrame(rows); R.to_csv(O+'leakage_effect_random_vs_group.csv',index=False)
S=R.groupby(['config','split'])[['acc','macro_f1','mcc','macro_auc','test_groups_shared_with_train','test_patient_prefixes_shared_with_train']].agg(['mean','std']); S.to_csv(O+'leakage_effect_summary.csv'); print(S.round(3).to_string())
tt=[]
for cfg in 'CE':
    a=R[(R.config==cfg)&(R.split=='random_image_level')].sort_values('seed'); b=R[(R.config==cfg)&(R.split=='group_aware')].sort_values('seed')
    for met in ('acc','macro_f1','mcc','macro_auc'):
        t=stats.ttest_rel(a[met].values,b[met].values); tt.append(dict(config=cfg,metric=met,mean_random=a[met].mean(),mean_group=b[met].mean(),diff=a[met].mean()-b[met].mean(),paired_t_p=float(t.pvalue)))
pd.DataFrame(tt).to_csv(O+'leakage_effect_paired_tests.csv',index=False); print(pd.DataFrame(tt).round(4).to_string())
# (b) official split
tr0=np.where(d.split.values=='train')[0]; te0=np.where(d.split.values=='test')[0]
rng=np.random.default_rng(7); v=rng.permutation(tr0); va0=v[:int(.15*len(v))]; tr1=v[int(.15*len(v)):]
trg=set(grp[tr1])|set(grp[va0]); trp=set(d.pid[tr1])|set(d.pid[va0])
shared=np.array([ (grp[i] in trg) for i in te0])
out=[]
for cfg in 'CE':
    Pt,_,_,_,_=fit(cfg,tr1,va0,te0,0); ok_=(Pt.argmax(1)==y[te0])
    out.append(dict(config=cfg,n_test=len(te0),n_test_sharing_group_with_train=int(shared.sum()),acc_all=float(ok_.mean()),acc_sharing=float(ok_[shared].mean()),acc_not_sharing=float(ok_[~shared].mean())))
pd.DataFrame(out).to_csv(O+'leakage_official_split_subsets.csv',index=False); print(pd.DataFrame(out).round(3).to_string())
