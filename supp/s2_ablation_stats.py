"""S1 step 2: supplementary ablation A-E + statistics + calibration on FROZEN features of the public Kromp dataset.
NOT the study dataset; label mapping is the supplementary one defined below (not documented by the manuscript's authors)."""
import sys, json, itertools, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,'common')
import metrics_statistics as M
from scipy import stats
from leakage_audit import phash, dhash
torch.set_num_threads(4)
D=__import__('os').environ.get('BFN_DATA','data').rstrip('/')+'/'; O='outputs/supp/'
import os; os.makedirs(O,exist_ok=True)
idx=pd.read_csv(D+'feat_index.csv'); FC=np.load(D+'feat_cnn.npy'); FS=np.load(D+'feat_swin.npy')
for c in ('ICM','TE'): idx[c]=pd.to_numeric(idx[c],errors='coerce')
ok=idx.ICM.isin([0,1,2])&idx.TE.isin([0,1,2]); s=idx.ICM+idx.TE
idx['y']=np.select([s==0,s==1],[0,1],2); idx=idx.assign(ok=ok)
sel=np.where(ok)[0]; d=idx.iloc[sel].reset_index(drop=True); FC=FC[sel]; FS=FS[sel]; y=d.y.values.astype(int)
print('n',len(d),'class counts (0 Good,1 Fair,2 Bad):',np.bincount(y).tolist())
# groups = patient prefix + exact (sha) + near duplicates (pHash&dHash<=4)
import hashlib
sha=[hashlib.sha256(open(p,'rb').read()).hexdigest() for p in d.path]
Ph=np.array([phash(p) for p in d.path]); Dh=np.array([dhash(p) for p in d.path])
par=list(range(len(d)))
def find(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
def uni(a,b): par[find(a)]=find(b)
first={}
for i,(pid,h) in enumerate(zip(d.pid,sha)):
    for k in (('p',pid),('h',h)):
        if k in first: uni(i,first[k])
        else: first[k]=i
nd=0
for i in range(len(d)):
    m=np.where(((Ph[i+1:]!=Ph[i]).sum(1)<=4)&((Dh[i+1:]!=Dh[i]).sum(1)<=4))[0]
    for j in m: uni(i,i+1+j); nd+=1
grp=np.array([find(i) for i in range(len(d))]); print('groups',len(set(grp)),'near-dup pairs merged',nd)
def make_split(seed):
    rng=np.random.default_rng(seed); gs=np.array(sorted(set(grp))); rng.shuffle(gs)
    sizes={g:(grp==g).sum() for g in gs}; n=len(d); tgt=[.70*n,.15*n,.15*n]; cur=[0,0,0]; asg={}
    for g in gs:
        k=int(np.argmax([t-c for t,c in zip(tgt,cur)])); asg[g]=k; cur[k]+=sizes[g]
    sp=np.array([asg[g] for g in grp]); return sp
class Net(nn.Module):
    def __init__(s,cfg):
        super().__init__(); s.cfg=cfg
        s.pc=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256)); s.ps=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256))
        s.a1=nn.MultiheadAttention(256,8,dropout=0.1,batch_first=True); s.a2=nn.MultiheadAttention(256,8,dropout=0.1,batch_first=True)
        s.head=nn.Sequential(nn.Linear(256 if cfg in 'AB' else 512,256),nn.ReLU(),nn.Dropout(0.4),nn.Linear(256,3))
    def forward(s,c,w):
        c=s.pc(c); w=s.ps(w); t=lambda a,q,k: a(q[:,None],k[:,None],k[:,None])[0][:,0]
        z={'A':lambda:c,'B':lambda:w,'C':lambda:torch.cat([c,w],1),'D':lambda:torch.cat([c,t(s.a1,c,w)],1),'E':lambda:torch.cat([t(s.a1,c,w),t(s.a2,w,c)],1)}[s.cfg]()
        return s.head(z)
def focal(lg,y,g=2.0,w=None):
    ce=F.cross_entropy(lg,y,weight=w,reduction='none'); pt=torch.exp(-ce); return ((1-pt)**g*ce).mean()
STORE={}
def fit(cfg,tr,va,te,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mu_c,sd_c=FC[tr].mean(0),FC[tr].std(0)+1e-6; mu_s,sd_s=FS[tr].mean(0),FS[tr].std(0)+1e-6
    T=lambda I:(torch.tensor((FC[I]-mu_c)/sd_c,dtype=torch.float32),torch.tensor((FS[I]-mu_s)/sd_s,dtype=torch.float32))
    (ctr,str_),(cva,sva),(cte,ste)=T(tr),T(va),T(te); ytr=torch.tensor(y[tr])
    m=Net(cfg); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-2)
    cw=torch.tensor(len(tr)/(3*np.bincount(y[tr],minlength=3)),dtype=torch.float32)
    best,bad,state=-1,0,None
    for ep in range(120):
        m.train(); perm=torch.randperm(len(tr))
        for i in range(0,len(tr),64):
            b=perm[i:i+64]; opt.zero_grad(); focal(m(ctr[b],str_[b]),ytr[b],w=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): pv=m(cva,sva).argmax(1).numpy()
        f=M.summary(y[va],np.eye(3)[pv])['macro_f1']
        if f>best: best,bad,state=f,0,{k:v.clone() for k,v in m.state_dict().items()}
        else:
            bad+=1
            if bad>=15: break
    m.load_state_dict(state); m.eval(); STORE[(seed,cfg)]=(m,mu_c,sd_c,mu_s,sd_s)
    with torch.no_grad():
        Pv=torch.softmax(m(cva,sva),1).numpy(); t0=time.time(); lg=m(cte,ste); dt=(time.time()-t0)/len(te)*1000; Pt=torch.softmax(lg,1).numpy()
    return Pt,Pv,sum(p.numel() for p in m.parameters()),dt,ep+1
rows=[]; preds={}; seeds=[0,1,2,3,4]; split_info=[]
for sd in seeds:
    sp=make_split(sd); tr,va,te=[np.where(sp==k)[0] for k in range(3)]
    split_info.append(dict(seed=sd,train=len(tr),val=len(va),test=len(te),test_counts=np.bincount(y[te],minlength=3).tolist(),group_overlap=len(set(grp[tr])&set(grp[te]))+len(set(grp[tr])&set(grp[va]))+len(set(grp[va])&set(grp[te])),patient_overlap=len(set(d.pid[tr])&set(d.pid[te]))))
    for cfg in 'ABCDE':
        Pt,Pv,npar,dt,ep=fit(cfg,tr,va,te,sd); s_=M.summary(y[te],Pt)
        rows.append(dict(seed=sd,config=cfg,acc=s_['acc'],macro_f1=s_['macro_f1'],mcc=s_['mcc'],macro_auc=s_['macro_auc'],recall_good=s_['rec'][0],recall_fair=s_['rec'][1],recall_bad=s_['rec'][2],auc_good=s_['auc'][0],auc_fair=s_['auc'][1],auc_bad=s_['auc'][2],head_params=npar,head_ms_per_img=dt,epochs=ep,ece=M.ece(y[te],Pt),brier=M.brier(y[te],Pt)))
        preds[(sd,cfg)]=(te,Pt,Pv,va)
        print(sd,cfg,round(s_['acc'],3),round(s_['macro_f1'],3),flush=True)
R=pd.DataFrame(rows); R.to_csv(O+'ablation_per_seed.csv',index=False)
agg=R.groupby('config').agg(['mean','std']).drop(columns='seed'); agg.to_csv(O+'ablation_mean_sd.csv')
# paired tests across seeds, E vs others (macro F1, acc)
tests=[]
for c in 'ABCD':
    for met in ('macro_f1','acc','mcc'):
        a=R[R.config=='E'][met].values; b=R[R.config==c][met].values; t=stats.ttest_rel(a,b)
        tests.append(dict(comparison=f'E vs {c}',metric=met,mean_diff=float((a-b).mean()),paired_t_p=float(t.pvalue),n_seeds=len(a)))
pd.DataFrame(tests).to_csv(O+'paired_tests_across_seeds.csv',index=False)
# per-seed McNemar and bootstrap CI (seed 0)
mc=[]
for sd in seeds:
    for c in 'ABCD':
        te,Pe,_,_=preds[(sd,'E')]; _,Pc,_,_=preds[(sd,c)]; r=M.mcnemar(y[te],Pe,Pc); mc.append(dict(seed=sd,comparison=f'E vs {c}',**r))
pd.DataFrame(mc).to_csv(O+'mcnemar_per_seed.csv',index=False)
te,Pe,Pv,va=preds[(0,'E')]
rep=dict(split_info=split_info,n_labelled=len(d),class_counts=np.bincount(y).tolist(),groups=int(len(set(grp))),near_dup_pairs_merged=int(nd))
rep['seed0_E']=dict(summary={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in M.summary(y[te],Pe).items()},bootstrap95=M.boot(y[te],Pe,2000))
T_,nll=M.temp_scale(y[va],Pv); L=np.log(np.clip(Pe,1e-12,1))/T_; Ps=np.exp(L-L.max(1,keepdims=True)); Ps/=Ps.sum(1,keepdims=True)
rep['calibration_seed0_E']=dict(T=float(T_),ece_before=M.ece(y[te],Pe),ece_after=M.ece(y[te],Ps),brier_before=M.brier(y[te],Pe),brier_after=M.brier(y[te],Ps))
json.dump(rep,open(O+'seed0_report.json','w'),indent=1,default=float)
pd.DataFrame(dict(y_true=y[te],p0=Pe[:,0],p1=Pe[:,1],p2=Pe[:,2],path=d.path.values[te])).to_csv(O+'predictions_seed0_E.csv',index=False)
np.save(O+'seed0_test_idx.npy',te); import pickle; m0=STORE[(0,'E')]; torch.save(dict(state=m0[0].state_dict(),mu_c=m0[1],sd_c=m0[2],mu_s=m0[3],sd_s=m0[4]),O+'seed0_E_head.pt'); d.to_csv(O+'labelled_index.csv',index=False)
# chi-square / Cramer's V: label distribution by official split (silver train vs gold test) and by dataset split seeds
ct=pd.crosstab(d.split,d.y); chi=stats.chi2_contingency(ct); rep2=dict(official_split_vs_label=dict(table=ct.to_dict(),chi2=float(chi[0]),p=float(chi[1]),cramers_v=float(np.sqrt(chi[0]/(ct.values.sum()*(min(ct.shape)-1))))))
json.dump(rep2,open(O+'chi_square_official_split.json','w'),indent=1)
print(agg.round(3).to_string()); print(pd.DataFrame(tests).round(4).to_string()); print(rep['calibration_seed0_E'])
