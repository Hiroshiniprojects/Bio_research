"""S1 step 3: Grad-CAM (ConvNeXt last stage) and Swin Attention Aggregator (last stage, head-averaged, received-attention sum) for the seed-0 model E.
Good-class examples (correct + misclassified), Bad/Fair examples, and quantitative metrics over the whole seed-0 test set."""
import sys, json, numpy as np, pandas as pd, torch, torch.nn.functional as F, timm
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0,'common')
from xai_quantification import border_ratio
torch.set_num_threads(4)
O='outputs/supp/'
exec(open('supp/netdef.py').read())
ck=torch.load(O+'seed0_E_head.pt',weights_only=False); head=Net('E'); head.load_state_dict(ck['state']); head.eval()
d=pd.read_csv(O+'labelled_index.csv'); te=np.load(O+'seed0_test_idx.npy'); P=pd.read_csv(O+'predictions_seed0_E.csv')
cnn=timm.create_model('convnext_base.fb_in22k',pretrained=True,num_classes=0).eval(); swin=timm.create_model('swin_base_patch4_window7_224.ms_in22k',pretrained=True,num_classes=0).eval()
mean=np.array([0.485,0.456,0.406],'f'); std=np.array([0.229,0.224,0.225],'f')
def load(p):
    im=Image.open(p).convert('RGB').resize((224,224),Image.BICUBIC); a=np.asarray(im,'f')/255.
    return torch.from_numpy(((a-mean)/std).transpose(2,0,1))[None],np.asarray(im)
# capture last-stage swin attention probabilities
cap={}
last=swin.layers[-1]
for b in last.blocks:
    b.attn.fused_attn=False
    b.attn.attn_drop.register_forward_hook(lambda m,i,o: cap.setdefault('a',[]).append(i[0].detach()))
fm={}
cnn.stages[-1].register_forward_hook(lambda m,i,o: fm.__setitem__('f',o))
def explain(path,target=None):
    x,raw=load(path); cap['a']=[]
    c_feat=cnn.forward_head(cnn.forward_features(x),pre_logits=True)   # grad flows through stages
    fmap=fm['f']; fmap.retain_grad()
    with torch.no_grad(): sf=swin(x)
    c_in=(c_feat.detach().numpy()-ck['mu_c'])/ck['sd_c']
    c_t=((c_feat-torch.tensor(ck['mu_c'],dtype=torch.float32))/torch.tensor(ck['sd_c'],dtype=torch.float32))
    s_t=torch.tensor((sf.numpy()-ck['mu_s'])/ck['sd_s'],dtype=torch.float32)
    lg=head(c_t,s_t); pred=int(lg.argmax(1)); tgt=pred if target is None else target
    cnn.zero_grad(); lg[0,tgt].backward()
    g=fmap.grad[0]; w=g.mean((1,2)); cam=F.relu((w[:,None,None]*fmap[0].detach()).sum(0)); cam=cam/(cam.max()+1e-9)
    cam=F.interpolate(cam[None,None],size=(224,224),mode='bilinear',align_corners=False)[0,0].numpy()
    a=cap['a'][-1].mean(1)[0]            # (N,N) head-averaged, last block of last stage
    sw=a.sum(0).reshape(7,7); sw=sw/sw.max(); sw=F.interpolate(sw[None,None],size=(224,224),mode='bilinear',align_corners=False)[0,0].numpy()
    prob=torch.softmax(lg,1)[0].detach().numpy(); return raw,cam,sw,pred,prob
names=['Good','Fair','Bad']
# quantitative over the entire seed-0 test set
rows=[]
for i,(p,yt) in enumerate(zip(P.path,P.y_true)):
    raw,cam,sw,pred,prob=explain(p)
    br_c,pk_c=border_ratio(cam); br_s,pk_s=border_ratio(sw); cen=cam[56:168,56:168].sum()/cam.sum()
    rows.append(dict(path=p,y_true=int(yt),y_pred=pred,conf=float(prob.max()),gradcam_border_ratio=br_c,gradcam_peak_in_border=pk_c,gradcam_centre_mass=float(cen),swin_border_ratio=br_s,swin_peak_in_border=pk_s))
    if i%50==0: print(i,len(P),flush=True)
Q=pd.DataFrame(rows); Q.to_csv(O+'xai_quantitative_per_image.csv',index=False)
summ=dict(n=len(Q),gradcam_border_ratio_mean=float(Q.gradcam_border_ratio.mean()),gradcam_peak_in_border_frac=float(Q.gradcam_peak_in_border.mean()),gradcam_centre_mass_mean=float(Q.gradcam_centre_mass.mean()),
          swin_border_ratio_mean=float(Q.swin_border_ratio.mean()),swin_peak_in_border_frac=float(Q.swin_peak_in_border.mean()),
          by_class={names[k]:dict(n=int((Q.y_true==k).sum()),gradcam_border_ratio=float(Q[Q.y_true==k].gradcam_border_ratio.mean()),swin_border_ratio=float(Q[Q.y_true==k].swin_border_ratio.mean()),swin_peak_in_border=float(Q[Q.y_true==k].swin_peak_in_border.mean())) for k in range(3)})
json.dump(summ,open(O+'xai_quantitative_summary.json','w'),indent=1); print(summ)
# figures: Good-class correct and misclassified, plus Fair/Bad
def panel(sel,title,fn):
    n=len(sel); fig,ax=plt.subplots(n,3,figsize=(7.5,2.5*n))
    ax=np.atleast_2d(ax)
    for r,(_,row) in enumerate(sel.iterrows()):
        raw,cam,sw,pred,prob=explain(row.path)
        ax[r,0].imshow(raw); ax[r,0].set_title(f'true {names[int(row.y_true)]} / pred {names[pred]} ({prob.max()*100:.1f}%)',fontsize=7)
        ax[r,1].imshow(raw); ax[r,1].imshow(cam,cmap='jet',alpha=.45); ax[r,1].set_title('Grad-CAM (ConvNeXt)',fontsize=7)
        ax[r,2].imshow(raw); ax[r,2].imshow(sw,cmap='jet',alpha=.45); ax[r,2].set_title('Swin Attention Aggregator',fontsize=7)
        for a in ax[r]: a.axis('off')
    fig.suptitle(title,fontsize=9); fig.tight_layout(); fig.savefig(O+fn,dpi=160); plt.close(fig)
Q['file']=Q.path.str.split('/').str[-1]
good_ok=Q[(Q.y_true==0)&(Q.y_pred==0)].sort_values('conf',ascending=False).head(3)
good_bad=Q[(Q.y_true==0)&(Q.y_pred!=0)].sort_values('conf',ascending=False).head(3)
fair=Q[(Q.y_true==1)&(Q.y_pred==1)].head(2); bad=Q[(Q.y_true==2)].head(2)
panel(good_ok,'Good class – correctly classified (seed-0 test set, supplementary Kromp experiment)','xai_good_correct.png')
panel(good_bad,'Good class – misclassified (seed-0 test set)','xai_good_misclassified.png')
panel(pd.concat([fair,bad]),'Fair (correct) and Bad class examples','xai_fair_bad.png')
json.dump(dict(good_ok=good_ok.file.tolist(),good_bad=good_bad.file.tolist(),fair=fair.file.tolist(),bad=bad.file.tolist()),open(O+'xai_selected_files.json','w'))
print('done')
