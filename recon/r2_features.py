"""R2: frozen ImageNet-21k ConvNeXt-Base / Swin-Base pooled features (224x224) for the byte-unique Roboflow files."""
import numpy as np, pandas as pd, torch, timm
from PIL import Image
torch.set_num_threads(4)
O='outputs/recon/'
r=pd.read_csv(O+'roboflow_index_all_files.csv'); u=r.drop_duplicates('sha').reset_index(drop=True)
cnn=timm.create_model('convnext_base.fb_in22k',pretrained=True,num_classes=0).eval()
swin=timm.create_model('swin_base_patch4_window7_224.ms_in22k',pretrained=True,num_classes=0).eval()
mean=np.array([0.485,0.456,0.406],'f'); std=np.array([0.229,0.224,0.225],'f')
def load(p):
    a=np.asarray(Image.open(p).convert('RGB').resize((224,224),Image.BICUBIC),'f')/255.
    return torch.from_numpy(((a-mean)/std).transpose(2,0,1))
FC,FS=[],[]
with torch.no_grad():
    for i in range(0,len(u),32):
        x=torch.stack([load(p) for p in u.path[i:i+32]]); FC.append(cnn(x).numpy()); FS.append(swin(x).numpy())
        if i%640==0: print(i,len(u),flush=True)
np.save(O+'rf_feat_cnn.npy',np.concatenate(FC)); np.save(O+'rf_feat_swin.npy',np.concatenate(FS)); u.to_csv(O+'rf_feat_index.csv',index=False); print('done')
