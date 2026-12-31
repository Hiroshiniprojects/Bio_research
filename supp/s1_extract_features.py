"""S1 step 1: frozen ImageNet-21k ConvNeXt-Base and Swin-Base pooled features for the public Kromp dataset (224x224, ImageNet normalisation)."""
import sys, numpy as np, pandas as pd, torch, timm
from PIL import Image
torch.set_num_threads(4)
D=__import__('os').environ.get('BFN_DATA','data').rstrip('/')+'/'
d=pd.read_csv(D+'kromp_meta.csv').drop_duplicates('path').reset_index(drop=True)
cnn=timm.create_model('convnext_base.fb_in22k',pretrained=True,num_classes=0).eval()
swin=timm.create_model('swin_base_patch4_window7_224.ms_in22k',pretrained=True,num_classes=0).eval()
mean=np.array([0.485,0.456,0.406],'f'); std=np.array([0.229,0.224,0.225],'f')
def load(p):
    a=np.asarray(Image.open(p).convert('RGB').resize((224,224),Image.BICUBIC),'f')/255.
    return torch.from_numpy(((a-mean)/std).transpose(2,0,1))
FC,FS=[],[]
with torch.no_grad():
    for i in range(0,len(d),16):
        x=torch.stack([load(p) for p in d.path[i:i+16]]); FC.append(cnn(x).numpy()); FS.append(swin(x).numpy())
        if i%320==0: print(i,flush=True)
np.save(D+'feat_cnn.npy',np.concatenate(FC)); np.save(D+'feat_swin.npy',np.concatenate(FS)); d.to_csv(D+'feat_index.csv',index=False); print('done')
