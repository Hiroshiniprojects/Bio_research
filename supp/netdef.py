import torch, torch.nn as nn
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
