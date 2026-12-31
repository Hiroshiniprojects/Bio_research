"""Five-configuration ablation under ONE protocol (A single ConvNeXt-B, B single Swin-B, C concat, D unidirectional cross-attn, E bidirectional cross-attn).
NOT RUN for the manuscript: it needs the study dataset, split lists and a GPU. `--dry_run` uses tiny random backbones and synthetic tensors to check the code path only.
Hyper-parameters below follow the manuscript (focal loss gamma=2, AdamW, cosine warm restarts, batch 4, early stopping patience 15 on val macro-F1);
learning rate, T0, weight decay and class weights are NOT stated reliably in the manuscript -> set them from the authors' training log.
"""
import argparse, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
class Branch(nn.Module):
    def __init__(s, name, dry):
        super().__init__()
        if dry: s.b = nn.Sequential(nn.Conv2d(3, 8, 4, 4), nn.AdaptiveAvgPool2d(1), nn.Flatten()); d = 8
        else:
            import timm
            s.b = timm.create_model('convnext_base.fb_in22k' if name == 'cnn' else 'swin_base_patch4_window7_224.ms_in22k', pretrained=True, num_classes=0); d = s.b.num_features
        s.proj = nn.Linear(d, 256)
    def forward(s, x): return s.proj(s.b(x))
class Net(nn.Module):
    def __init__(s, cfg, dry=False):
        super().__init__(); s.cfg = cfg
        s.cnn = Branch('cnn', dry) if cfg in 'ACDE' else None; s.swin = Branch('swin', dry) if cfg in 'BCDE' else None
        if cfg in 'DE': s.a1 = nn.MultiheadAttention(256, 8, dropout=0.1, batch_first=True)
        if cfg == 'E': s.a2 = nn.MultiheadAttention(256, 8, dropout=0.1, batch_first=True)
        din = 256 if cfg in 'AB' else (512 if cfg in 'CE' else 512)
        s.head = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, 3))
    def forward(s, x):
        c = s.cnn(x) if s.cnn else None; w = s.swin(x) if s.swin else None
        if s.cfg == 'A': z = c
        elif s.cfg == 'B': z = w
        elif s.cfg == 'C': z = torch.cat([c, w], 1)
        elif s.cfg == 'D': z = torch.cat([c, s.a1(c[:, None], w[:, None], w[:, None])[0][:, 0]], 1)   # CNN queries Swin only; CNN embedding kept
        else: z = torch.cat([s.a1(c[:, None], w[:, None], w[:, None])[0][:, 0], s.a2(w[:, None], c[:, None], c[:, None])[0][:, 0]], 1)
        return s.head(z)
def focal(lg, y, g=2.0, w=None):
    ce = F.cross_entropy(lg, y, weight=w, reduction='none'); pt = torch.exp(-ce); return ((1 - pt) ** g * ce).mean()
def macro_f1(y, p):
    f = []
    for k in range(3):
        tp = ((p == k) & (y == k)).sum(); pr = tp / max((p == k).sum(), 1); rc = tp / max((y == k).sum(), 1); f.append(2 * pr * rc / max(pr + rc, 1e-12))
    return float(np.mean(f))
def run(cfg, loaders, dry, lr, wd, epochs, patience, seed, dev):
    torch.manual_seed(seed); m = Net(cfg, dry).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10); best, bad, state = -1, 0, None
    for ep in range(epochs):
        m.train()
        for x, y in loaders['train']:
            opt.zero_grad(); focal(m(x.to(dev)), y.to(dev)).backward(); opt.step()
        sch.step(); m.eval(); ps, ys = [], []
        with torch.no_grad():
            for x, y in loaders['val']: ps.append(m(x.to(dev)).argmax(1).cpu()); ys.append(y)
        f = macro_f1(torch.cat(ys).numpy(), torch.cat(ps).numpy())
        if f > best: best, bad, state = f, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state); m.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in loaders['test']: P.append(torch.softmax(m(x.to(dev)), 1).cpu()); Y.append(y)
    P = torch.cat(P).numpy(); Y = torch.cat(Y).numpy(); n = sum(p.numel() for p in m.parameters())
    return P, Y, best, n
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dry_run', action='store_true'); ap.add_argument('--lr', type=float, required=False, default=1e-5)
    ap.add_argument('--wd', type=float, default=0.01); ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--patience', type=int, default=15); ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert a.dry_run, 'Real runs: add dataset loaders for the authors\' split files (train/val/test) here. This script intentionally has no dataset code.'
    g = torch.Generator().manual_seed(0); mk = lambda n: torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(n, 3, 64, 64, generator=g), torch.randint(0, 3, (n,), generator=g)), batch_size=4)
    L = {'train': mk(24), 'val': mk(12), 'test': mk(12)}; res = {}
    for cfg in 'ABCDE':
        P, Y, f, n = run(cfg, L, True, a.lr, a.wd, a.epochs, a.patience, 0, dev); res[cfg] = dict(val_macro_f1=f, params=n, test_n=len(Y))
    print(json.dumps(res, indent=1)); print('DRY RUN ONLY: synthetic tensors, tiny backbones; these numbers mean nothing.')
