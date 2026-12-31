"""Quantitative XAI helpers. NOT RUN ON THE STUDY MODEL. Smoke-tested on synthetic maps/model only.
border_ratio: mean attention in an outer frame / mean attention inside; peak_outside_centre: whether argmax lies in the outer frame.
deletion_insertion: model(x)->softmax prob of target class; pixels removed/added in order of decreasing map value.
"""
import numpy as np, torch
def border_ratio(m, frac=0.15):
    h, w = m.shape; b = int(round(min(h, w) * frac)); mask = np.zeros_like(m, bool); mask[:b] = mask[-b:] = True; mask[:, :b] = mask[:, -b:] = True
    return float(m[mask].mean() / max(m[~mask].mean(), 1e-12)), bool(mask.flat[np.argmax(m)])
@torch.no_grad()
def deletion_insertion(model, x, heat, target, steps=20, fill=0.0):
    """x: (1,C,H,W) tensor; heat: (H,W) numpy. Returns (deletion_auc, insertion_auc), lower/higher is better respectively."""
    order = np.argsort(-heat.flatten()); n = len(order); H, W = heat.shape
    base = torch.full_like(x, fill); dels, inss = [], []
    for s in range(steps + 1):
        k = int(n * s / steps); idx = torch.from_numpy(order[:k]); m = torch.zeros(H * W); m[idx] = 1; m = m.view(1, 1, H, W)
        dels.append(torch.softmax(model(x * (1 - m) + base * m), 1)[0, target].item()); inss.append(torch.softmax(model(base * (1 - m) + x * m), 1)[0, target].item())
    t = np.linspace(0, 1, steps + 1); return float(np.trapezoid(dels, t)), float(np.trapezoid(inss, t))
