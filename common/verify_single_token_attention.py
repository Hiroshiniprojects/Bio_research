"""Numerical check of Reviewer #2, Major comment 2 (single-token cross-attention).

Builds torch.nn.MultiheadAttention(embed_dim=256, num_heads=8, dropout=0.1, batch_first=True)
and calls it in eval mode on sequences of length 1 (query = one embedding, key = value = another).
Checks (i) softmax weights == 1, (ii) the output does not depend on the query,
(iii) the output equals W_O (W_V e_other + b_V) + b_O, i.e. a learned affine map of the other branch's embedding.
This tests the *module type and sizes* stated in the manuscript with RANDOM weights;
it is NOT an evaluation of the authors' trained BlasFuseNet (no checkpoint was available).
"""
import torch, json
torch.manual_seed(0)
D, H, B = 256, 8, 64
mha = torch.nn.MultiheadAttention(D, H, dropout=0.1, batch_first=True).eval()
e_cnn  = torch.randn(B, 1, D); e_swin = torch.randn(B, 1, D)
res = {}
with torch.no_grad():
    out, w = mha(e_cnn, e_swin, e_swin, need_weights=True, average_attn_weights=False)
    res['attn_weights_all_equal_1'] = bool(torch.allclose(w, torch.ones_like(w)))
    out2, _ = mha(torch.randn(B, 1, D), e_swin, e_swin)           # different query, same key/value
    res['output_independent_of_query_max_abs_diff'] = float((out - out2).abs().max())
    Wq, Wk, Wv = mha.in_proj_weight.chunk(3); bq, bk, bv = mha.in_proj_bias.chunk(3)
    Wo, bo = mha.out_proj.weight, mha.out_proj.bias
    lin = (e_swin.squeeze(1) @ Wv.T + bv) @ Wo.T + bo
    res['output_equals_Wo(Wv e + bv)+bo_max_abs_diff'] = float((out.squeeze(1) - lin).abs().max())
    # absorbability: concat of two such projections followed by Linear == one Linear on [e_cnn || e_swin]
    mha2 = torch.nn.MultiheadAttention(D, H, dropout=0.1, batch_first=True).eval()
    a, _ = mha(e_cnn, e_swin, e_swin); b, _ = mha2(e_swin, e_cnn, e_cnn)
    fused = torch.cat([a, b], -1).squeeze(1)                       # 512-d, as in Eq. (3)
    lin1 = torch.nn.Linear(512, 256).eval(); y1 = lin1(fused)
    Wv1, bv1 = mha.in_proj_weight[2*D:], mha.in_proj_bias[2*D:]; Wv2, bv2 = mha2.in_proj_weight[2*D:], mha2.in_proj_bias[2*D:]
    A1 = mha.out_proj.weight @ Wv1; c1 = mha.out_proj.weight @ bv1 + mha.out_proj.bias
    A2 = mha2.out_proj.weight @ Wv2; c2 = mha2.out_proj.weight @ bv2 + mha2.out_proj.bias
    # a = A1 e_swin + c1 ; b = A2 e_cnn + c2   =>  y1 = L [A1 e_swin + c1 ; A2 e_cnn + c2] + l0 = M [e_cnn ; e_swin] + m0
    L = lin1.weight; M = torch.cat([L[:, 256:] @ A2, L[:, :256] @ A1], 1)
    m0 = L[:, :256] @ c1 + L[:, 256:] @ c2 + lin1.bias
    y2 = torch.cat([e_cnn, e_swin], -1).squeeze(1) @ M.T + m0
    res['absorbed_into_single_Linear_on_concat_max_abs_diff'] = float((y1 - y2).abs().max())
    res['torch_version'] = torch.__version__
print(json.dumps(res, indent=2)); json.dump(res, open('single_token_attention_check_output.json', 'w'), indent=2)
