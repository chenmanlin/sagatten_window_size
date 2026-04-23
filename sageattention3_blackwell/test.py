import torch
import math
#from flash_attn import flash_attn_func
import torch
import torch.nn.functional as F
from einops import repeat
from einops import rearrange
from output.sageattn3 import sageattn3_blackwell
from output.sageattn3 import sageattn3_with_window
from sageattention import sag_attention_with_window
from sageattention import sageattn
import time


def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(-1, -1),  # -1 means infinite window size
    query_padding_mask=None,
    key_padding_mask=None,
    device=None,
    key_leftpad=None,
):
    row_idx = rearrange(torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1")
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    if window_size[0] < 0:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        return torch.logical_or(
            col_idx > torch.minimum(row_idx + sk - sq + window_size[1], sk),
            col_idx < row_idx + sk - sq - window_size[0],
        )


def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    key_leftpad=None,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k: (batch_size, seqlen_k, nheads_k, head_dim)
        v: (batch_size, seqlen_k, nheads_k, head_dim)
        query_padding_mask: (batch_size, seqlen_q)
        key_padding_mask: (batch_size, seqlen_k)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        dropout_p: float
        dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k)
        causal: whether to apply causal masking
        window_size: (int, int), left and right window size
        upcast: whether to cast all inputs to fp32, do all computation in fp32, then cast
            output back to fp16/bf16.
        reorder_ops: whether to change the order of operations (scaling k instead of scaling q, etc.)
            without changing the math. This is to estimate the numerical error from operation
            reordering.
    Output:
        output: (batch_size, seqlen_q, nheads, head_dim)
        attention: (batch_size, nheads, seqlen_q, seqlen_k), softmax after dropout
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))
    if softcap > 0:
        scores = scores / softcap
        scores = scores.tanh()
        scores = scores * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            q.device,
            key_leftpad=key_leftpad,
        )
        import pdb; pdb.set_trace()
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    attention = torch.softmax(scores, dim=-1).to(v.dtype)
    # Some rows might be completely masked out so we fill them with zero instead of NaN
    if window_size[0] >= 0 or window_size[1] >= 0:
        attention = attention.masked_fill(torch.all(local_mask, dim=-1, keepdim=True), 0.0)
    # We want to mask here so that the attention matrix doesn't have any NaNs
    # Otherwise we'll get NaN in dV
    if query_padding_mask is not None:
        attention = attention.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
    dropout_scaling = 1.0 / (1 - dropout_p)
    # attention_drop = attention.masked_fill(~dropout_mask, 0.0) * dropout_scaling
    # output = torch.einsum('bhts,bshd->bthd', attention_drop , v)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)

def _prepare(t1, t2):
    assert t1.shape == t2.shape, f"shape mismatch {t1.shape} vs {t2.shape}"
    t1 = t1.detach().float().reshape(-1)
    t2 = t2.detach().float().reshape(-1)
    return t1, t2


def cosine_similarity(t1, t2, eps=1e-8):
    t1, t2 = _prepare(t1, t2)
    return torch.dot(t1, t2) / (torch.norm(t1) * torch.norm(t2) + eps)

def relative_l1(t1, t2, eps=1e-8):
    t1, t2 = _prepare(t1, t2)
    return torch.sum(torch.abs(t1 - t2)) / (torch.sum(torch.abs(t1)) + eps)


def rmse(t1, t2):
    t1, t2 = _prepare(t1, t2)
    return torch.sqrt(torch.mean((t1 - t2) ** 2))


def relative_rmse(t1, t2, eps=1e-8):
    return rmse(t1, t2) / (torch.mean(torch.abs(t1)) + eps)
torch.manual_seed(0)
B, T, H, D = 1, 73920, 20, 128
#B, T, H, D = 1, 52726, 24, 128
#B, T, H, D = 1, 10560, 20, 128
wl, wr = 10560, 10560
# B, T, H, D = 1, 224, 2, 128
# wl, wr = 64, 64
#wl, wr = -1, -1
# B, T, H, D = 1, 8, 2, 64
# wl, wr = 2, 2
#wl, wr = -1, -1
# q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
# k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
# v = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
# q = q.transpose(1, 2)
# k = k.transpose(1, 2)
# v = v.transpose(1, 2)
# out_sag3 = sageattn3_blackwell(q,k,v,per_block_mean = False)
for i in range(2):
    if torch.cuda.is_available():
            torch.cuda.synchronize()
    t_post= time.perf_counter()
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
    # out_flash = flash_attn_func(
    #     q, k, v,
    #     window_size=(wl, wr),
    #     causal=False,
    #     dropout_p=0.0
    # )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_post = time.perf_counter() - t_post
    print(f"flash_attn_func: {t_post*1000:.3f} ms")
    # out_sdpa,attention = attention_ref(
    #     q, k, v,
    #     window_size=(wl, wr),
    #     causal=False,
    #     dropout_p=0.0
    # )
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_post= time.perf_counter()
    out_sag3 = sageattn3_with_window(q,k,v, window_size=(wl,wr))
    #out_sag3 = sageattn3_blackwell(q,k,v,per_block_mean = False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_post = time.perf_counter() - t_post
    print(f"sag_attention3_with_window: {t_post*1000:.3f} ms")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_post= time.perf_counter()
    out_sag2 = sag_attention_with_window(q, k, v, window_size=(wl,wr),qk_quant_gran="per_warp", pv_accum_dtype="fp32+fp16",smooth_v=True)
    #out_sag2 = sageattn(q, k, v, qk_quant_gran="per_warp", pv_accum_dtype="fp32",smooth_v=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_post = time.perf_counter() - t_post
    print(f"sag_attention2_with_window: {t_post*1000:.3f} ms")
    out_sag2 = out_sag2.transpose(1, 2).contiguous()
    out_sag3 = out_sag3.transpose(1, 2).contiguous()
    cos = cosine_similarity(out_sag3, out_sag2).item()
    l1  = relative_l1(out_sag3, out_sag2).item()
    e   = rmse(out_sag3, out_sag2).item()

    print(f"  Cosine Similarity : {cos:.6f}")
    print(f"  Relative L1 Error : {l1:.6e}")
    print(f"  RMSE              : {e:.6e}")
    print(f"  Cosine Similarity : {cos:.6f}")

