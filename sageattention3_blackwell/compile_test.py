import torch
from flash_attn.utils.benchmark import benchmark_forward
#from sageattn3 import sageattn3_blackwell
from output.sageattn3 import sageattn3_blackwell, sageattn3_with_window
from output.sageattn3.api import preprocess_qkv, scale_and_quant_fp4, scale_and_quant_fp4_permute, scale_and_quant_fp4_transpose, blockscaled_fp4_attn
from output import fp4attn_cuda
import argparse
from flash_attn import flash_attn_func
from sageattention import sageattn,sag_attention_with_window
parser = argparse.ArgumentParser(description='Benchmark SageAttention3')
parser.add_argument('--dtype', type=str, default='fp16', choices=['fp16', 'bf16'], help='数据类型（fp16 或 bf16）')
parser.add_argument('--batch_size', type=int, default=1, help='批次大小')
parser.add_argument('--num_heads', type=int, default=64, help='头部数量')
parser.add_argument('--head_dim', type=int, default=128, help='头部维度')
args = parser.parse_args()

head = args.num_heads
batch = args.batch_size
headdim = args.head_dim
dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float16

if headdim >= 256:
    print(f"错误：SageAttention3 仅支持 head_dim < 256，但实际得到 {headdim}")
    exit(1)

print(f"SageAttention3 基准测试")
print(f"dtype: {args.dtype}")
print(f"batch: {batch}, head: {head}, headdim: {headdim}")

is_causal = False
print(f"is_causal: {is_causal}")
wl, wr = -1, -1
for seq_len in {1024, 2048, 4096, 8192, 16384, 32768}:
    flops = 4 * head * batch * headdim * seq_len * seq_len // (2 if is_causal else 1)
    # SageAttention3 expects (batch_size, head_num, seq_len, head_dim)
    q = torch.randn(batch, head, seq_len, headdim, dtype=dtype, device="cuda")
    k = torch.randn(batch, head, seq_len, headdim, dtype=dtype, device="cuda")
    v = torch.randn(batch, head, seq_len, headdim, dtype=dtype, device="cuda")
    per_block_mean = False
    q, k, v, delta_s = preprocess_qkv(q, k, v, per_block_mean)
    qlist = scale_and_quant_fp4(q)
    klist = scale_and_quant_fp4_permute(k)
    vlist = scale_and_quant_fp4_transpose(v)
    softmax_scale = (qlist[0].shape[-1] * 2) ** (-0.5)
    is_bf16 = q.dtype == torch.bfloat16
    window_size_left = -1
    window_size_right = -1
    use_window = False
    KL = k.size(2)
    fp4attn_cuda.fwd(qlist[0], klist[0], vlist[0], qlist[1], klist[1], vlist[1], delta_s, KL, None, softmax_scale, is_causal, per_block_mean, is_bf16, window_size_left, window_size_right, use_window)
    #sageattn3_blackwell(q, k, v, is_causal=is_causal,per_block_mean = False)

    for i in range(15):
        _, time = benchmark_forward(fp4attn_cuda.fwd, qlist[0], klist[0], vlist[0], qlist[1], klist[1], vlist[1], delta_s, KL, None, softmax_scale, is_causal, per_block_mean, is_bf16, window_size_left, window_size_right, use_window, repeats=100, verbose=False, desc='SageAttention3')
        print(f'{seq_len} flops:{flops/time.mean*1e-12}')
        # sageattn(q, k, v, qk_quant_gran="per_warp", pv_accum_dtype="fp32",smooth_v=True)
        # _, time = benchmark_forward(sageattn, q, k, v, is_causal=is_causal,qk_quant_gran="per_warp", pv_accum_dtype="fp32",smooth_v=True, repeats=100, verbose=False, desc='sageattn')
        # print(f'sageattn {seq_len} flops:{flops/time.mean*1e-12}')
        # q = q.transpose(1, 2)
        # k = k.transpose(1, 2)
        # v = v.transpose(1, 2)
        # flash_attn_func(q, k, v,window_size=(wl,wr))
        # _, time = benchmark_forward(flash_attn_func, q, k, v, repeats=100, verbose=False, desc='flash_attn_func')
        # q = q.transpose(1, 2)
        # k = k.transpose(1, 2)
        # v = v.transpose(1, 2)
        # print(f'flash_attn_func {seq_len} flops:{flops/time.mean*1e-12}')