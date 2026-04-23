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

B, T, H, D = 1, 73920, 20, 128
q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
v = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16)
q = q.transpose(1, 2)
k = k.transpose(1, 2)
v = v.transpose(1, 2)
out_sag3 = sageattn3_blackwell(q,k,v,per_block_mean = False)
out_sag3 = sageattn3_blackwell(q,k,v,per_block_mean = False)
