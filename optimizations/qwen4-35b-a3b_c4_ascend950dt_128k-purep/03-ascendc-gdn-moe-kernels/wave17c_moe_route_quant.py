import torch,torch_npu,statistics
torch.manual_seed(17)
torch.npu.set_device(0)
def route(mode):
 return torch_npu.npu_moe_init_routing_v2(x,ids,active_num=n*8,expert_num=256,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,256],quant_mode=mode)
def base():
 y,i,c,_=route(-1)
 z,s=torch_npu.npu_dynamic_mx_quant(y,dst_type=torch_npu.float4_e2m1fn_x2,scale_alg=0)
 return z,i,c,s
def fused():return route(9)
for n in (8192,8191):
 x=torch.randn(n,2048,device='npu',dtype=torch.bfloat16)
 ids=torch.rand(n,256,device='npu').topk(8).indices.int()
 a,b=base(),fused()
 print(n,[(u.shape,u.dtype,v.shape,v.dtype) for u,v in zip(a,b)],flush=True)
 def raw(x):return x.view(torch.uint8).reshape(-1)
 print('diff',[(raw(u)!=raw(v)).sum().item() if raw(u).shape==raw(v).shape else -1 for u,v in zip(a,b)],flush=True)
 for fn in (base,fused):
  ev=[torch.npu.Event(enable_timing=True) for _ in range(41)]
  for e in ev:e.record();fn()
  torch.npu.synchronize()
  print(n,fn.__name__,statistics.median(a.elapsed_time(b) for a,b in zip(ev,ev[1:])),flush=True)
