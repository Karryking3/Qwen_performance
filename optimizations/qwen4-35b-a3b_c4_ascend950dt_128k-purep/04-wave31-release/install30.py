import importlib,os,torch,torch_npu
@torch.no_grad()
def install(model):
 from vllm_ascend.models.qwen4_exp import qsa,lightning_indexer
 from vllm_ascend.attention import gdn
 from wave11.pack import quantize_qsa_mxfp4
 from wave11.hnd import store_qsa_mxfp4_kv
 from wave12.conv import causal_conv1d_fn
 qsa.quantize_qsa_mxfp4=lightning_indexer.quantize_qsa_mxfp4=quantize_qsa_mxfp4
 qsa.store_qsa_mxfp4_kv=store_qsa_mxfp4_kv
 gdn.causal_conv1d_fn=causal_conv1d_fn
 for name in 'wave15.full wave17.dispatch wave18.gdn wave20.stride wave21.vec wave21.scatter wave22.qsrc.vec wave23.fixed.gdn wave25.small wave30.g'.split():
  importlib.import_module(name).mode('enable')
  print('W31 installed',name,flush=True)
 torch.npu.synchronize()
 print('W31 NZ',len(seen),os.getpid(),flush=True)
 assert len(seen)==82

seen=set()
def convert(layer):
  for key,shape in [('w13_weight',(256,1024,1024)),('w2_weight',(256,256,2048))]:
   p=getattr(layer,key,None)
   if not isinstance(p,torch.Tensor) or tuple(p.shape)!=shape or id(p) in seen:continue
   assert p.dtype==torch.uint8 and p.device.type=='npu'
   p.data=torch_npu.npu_format_cast(p.detach().transpose(1,2).contiguous(),29).transpose(1,2)
   assert 'NZ' in str(torch_npu.get_npu_format(p))
   seen.add(id(p))
