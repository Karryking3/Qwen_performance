import ctypes as C,torch,torch_npu
from pathlib import Path
root=Path(__file__).resolve().parent
lib=C.CDLL(str(root/'libq.so'))
lib.run.argtypes=[C.c_void_p]*4+[C.c_int,C.c_void_p]
lib.run.restype=None
lut=None
def quantize_qsa_mxfp4(x):
 global lut
 if x.dtype!=torch.bfloat16 or x.numel()%8192 or not x.is_contiguous() or not x.numel():
    from wave11.ref9 import quantize_qsa_mxfp4 as ref
    return ref(x)
 if lut is None:lut=torch.load(root/'lut.pt',weights_only=True).to(x.device)
 p=torch.empty((*x.shape[:-1],x.size(-1)//2),device=x.device,dtype=torch.uint8)
 s=torch.empty((*x.shape[:-1],x.size(-1)//64,2),device=x.device,dtype=torch.uint8)
 lib.run(x.data_ptr(),p.data_ptr(),s.data_ptr(),lut.data_ptr(),x.numel()//8192,torch.npu.current_stream().npu_stream)
 return p,s.view(torch.float8_e8m0fnu)

