"""Reference Python host of the identical C ABI providers."""
import ctypes as C
import numpy as np
class View(C.Structure):
    _fields_=[("dtype",C.c_uint32),("rank",C.c_uint32),("shape",C.c_uint64*4),("generation",C.c_uint64),("bytes",C.c_uint64),("data",C.c_void_p)]
Err=C.POINTER(C.c_char);Sz=C.c_size_t;H=C.c_void_p
class API(C.Structure):
    _fields_=[("version",C.c_uint32),("size",C.c_uint32),("name",C.c_char_p),
      ("create",C.CFUNCTYPE(H,C.c_char_p,Err,Sz)),("advance",C.CFUNCTYPE(C.c_int,H,C.c_uint64,C.c_uint64,Err,Sz)),
      ("read",C.CFUNCTYPE(C.c_int,H,C.c_char_p,C.POINTER(View),Err,Sz)),
      ("bind",C.CFUNCTYPE(C.c_int,H,C.c_char_p,C.POINTER(View),Err,Sz)),("close",C.CFUNCTYPE(None,H))]
class Kernel:
    def __init__(self,library,config):
        self.lib=C.CDLL(str(library));self.lib.viva_get_module_v1.restype=C.POINTER(API)
        self.api=self.lib.viva_get_module_v1().contents
        if self.api.version!=1 or self.api.size<C.sizeof(API):raise RuntimeError("ABI mismatch")
        self.err=C.create_string_buffer(2048);self.h=self.api.create(str(config).encode(),self.err,len(self.err))
        if not self.h:raise RuntimeError(self.err.value.decode())
        self.tick=0
    def call(self,method,*args):
        self.err.value=b""
        if method(self.h,*args,self.err,len(self.err)):raise RuntimeError(self.err.value.decode())
    def bind(self,p,value,sig,generation):
        dt,shape=sig
        a=np.asarray(value,dtype=np.float64 if dt=="f64" else np.int64,order="C")
        if a.shape!=shape:raise ValueError((p,a.shape,shape))
        v=View(2 if dt=="f64" else 1,len(shape),(C.c_uint64*4)(*shape,*([0]*(4-len(shape)))),generation,a.nbytes,a.ctypes.data)
        self.call(self.api.bind,p.encode(),C.byref(v))
    def advance(self,begin,end):
        self.call(self.api.advance,begin,end); self.tick=end
    def read(self,p,sig):
        dt,shape=sig;v=View();self.call(self.api.read,p.encode(),C.byref(v))
        if v.dtype!=(2 if dt=="f64" else 1) or tuple(v.shape[:v.rank])!=shape or v.generation!=self.tick or v.bytes!=8*int(np.prod(shape)) or not v.data:raise RuntimeError("invalid read view")
        a=np.ctypeslib.as_array(C.cast(v.data,C.POINTER(C.c_double if dt=="f64" else C.c_int64)),shape=(int(np.prod(shape)),)).copy()
        return a.reshape(shape) if shape else a[0].item()
    def close(self):
        if self.h:self.api.close(self.h);self.h=None
