"""TracePair independent driver implementation. No torch, no network, no model download."""
import argparse, ctypes as c, hashlib, json, os, struct, time
from pathlib import Path
from infer import fixture

PTX = r"""
.version 7.0
.target sm_75
.address_size 64
.visible .entry dense(
    .param .u64 X, .param .u64 W, .param .u64 B, .param .u64 Y,
    .param .u32 K, .param .u32 N, .param .u32 Relu)
{
    .reg .pred %p<3>;
    .reg .b32 %r<18>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0,[X];
    ld.param.u64 %rd1,[W];
    ld.param.u64 %rd2,[B];
    ld.param.u64 %rd3,[Y];
    ld.param.u32 %r0,[K];
    ld.param.u32 %r1,[N];
    ld.param.u32 %r2,[Relu];
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x;
    mov.u32 %r5,%tid.x;
    mad.lo.u32 %r6,%r3,%r4,%r5;
    div.u32 %r7,%r6,%r1;
    setp.ge.u32 %p0,%r7,256;
    @%p0 bra DONE;
    rem.u32 %r8,%r6,%r1;
    mul.wide.u32 %rd4,%r8,4;
    add.u64 %rd5,%rd2,%rd4;
    ld.global.f32 %f0,[%rd5];
    mov.u32 %r9,0;
LOOP:
    mad.lo.u32 %r10,%r7,%r0,%r9;
    mad.lo.u32 %r11,%r8,%r0,%r9;
    mul.wide.u32 %rd6,%r10,4;
    mul.wide.u32 %rd7,%r11,4;
    add.u64 %rd8,%rd0,%rd6;
    add.u64 %rd9,%rd1,%rd7;
    ld.global.f32 %f1,[%rd8];
    ld.global.f32 %f2,[%rd9];
    fma.rn.f32 %f0,%f1,%f2,%f0;
    add.u32 %r9,%r9,1;
    setp.lt.u32 %p1,%r9,%r0;
    @%p1 bra LOOP;
    setp.ne.u32 %p2,%r2,0;
    @%p2 max.f32 %f0,%f0,0f00000000;
    mul.wide.u32 %rd10,%r6,4;
    add.u64 %rd11,%rd3,%rd10;
    st.global.f32 [%rd11],%f0;
DONE:
    ret;
}
"""

def pack(tensor):
    vals=[v for row in tensor for v in row] if isinstance(tensor[0],list) else tensor
    return struct.pack('<%df'%len(vals),*vals)

def run():
    values=[pack(t) for t in fixture()]
    if list(map(len,values))!=[32768,8192,256,1024,16]:raise ValueError('fixture shape changed')
    lib=c.WinDLL('nvcuda.dll') if os.name=='nt' else c.CDLL('libcuda.so.1')
    p=c.c_void_p
    def call(name,*args):
        code=getattr(lib,name)(*args)
        if code:raise RuntimeError('%s returned %d'%(name,code))
    name=c.create_string_buffer(160)
    ctx,mod,kernel=p(),p(),p()
    call('cuInit',0)
    call('cuDeviceGetName',name,160,0)
    call('cuCtxCreate_v2',c.byref(ctx),0,0)
    try:
        call('cuModuleLoadData',c.byref(mod),c.c_char_p(PTX.encode('ascii')))
        call('cuModuleGetFunction',c.byref(kernel),mod,c.c_char_p(b'dense'))
        buffers=[]
        for b in values+[bytes(256*64*4),bytes(256*4*4)]:
            ptr=c.c_uint64()
            call('cuMemAlloc_v2',c.byref(ptr),c.c_size_t(len(b)))
            call('cuMemcpyHtoD_v2',ptr,c.c_char_p(b),c.c_size_t(len(b)))
            buffers.append(ptr)
        def dense(x,w,b,y,k,n,relu):
            args=[buffers[i] for i in (x,w,b,y)]+[c.c_uint(q) for q in (k,n,relu)]
            params=(p*len(args))(*(c.addressof(q) for q in args))
            call('cuLaunchKernel',kernel,(256*n)//128,1,1,128,1,1,0,p(),params,p())
        start=time.perf_counter()
        dense(0,1,2,5,32,64,1)
        dense(5,3,4,6,64,4,0)
        call('cuCtxSynchronize')
        elapsed=(time.perf_counter()-start)*1000
        out=(c.c_float*1024)()
        call('cuMemcpyDtoH_v2',c.byref(out),buffers[6],c.c_size_t(c.sizeof(out)))
        return dict(schema=1,workload='tracepair-mlp-v1',fixture_sha256=hashlib.sha256(b''.join(values)).hexdigest(),
                    device=name.value.decode(),backend='cuda-driver',logits=[out[i:i+4] for i in range(0,1024,4)],elapsed_ms=elapsed)
    finally:
        call('cuCtxDestroy_v2',ctx)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.parse_args().out.write_text(json.dumps(run(),allow_nan=False)+'\n',encoding='utf8')
