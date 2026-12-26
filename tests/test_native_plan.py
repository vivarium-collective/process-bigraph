from dataclasses import replace
from pathlib import Path
import csv,subprocess,shutil
import pytest
import process_bigraph.native as native
from process_bigraph.native import NativePlan,Module,Wire,Observation,compile_host,execute

MOCK=r'''
#include "viva_module.h"
#include <stdlib.h>
#include <string.h>
typedef struct {int64_t value; uint64_t tick; int producer;} S;
static void *create(const char *cfg,char *e,size_t n){S*s=calloc(1,sizeof(S));s->producer=!!*cfg;return s;}
static int advance(void*o,uint64_t begin,uint64_t end,char*e,size_t n){S*s=o;if(s->tick!=begin)return 1;s->tick=end;s->value=s->producer?(int64_t)end:s->value*2;return 0;}
static int read(void*o,const char*p,viva_view*v,char*e,size_t n){S*s=o;memset(v,0,sizeof(*v));v->dtype=VIVA_I64;v->generation=s->tick;v->bytes=8;v->data=&s->value;return 0;}
static int bind(void*o,const char*p,const viva_view*v,char*e,size_t n){S*s=o;if(v->dtype!=VIVA_I64||v->rank!=0||v->bytes!=8)return 1;s->value=*(const int64_t*)v->data;return 0;}
static void close_(void*o){free(o);}
static const viva_module_v1 api={1,sizeof(viva_module_v1),"mock",create,advance,read,bind,close_};
const viva_module_v1*viva_get_module_v1(void){return &api;}
'''
@pytest.fixture
def native_plan(tmp_path):
    if not shutil.which("gcc") or not shutil.which("g++"):pytest.skip("native toolchain missing")
    src=tmp_path/"mock.c";src.write_text(MOCK);lib=tmp_path/"mock.so"
    subprocess.run(["gcc","-std=c11","-shared","-fPIC",str(src),"-I",str(Path(native.__file__).parent),"-o",str(lib)],check=True)
    cfg=tmp_path/"init";cfg.touch()
    t=("i64",())
    a=Module("a","process",str(lib),str(cfg),{},{"x":t})
    b=Module("b","step",str(lib),"",{"x":t},{"y":t})
    return NativePlan("mock",3,4,(b,a),(Wire("a","x","b","x","current"),),(Observation("y","b","y"),))

def test_native_abi_c_module(native_plan,tmp_path):
    assert [m.id for m in native_plan.validated_order()]==["a","b"]
    result=execute(compile_host(tmp_path/"host"),native_plan,tmp_path/"run")
    rows=list(csv.DictReader(result.open()))
    assert [int(x["y"]) for x in rows]==[6,12,18,24]

def test_native_wire_rejects_shape(native_plan):
    b,a=native_plan.modules
    invalid=replace(native_plan,modules=(replace(b,inputs={"x":("f64",())}),a))
    with pytest.raises(ValueError,match="wire mismatch"):invalid.to_text()

def test_native_unbound_input_rejected(native_plan):
    with pytest.raises(ValueError,match="unbound"):replace(native_plan,wires=()).to_text()

def test_native_multiple_writer_rejected(native_plan):
    with pytest.raises(ValueError,match="multiple writers"):replace(native_plan,wires=native_plan.wires*2).to_text()

def test_native_bad_phase_rejected(native_plan):
    with pytest.raises(ValueError,match="wrong wire epoch"):replace(native_plan,wires=(replace(native_plan.wires[0],epoch="previous"),)).to_text()

def test_native_step_cycle_rejected(native_plan):
    b,a=native_plan.modules
    c=replace(b,id="c")
    plan=replace(native_plan,modules=(a,b,c),wires=(Wire("b","y","c","x","current"),Wire("c","y","b","x","current")))
    with pytest.raises(ValueError,match="cycle"):plan.to_text()


def test_bidirectional_process_snapshot(native_plan,tmp_path):
    from process_bigraph.native import Initial,Snapshot
    t=("i64",())
    lib=native_plan.modules[0].library
    a=Module("a","process",lib,"",{"x":t},{"y":t})
    b=Module("b","process",lib,"",{"x":t},{"y":t})
    plan=NativePlan("feedback",1,3,(a,b),
        (Wire("a","y","b","x","previous"),Wire("b","y","a","x","previous")),
        (Observation("a","a","y"),Observation("b","b","y")),
        (Initial("a","y",(1,)),Initial("b","y",(3,))),(Snapshot("a","a","y"),))
    host=compile_host(tmp_path/"host")
    rows=list(csv.DictReader(execute(host,plan,tmp_path/"one").open()))
    reverse=list(csv.DictReader(execute(host,replace(plan,modules=(b,a)),tmp_path/"two").open()))
    assert rows==reverse
    assert [(int(r["a"]),int(r["b"])) for r in rows]==[(6,2),(4,12),(24,8)]
    import struct
    assert struct.unpack("=q",(tmp_path/"one"/"snapshot-a.bin").read_bytes())==(24,)
    with pytest.raises(ValueError,match="missing generation-zero"):
        replace(plan,initials=()).to_text()
    with pytest.raises(ValueError,match="invalid initial i64"):
        replace(plan,initials=(Initial("a","y",(1.5,)),plan.initials[1])).to_text()

def test_previous_step_bootstrap(native_plan,tmp_path):
    """A Step output can be the process's previous input, even at t=0."""
    from process_bigraph.native import Initial
    t=("i64",());lib=native_plan.modules[0].library
    a=Module("a","process",lib,"",{"x":t},{"y":t})
    b=Module("b","step",lib,"",{"x":t},{"y":t})
    p=NativePlan("cycle",1,3,(b,a),(Wire("b","y","a","x","previous"),Wire("a","y","b","x","current")),
      (Observation("y","b","y"),),(Initial("b","y",(2,)),))
    rows=list(csv.DictReader(execute(compile_host(tmp_path/"host"),p,tmp_path/"run").open()))
    assert [int(r["y"]) for r in rows]==[8,32,128]

def test_python_abi_bridge(native_plan):
    from process_bigraph.native.bridge import Kernel
    a=native_plan.modules[1]
    k=Kernel(a.library,a.config)
    try:
        k.advance(0,3)
        assert k.read("x",("i64",()))==3
    finally:k.close()

def test_binary_bootstrap_and_safe_borrow(native_plan,tmp_path):
    from process_bigraph.native import write_initial_file,Snapshot
    import numpy as np,json
    t=("i64",());lib=native_plan.modules[0].library
    a=Module("a","process",lib,"",{"x":t},{"y":t})
    b=Module("b","step",lib,"",{"x":t},{"y":t})
    i=write_initial_file("b","y",t,np.int64(2),tmp_path/"inputs")
    p=NativePlan("binary",1,3,(b,a),(Wire("b","y","a","x","previous"),Wire("a","y","b","x","current")),
       (Observation("y","b","y"),),(i,),(Snapshot("y","b","y"),),transfer="borrow-safe")
    host=compile_host(tmp_path/"host")
    arows=execute(host,p,tmp_path/"borrow").read_bytes()
    brows=execute(host,replace(p,transfer="freeze"),tmp_path/"freeze").read_bytes()
    assert arows==brows
    metrics=lambda name:json.loads((tmp_path/name/"plan-receipt.json").read_text())["transfer_metrics"]
    assert metrics("borrow")["host_frozen_bytes"]==0 and metrics("borrow")["host_previous_borrowed_bytes"]==16
    assert metrics("freeze")["host_frozen_bytes"]==16
    Path(i.path).write_bytes(b"\0"*8)
    with pytest.raises(ValueError,match="integrity"):p.to_text()

def test_safe_borrow_does_not_break_mutating_process_feedback(native_plan,tmp_path):
    from process_bigraph.native import Initial
    import json
    t=("i64",());lib=native_plan.modules[0].library
    a=Module("a","process",lib,"",{"x":t},{"y":t})
    b=Module("b","process",lib,"",{"x":t},{"y":t})
    p=NativePlan("feedback",1,3,(a,b),(Wire("a","y","b","x","previous"),Wire("b","y","a","x","previous")),
       (Observation("a","a","y"),Observation("b","b","y")),(Initial("a","y",(1,)),Initial("b","y",(3,))),transfer="borrow-safe")
    host=compile_host(tmp_path/"host");r=execute(host,p,tmp_path/"safe")
    assert [(int(x["a"]),int(x["b"])) for x in csv.DictReader(r.open())]==[(6,2),(4,12),(24,8)]
    assert json.loads((tmp_path/"safe"/"plan-receipt.json").read_text())["transfer_metrics"]["host_frozen_bytes"]==32


def test_plan_id_is_path_independent(native_plan,tmp_path):
    """plan_id content-addresses over content digests, not install paths: the same
    plan with its provider relocated (identical bytes) keeps the same plan_id."""
    import shutil
    before=native_plan.receipt()["plan_id"]
    b,a=native_plan.modules
    lib2=tmp_path/"relocated"/"mock.so";lib2.parent.mkdir()
    shutil.copy(b.library,lib2)                       # identical bytes, different path
    moved=replace(native_plan,modules=(replace(b,library=str(lib2)),replace(a,library=str(lib2))))
    assert moved.modules[0].library!=native_plan.modules[0].library   # paths differ
    assert moved.receipt()["plan_id"]==before                         # yet same content address
