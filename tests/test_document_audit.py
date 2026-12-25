import pytest
from process_bigraph import Process, Step, Composite, allocate_core
from process_bigraph.document_audit import audit_document, audit_runtime_parity, wiring_interface
from bigraph_schema.contract import ProcessContract

class Add(Process):
    contract=ProcessContract(face={"inputs":{"x":"float"},"outputs":{"y":"float"}},
                             coupling={"inputs":{"x":{"quantity":"mass","mode":"read"}},
                                       "outputs":{"y":{"quantity":"mass","mode":"delta"}}})
    initialized=0
    def initialize(self,config): type(self).initialized+=1
    def inputs(self): return {"x":"float"}
    def outputs(self): return {"y":"float"}
    def update(self,state,interval): return {"y":state["x"]*interval}

class Dynamic(Process):
    config_schema={"p":{"_type":"string","_default":"x"}}
    @classmethod
    def static_face(cls,config):
        return {"inputs":{config.get("p","x"):"float"},"outputs":{}}
    def inputs(self): return {self.config["p"]:"float"}

class Broken(Process):
    def inputs(self): return self.config["missing"]

class Writer(Process):
    def inputs(self): return {}
    def outputs(self): return {"y":"overwrite[float]"}
    def update(self,state,interval): return {"y":1.0}

@pytest.fixture
def core():
    c=allocate_core(strict=True)
    for cls in (Add,Dynamic,Broken,Writer): c.register_link(cls.__name__,cls)
    return c

def doc():
    return {"x":{"_type":"float","_default":2.0},"y":{"_type":"float","_default":0.0},
            "cell":{"p":{"_type":"process","address":"local:Add","config":{},"inputs":{"x":["..","x"]},"outputs":{"y":["..","y"]},"interval":1.0}}}

def sem(): return {("x",):{"quantity":"mass"},("y",):{"quantity":"mass"}}

def test_static_parity_and_no_constructor(core):
    before=Add.initialized
    d=doc();report=audit_document(core,d,store_semantics=sem(),require_contract=True)
    assert report.ok, report.findings
    assert Add.initialized==before
    c=Composite({"state":d},core=core)
    assert Add.initialized>before
    assert audit_runtime_parity(core,report,c)
    c.run(2)
    assert c.state["y"]==4

@pytest.mark.parametrize("change,code",[
    (lambda d: d["cell"]["p"]["inputs"].update(x=["..","..","x"]),"WIRE_UNRESOLVED"),
    (lambda d: d["cell"]["p"]["inputs"].update(x=["..","missing"]),"WIRE_UNRESOLVED"),
    (lambda d: d["cell"]["p"]["inputs"].clear(),"PORT_SET_MISMATCH"),
    (lambda d: d["cell"]["p"]["outputs"].update(extra=["..","y"]),"PORT_SET_MISMATCH"),
    (lambda d: d["x"].update(_type="float[fg]"),"TYPE_MISMATCH"),
    (lambda d: d["y"].update(_type="overwrite[float]"),"UPDATE_MODE_MISMATCH"),
    (lambda d: d["cell"]["p"].update(interval=0),"EDGE_UNRESOLVED"),
    (lambda d: d["cell"]["p"].update(address="local:Broken"),"EDGE_UNRESOLVED"),
    (lambda d: d.update(hole={"_type":"site"}),"STRUCTURE_UNSUPPORTED"),
])
def test_negative_cases(core,change,code):
    d=doc();change(d); r=audit_document(core,d,store_semantics=sem())
    assert not r.ok and code in [f["code"] for f in r.findings],r.findings

def test_missing_coupling_is_not_pass(core):
    report=audit_document(core,doc(),store_semantics={})
    assert not report.ok and any(f["code"]=="COUPLING_UNKNOWN" for f in report.findings)

def test_quantity_mismatch(core):
    meta=sem(); meta[("y",)]={"quantity":"concentration"}
    assert not audit_document(core,doc(),store_semantics=meta).ok

def test_config_signature(core):
    d={"x":{"_type":"float","_default":1.0},"p":{"_type":"process","address":"local:Dynamic",
      "config":{"p":"custom"},"inputs":{"custom":["x"]},"outputs":{}}}
    r=audit_document(core,d); assert r.ok, r.findings
    c=Composite({"state":d},core=core); assert audit_runtime_parity(core,r,c)
    d["p"]["config"]["p"]="other"
    assert not audit_document(core,d).ok

def test_multiple_overwrite_writers_rejected(core):
    p={"_type":"process","address":"local:Writer","inputs":{},"outputs":{"y":["y"]}}
    d={"y":{"_type":"overwrite[float]","_default":0.0},"a":p,"b":dict(p)}
    r=audit_document(core,d)
    assert not r.ok and any(f["code"]=="MULTI_WRITER_MERGE" for f in r.findings)

def test_wire_permutation_detected():
    a=doc(); b=doc(); b["cell"]["p"]["inputs"]["x"]=["..","y"]; b["cell"]["p"]["outputs"]["y"]=["..","x"]
    assert wiring_interface(a)!=wiring_interface(b)


def test_unknown_unwired_store_type_is_rejected(core):
    d=doc();d["orphan"]={"_type":"UndefinedUnwiredType"}
    r=audit_document(core,d,store_semantics=sem())
    assert not r.ok and any(f["code"]=="STORE_UNRESOLVED" for f in r.findings)


def test_bad_dynamic_config_type_is_rejected(core):
    d={"x":{"_type":"float","_default":1.0},"p":{"_type":"process","address":"local:Dynamic",
        "config":{"p":123},"inputs":{"x":["x"]},"outputs":{}}}
    r=audit_document(core,d)
    assert not r.ok and "INVALID_CONFIG_VALUE" in str(r.findings)

@pytest.mark.parametrize("value,ok", [([[1.,2.],[3.,4.]],True),([1.,2.,3.,4.],False),([[1.,float("nan")],[3.,4.]],False),([["x","y"],["x","y"]],False)])
def test_overwrite_array_initial_value(core,value,ok):
    # JSON array defaults are accepted with exact native shape and numeric dtype.
    result=audit_document(core,{"grid":{"_type":"overwrite[array[2|2,float]]","_default":value}})
    assert result.ok is ok,result.findings
