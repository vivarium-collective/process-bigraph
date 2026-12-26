"""Serialize and execute a checked common-barrier native process-bigraph plan.

No Python callbacks after launch. The ABI is preview v1, Linux host-memory only.
Native code and configs must come from trusted installed provider packages.
"""
from dataclasses import dataclass, asdict
from copy import deepcopy
from pathlib import Path
from hashlib import sha256
import json, re, subprocess, math, sys
import numpy as np
from numbers import Real, Integral
from collections import defaultdict

_ID=re.compile(r"^[A-Za-z0-9_.-]+$")
def token(x):
    if not isinstance(x,str) or not _ID.fullmatch(x): raise ValueError(f"invalid native plan token: {x!r}")
    return x

@dataclass(frozen=True)
class Module:
    id: str
    role: str
    library: str
    config: str
    inputs: dict
    outputs: dict
    assets: tuple = ()
@dataclass(frozen=True)
class Wire:
    source: str
    output: str
    target: str
    input: str
    epoch: str
@dataclass(frozen=True)
class Observation:
    label: str
    source: str
    port: str

@dataclass(frozen=True)
class Initial:
    """Authoritative, typed generation-zero snapshot for a previous wire."""
    source: str
    port: str
    values: tuple

@dataclass(frozen=True)
class InitialFile:
    """Typed binary generation-zero asset; shape and dtype come from its output port.

    Little-endian contiguous i64/f64 (rank 0 is one element). SHA-256 guards the
    exact submitted bytes; native providers and asset directories are trusted.
    """
    source: str
    port: str
    path: str
    sha256: str

def file_digest(path):
    with Path(path).open("rb") as f:
        h=sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
        return h.hexdigest()

def write_initial_file(source, port, signature, array, directory):
    """Write an exact-shape binary asset without array-to-list conversion."""
    dtype,shape=_sig(signature);a=np.asarray(array)
    dt=np.dtype("<i8" if dtype=="i64" else "<f8")
    if a.shape!=shape or a.dtype.kind not in ("iu" if dtype=="i64" else "fiu"):
        raise ValueError("initial file shape or dtype")
    if dtype=="i64" and a.dtype.kind=="u" and np.any(a>np.iinfo(np.int64).max):
        raise ValueError("initial i64 overflow")
    a=np.ascontiguousarray(a,dtype=dt)
    if dtype=="f64" and not np.isfinite(a).all():raise ValueError("nonfinite initial asset")
    raw=a.tobytes(order="C");digest=sha256(raw).hexdigest()
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    path=directory/(digest+".bin")
    if path.exists():
        if file_digest(path)!=digest:raise ValueError("initial asset integrity")
    else:
        # unique temp file, atomic publication: safe for concurrent run binders.
        import tempfile,os
        with tempfile.NamedTemporaryFile(dir=directory,delete=False) as f:
            tmp=f.name;f.write(raw)
        try:os.replace(tmp,path)
        finally:Path(tmp).unlink(missing_ok=True)
    return InitialFile(source,port,str(path),digest)

def validate_initial_file(i,dtype,shape):
    p=Path(i.path)
    if sys.byteorder!="little":raise ValueError("native binary assets require little-endian host")
    if not p.is_file() or p.stat().st_size!=8*math.prod(shape) or file_digest(p)!=i.sha256:
        raise ValueError("initial asset integrity or size")
    if dtype=="f64" and not np.isfinite(np.fromfile(p,dtype="<f8")).all():
        raise ValueError("nonfinite initial asset")

@dataclass(frozen=True)
class Snapshot:
    """Read an output at the final barrier into a contiguous binary file."""
    label: str
    source: str
    port: str

def _sig(t):
    # Only native i64/f64 contiguous host arrays; () is scalar.
    dtype,shape=t
    if dtype not in ("i64","f64") or len(shape)>4 or any(type(x) is not int or x<=0 for x in shape):raise ValueError(f"unsupported ABI type {t}")
    return dtype,tuple(shape)

@dataclass(frozen=True)
class NativePlan:
    realization_id: str
    block_ticks: int
    blocks: int
    modules: tuple
    wires: tuple
    observations: tuple
    initials: tuple = ()
    snapshots: tuple = ()
    transfer: str = "freeze"
    template_id: str | None = None
    def validated_order(self, *, template=False):
        if self.transfer not in ("freeze","borrow-safe"):raise ValueError("invalid transfer policy")
        if type(self.block_ticks) is not int or type(self.blocks) is not int or self.block_ticks<=0 or self.blocks<=0:raise ValueError("invalid clock")
        d={}
        for m in self.modules:
            token(m.id)
            if m.id in d or m.role not in ("process","step"):raise ValueError("duplicate module or role")
            if not Path(m.library).is_file():raise ValueError(f"provider not installed: {m.library}")
            if m.config and not Path(m.config).is_file():raise ValueError(f"provider config not found: {m.config}")
            if any(not Path(a).is_file() for a in m.assets):raise ValueError("provider asset missing")
            for ports in (m.inputs,m.outputs):
                for name,t in ports.items():token(name);_sig(t)
            d[m.id]=m
        processes=[m for m in self.modules if m.role=="process"]
        steps=[m for m in self.modules if m.role=="step"]
        if not processes:raise ValueError("empty process schedule")
        written=set();deps=defaultdict(set)
        for w in self.wires:
            a,b=d[w.source],d[w.target]
            if w.output not in a.outputs or w.input not in b.inputs or _sig(a.outputs[w.output])!=_sig(b.inputs[w.input]):raise ValueError(f"ABI wire mismatch: {w}")
            if (w.target,w.input) in written:raise ValueError("multiple writers")
            written.add((w.target,w.input))
            if w.epoch!=("previous" if b.role=="process" else "current"):raise ValueError("wrong wire epoch")
            if b.role=="step" and a.role=="step":deps[b.id].add(a.id)
        if written!={(m.id,p) for m in self.modules for p in m.inputs}:raise ValueError("unbound native input")
        needed={(w.source,w.output) for w in self.wires if w.epoch=="previous"}
        supplied=set()
        for i in self.initials:
            key=(i.source,i.port)
            if key in supplied or key not in needed:raise ValueError("duplicate or unused initial snapshot")
            dtype,shape=_sig(d[i.source].outputs[i.port])
            if isinstance(i,InitialFile):
                validate_initial_file(i,dtype,shape);supplied.add(key);continue
            if len(i.values)!=math.prod(shape):raise ValueError("initial snapshot size")
            for v in i.values:
                if dtype=="i64":
                    if isinstance(v,bool) or not isinstance(v,Integral) or not -(2**63)<=v<2**63:raise ValueError("invalid initial i64")
                elif isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v):raise ValueError("invalid initial f64")
            supplied.add(key)
        if supplied!=needed and not template:raise ValueError("missing generation-zero snapshot")
        ready=[]
        while steps:
            nexts=[m for m in steps if deps[m.id]<={x.id for x in ready}]
            if not nexts:raise ValueError("step dependency cycle")
            ready+=nexts;steps=[m for m in steps if m not in nexts]
        seen=set()
        for o in self.observations:
            token(o.label)
            if o.label in seen or o.label=="ticks" or o.port not in d[o.source].outputs or _sig(d[o.source].outputs[o.port])[1]:raise ValueError("invalid native scalar observation")
            seen.add(o.label)
        labels=set()
        for o in self.snapshots:
            token(o.label)
            if o.label in labels or o.port not in d[o.source].outputs:raise ValueError("invalid native snapshot")
            labels.add(o.label)
        return processes+ready
    def to_text(self):
        modules=self.validated_order();by_id={m.id:m for m in modules}
        quoted=lambda s:json.dumps(str(s),ensure_ascii=False)
        lines=["format viva-native-plan/1",f"clock {self.block_ticks} {self.blocks}",f"transfer {self.transfer}"]
        for m in modules:lines.append(f"module {m.id} {m.role} {quoted(Path(m.library).resolve())} {quoted(Path(m.config).resolve() if m.config else '')}")
        for w in self.wires:
            dtype,shape=_sig(by_id[w.source].outputs[w.output])
            lines.append(" ".join(map(str,["wire",w.source,w.output,w.target,w.input,w.epoch,1 if dtype=="i64" else 2,len(shape),*shape])))
        for i in self.initials:
            dtype,shape=_sig(by_id[i.source].outputs[i.port])
            head=[i.source,i.port,1 if dtype=="i64" else 2,len(shape),*shape]
            if isinstance(i,InitialFile):lines.append(" ".join(map(str,["initial_file",*head,quoted(Path(i.path).resolve())])))
            else:lines.append(" ".join(map(str,["initial",*head,*i.values])))
        for o in self.observations:lines.append(f"observe {o.label} {o.source} {o.port}")
        for o in self.snapshots:
            dtype,shape=_sig(by_id[o.source].outputs[o.port])
            lines.append(" ".join(map(str,["snapshot",o.label,o.source,o.port,1 if dtype=="i64" else 2,len(shape),*shape])))
        return "\n".join(lines)+"\n"
    def receipt(self):
        data=asdict(self)
        # Provider initializers may reference more assets; caller must include their content digests in realization.
        data["provider_files"]={m.id:{"library_sha256":file_digest(m.library),
            "config_sha256":file_digest(m.config) if m.config else None,
            "assets":{a:file_digest(a) for a in m.assets}} for m in self.modules}
        # Content-address over content digests and logical ids, NOT absolute
        # filesystem paths: identical semantics installed under a different prefix
        # must yield the same plan_id (ADR-A3 reproducibility). Module library/config/
        # asset content lives in provider_files; InitialFile content in its sha256 --
        # so the transient paths are dropped from the hashed copy only. The returned
        # receipt still records the real paths for provenance.
        canonical=deepcopy(data)
        for m in canonical["modules"]:
            m["library"]=m["config"]=None; m["assets"]=[]
        for i in canonical.get("initials",[]):
            if "path" in i: i["path"]=None          # InitialFile: keep sha256, drop path
        canonical["provider_files"]={mid:{"library_sha256":pf["library_sha256"],
            "config_sha256":pf["config_sha256"],"assets":sorted(pf["assets"].values())}
            for mid,pf in data["provider_files"].items()}  # asset keys are paths -> digests only
        data["plan_id"]="sha256:"+sha256(json.dumps(canonical,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        return data

def compile_host(output):
    output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["g++","-std=c++17","-O3",str(Path(__file__).with_name("host.cpp")),"-ldl","-o",str(output)],check=True)
    return output

def execute(host, plan:NativePlan, output_dir):
    output_dir=Path(output_dir).resolve();output_dir.mkdir(parents=True,exist_ok=True)
    path=output_dir/"execution.plan";text=plan.to_text()
    # A failed rerun must not inherit output from a previous completed attempt.
    for stale in [output_dir/"trajectory.csv",*(output_dir/f"snapshot-{s.label}.bin" for s in plan.snapshots)]:stale.unlink(missing_ok=True)
    path.write_text(text)
    receipt=plan.receipt()
    receipt["host_sha256"]=sha256(Path(host).read_bytes()).hexdigest()
    receipt["execution_id"]="sha256:"+sha256((receipt["plan_id"]+receipt["host_sha256"]).encode()).hexdigest()
    receipt["status"]="running"
    (output_dir/"plan-receipt.json").write_text(json.dumps(receipt,indent=2))
    result=subprocess.run([str(Path(host).resolve()),str(path),str(output_dir/"trajectory.csv")],capture_output=True,text=True)
    (output_dir/"native.log").write_text(result.stdout+result.stderr)
    receipt["transfer_metrics"]={k:int(v) for k,v in re.findall(r"(host_frozen_bytes|host_previous_borrowed_bytes|previous_bind_bytes|current_bind_bytes)=(\d+)",result.stderr)}
    receipt["status"]="failed" if result.returncode else "completed"
    receipt["returncode"]=result.returncode
    trajectory=output_dir/"trajectory.csv"
    receipt["trajectory_sha256"]=sha256(trajectory.read_bytes()).hexdigest() if trajectory.is_file() else None
    receipt["snapshots"]={o.label:{"sha256":sha256((output_dir/f"snapshot-{o.label}.bin").read_bytes()).hexdigest(),
         "bytes":(output_dir/f"snapshot-{o.label}.bin").stat().st_size} for o in plan.snapshots if (output_dir/f"snapshot-{o.label}.bin").is_file()}
    (output_dir/"plan-receipt.json").write_text(json.dumps(receipt,indent=2))
    if result.returncode:raise RuntimeError(f"native execution failed: {result.stderr}")
    if not trajectory.is_file() or len(receipt["snapshots"])!=len(plan.snapshots):raise RuntimeError("native execution missing output")
    return trajectory
