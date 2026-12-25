"""Serialize and execute a checked common-barrier native process-bigraph plan.

No Python callbacks after launch. The ABI is preview v1, Linux host-memory only.
Native code and configs must come from trusted installed provider packages.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from hashlib import sha256
import json, re, subprocess, math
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
    def validated_order(self):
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
            if len(i.values)!=math.prod(shape):raise ValueError("initial snapshot size")
            for v in i.values:
                if dtype=="i64":
                    if isinstance(v,bool) or not isinstance(v,Integral) or not -(2**63)<=v<2**63:raise ValueError("invalid initial i64")
                elif isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v):raise ValueError("invalid initial f64")
            supplied.add(key)
        if supplied!=needed:raise ValueError("missing generation-zero snapshot")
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
        lines=["format viva-native-plan/1",f"clock {self.block_ticks} {self.blocks}"]
        for m in modules:lines.append(f"module {m.id} {m.role} {quoted(Path(m.library).resolve())} {quoted(Path(m.config).resolve() if m.config else '')}")
        for w in self.wires:
            dtype,shape=_sig(by_id[w.source].outputs[w.output])
            lines.append(" ".join(map(str,["wire",w.source,w.output,w.target,w.input,w.epoch,1 if dtype=="i64" else 2,len(shape),*shape])))
        for i in self.initials:
            dtype,shape=_sig(by_id[i.source].outputs[i.port])
            lines.append(" ".join(map(str,["initial",i.source,i.port,1 if dtype=="i64" else 2,len(shape),*shape,*i.values])))
        for o in self.observations:lines.append(f"observe {o.label} {o.source} {o.port}")
        for o in self.snapshots:
            dtype,shape=_sig(by_id[o.source].outputs[o.port])
            lines.append(" ".join(map(str,["snapshot",o.label,o.source,o.port,1 if dtype=="i64" else 2,len(shape),*shape])))
        return "\n".join(lines)+"\n"
    def receipt(self):
        data=asdict(self)
        # Provider initializers may reference more assets; caller must include their content digests in realization.
        data["provider_files"]={m.id:{"library_sha256":sha256(Path(m.library).read_bytes()).hexdigest(),
            "config_sha256":sha256(Path(m.config).read_bytes()).hexdigest() if m.config else None,
            "assets":{a:sha256(Path(a).read_bytes()).hexdigest() for a in m.assets}} for m in self.modules}
        data["plan_id"]="sha256:"+sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        return data

def compile_host(output):
    output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["g++","-std=c++17","-O3",str(Path(__file__).with_name("host.cpp")),"-ldl","-o",str(output)],check=True)
    return output

def execute(host, plan:NativePlan, output_dir):
    output_dir=Path(output_dir).resolve();output_dir.mkdir(parents=True,exist_ok=True)
    path=output_dir/"execution.plan";path.write_text(plan.to_text())
    receipt=plan.receipt()
    receipt["host_sha256"]=sha256(Path(host).read_bytes()).hexdigest()
    receipt["execution_id"]="sha256:"+sha256((receipt["plan_id"]+receipt["host_sha256"]).encode()).hexdigest()
    receipt["status"]="running"
    (output_dir/"plan-receipt.json").write_text(json.dumps(receipt,indent=2))
    result=subprocess.run([str(Path(host).resolve()),str(path),str(output_dir/"trajectory.csv")],capture_output=True,text=True)
    (output_dir/"native.log").write_text(result.stdout+result.stderr)
    receipt["status"]="failed" if result.returncode else "completed"
    receipt["returncode"]=result.returncode
    trajectory=output_dir/"trajectory.csv"
    receipt["trajectory_sha256"]=sha256(trajectory.read_bytes()).hexdigest() if trajectory.is_file() else None
    receipt["snapshots"]={o.label:{"sha256":sha256((output_dir/f"snapshot-{o.label}.bin").read_bytes()).hexdigest(),
         "bytes":(output_dir/f"snapshot-{o.label}.bin").stat().st_size} for o in plan.snapshots if (output_dir/f"snapshot-{o.label}.bin").is_file()}
    (output_dir/"plan-receipt.json").write_text(json.dumps(receipt,indent=2))
    if result.returncode:raise RuntimeError(f"native execution failed: {result.stderr}")
    return trajectory
