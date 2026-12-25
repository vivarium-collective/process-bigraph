"""Opt-in static native-document audit, before Composite materialization.

Scope: explicit local Process/Step declarations in named regions; explicit
concrete stores and flat port names. Registered classes are trusted providers;
no import-by-address or process constructor is invoked. Dynamic composite,
map-key paths and implicit stores are deliberately not claimed as audited.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
import numpy as np
from bigraph_schema.schema import Site

from bigraph_schema.contract import ProcessContract
from bigraph_schema.contract_audit import audit_contract
from bigraph_schema.contract_discharge import audit_wiring
from bigraph_schema.schema import Float, Integer, Array, Overwrite
from process_bigraph import Process, Step, DraftProcess, draft_to_contract
from process_bigraph.contract_wiring import _extract_edges


class DocumentAuditError(ValueError):
    pass


@dataclass(frozen=True)
class EdgeSignature:
    address: str
    face: dict
    contract: ProcessContract | None
    draft: bool
    kind: str


@dataclass
class DocumentAudit:
    rows: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    signatures: dict = field(default_factory=dict)
    wiring: object = None

    @property
    def ok(self):
        return not any(f["severity"] == "error" for f in self.findings)

    def add(self, code, path, message, severity="error"):
        self.findings.append({"code": code, "path": list(path),
                              "message": message, "severity": severity})

    def to_dict(self):
        return {"ok": self.ok, "rows": deepcopy(self.rows),
                "findings": deepcopy(self.findings)}


def qualified_registry_class(core, address):
    if not isinstance(address, str) or not address.startswith("local:"):
        raise DocumentAuditError("UNAUTHORIZED_ADDRESS: only explicit registered local addresses")
    name = address[len("local:"):]
    cls = core.link_registry.get(name)
    if not isinstance(cls, type) or not issubclass(cls, (Process, Step)):
        raise DocumentAuditError(f"UNKNOWN_HANDLER: {address}")
    return cls


def static_signature(core, address, config=None):
    """Resolve a config-aware trusted face, never instantiate an edge.

    Preferred provider protocol: classmethod static_face(config)->face.
    A declared ProcessContract.face is accepted for fixed signatures; legacy
    fixed-port methods may be read on the class. Exceptions are not empty faces.
    """
    cls = qualified_registry_class(core, address)
    config = {} if config is None else deepcopy(config)
    if not isinstance(config, dict):
        raise DocumentAuditError("INVALID_CONFIG: mapping required")
    schema = getattr(cls, "config_schema", {})
    if isinstance(schema, dict):
        unknown = set(config) - set(schema)
        if unknown:
            raise DocumentAuditError(f"UNKNOWN_CONFIG: {sorted(unknown)}")
        for key, value in config.items():
            try:
                valid = core.check(core.access(schema[key]), value)
            except Exception as exc:
                raise DocumentAuditError(f"CONFIG_TYPE_UNRESOLVED: {key}: {exc}") from exc
            if not valid:
                raise DocumentAuditError(f"INVALID_CONFIG_VALUE: {key}: {value!r}")
    draft = issubclass(cls, DraftProcess)
    contract = draft_to_contract(cls) if draft else getattr(cls, "contract", None)
    contract = deepcopy(contract) if isinstance(contract, ProcessContract) else None
    try:
        if draft:
            face = contract.face
        elif callable(getattr(cls, "static_face", None)):
            face = cls.static_face(config)
        elif contract is not None and any(contract.face_ports(d) for d in ("inputs", "outputs")):
            face = contract.face
        else:
            face = {d: getattr(cls, d)(cls) for d in ("inputs", "outputs")}
        if not isinstance(face, dict) or set(face) != {"inputs", "outputs"}:
            raise ValueError("expected inputs and outputs face")
        for ports in face.values():
            if not isinstance(ports, dict) or not all(isinstance(p, str) for p in ports):
                raise ValueError("flat named ports required")
        if contract is not None:
            if any(contract.face_ports(d) for d in ("inputs", "outputs")):
                for d in ("inputs", "outputs"):
                    if set(face[d]) != set(contract.face_ports(d)) or any(
                            schema_key(core, t) != schema_key(core, contract.face_ports(d)[p])
                            for p, t in face[d].items()):
                        raise ValueError("static face disagrees with declared contract")
            contract.face = deepcopy(face)
    except Exception as exc:
        raise DocumentAuditError(f"SIGNATURE_UNRESOLVED: {address}: {exc}") from exc
    return EdgeSignature(address, deepcopy(face), contract, draft,
                         "process" if issubclass(cls, Process) else "step")


def schema_key(core, schema):
    """Canonical native type form (without initial/default value)."""
    return core.render(core.access(schema), defaults=False)


def iter_edge_nodes(state, path=()):
    if isinstance(state, Site):
        raise DocumentAuditError(f"OPEN_SITE: {path}")
    if not isinstance(state, dict):
        return
    if state.get("_type") == "site":
        raise DocumentAuditError(f"OPEN_SITE: {path}")
    if state.get("_type") in ("process", "step"):
        yield path, state
        return
    if state.get("_type") == "composite":
        raise DocumentAuditError(f"UNSUPPORTED_COMPOSITE_EDGE: {path}")
    if "_type" in state:
        # Explicit leaf type. Nested edges under declared container schemas
        # are outside this first static audit; never silently skip them.
        for k, v in state.items():
            if not k.startswith("_") and isinstance(v, dict):
                for nested, _ in iter_edge_nodes(v, path + (k,)):
                    raise DocumentAuditError(f"UNSUPPORTED_TYPED_REGION: {nested}")
        return
    for key, value in state.items():
        if isinstance(key, str) and not key.startswith("_") and isinstance(value, (dict, Site)):
            yield from iter_edge_nodes(value, path + (key,))


def resolve_wire(edge_path, wire):
    if not isinstance(wire, (list, tuple)) or not wire or not all(isinstance(s, str) and s for s in wire):
        raise DocumentAuditError(f"INVALID_WIRE: {wire!r}")
    path = list(edge_path[:-1])
    for segment in wire:
        if segment == "..":
            if not path:
                raise DocumentAuditError(f"SCOPE_ESCAPE: {edge_path}: {wire}")
            path.pop()
        else:
            path.append(segment)
    if not path:
        raise DocumentAuditError("INVALID_WIRE: root is not an explicit store")
    return tuple(path)


def at_path(state, path):
    value = state
    for part in path:
        if not isinstance(value, dict) or part not in value:
            raise DocumentAuditError(f"MISSING_STORE: {path}")
        value = value[part]
    return value


def store_schema(core, state, path):
    value = at_path(state, path)
    if not isinstance(value, dict) or "_type" not in value or value["_type"] in {"process", "step", "composite", "site"}:
        raise DocumentAuditError(f"EXPLICIT_STORE_REQUIRED: {path}")
    schema = core.access(value)
    if "_default" in value:
        initial = value["_default"]
        # Overwrite carries update semantics; an array underneath has the
        # same JSON initial-value validation as an additive array.
        target = schema._value if isinstance(schema, Overwrite) else schema
        if isinstance(target, Array):
            array = np.asarray(initial)
            if array.shape != target._shape or not np.can_cast(array.dtype, target._data, casting="same_kind"):
                raise DocumentAuditError(f"INVALID_INITIAL_SHAPE_OR_DTYPE: {path}: {array.shape}/{array.dtype}")
            if array.dtype.kind in "iufc" and not np.isfinite(array).all():
                raise DocumentAuditError(f"NONFINITE_INITIAL_STATE: {path}")
        elif isinstance(schema, (Float, Integer, Overwrite)):
            if not core.check(target, initial):
                raise DocumentAuditError(f"INVALID_INITIAL_VALUE: {path}")
    return schema


def iter_store_nodes(state, path=()):
    """Named, explicit store leaves not contained inside an edge declaration."""
    if not isinstance(state, dict):
        raise DocumentAuditError(f"EXPLICIT_STORE_REQUIRED: {path}")
    if state.get("_type") in ("process", "step", "composite"):
        return
    if "_type" in state:
        yield path, state
        return
    for k, v in state.items():
        if isinstance(k, str) and not k.startswith("_"):
            yield from iter_store_nodes(v, path + (k,))


def wiring_interface(state):
    """Named edge/direction/port → absolute store; no set-of-paths shortcut."""
    return tuple(sorted((path, direction, port, resolve_wire(path, wire))
                        for path, node in iter_edge_nodes(state)
                        for direction in ("inputs", "outputs")
                        for port, wire in (node.get(direction) or {}).items()))


def audit_document(core, state, *, require_contract=False, bridge=None, store_semantics=None,
                   allow_drafts=False):
    report = DocumentAudit()
    writers = {}
    edge_nodes, contracts = {}, {}
    # Coupling metadata is a separate optional declaration keyed by exact path,
    # not an invented schema system. Native types retain units, shape and update.
    semantics = store_semantics or {}
    try:
        edges = list(iter_edge_nodes(state))
        declared_stores = list(iter_store_nodes(state))
    except DocumentAuditError as exc:
        report.add("STRUCTURE_UNSUPPORTED", (), str(exc))
        return report
    resolved_stores = {}
    for path, _ in declared_stores:
        try:
            resolved_stores[path] = store_schema(core, state, path)
        except Exception as exc:
            report.add("STORE_UNRESOLVED", path, str(exc))
    for path, node in edges:
        try:
            signature = static_signature(core, node.get("address"), node.get("config"))
            report.signatures[path] = signature
            if signature.draft and not allow_drafts:
                raise DocumentAuditError("UNBOUND_DRAFT")
            if node["_type"] != signature.kind:
                raise DocumentAuditError(f"EDGE_KIND_MISMATCH: {signature.kind}")
            if signature.kind == "process":
                interval = node.get("interval", 1.0)
                if not isinstance(interval, Real) or isinstance(interval, bool) or not isfinite(interval) or interval <= 0:
                    raise DocumentAuditError(f"INVALID_INTERVAL: {interval!r}")
            if signature.contract is None:
                report.add("CONTRACT_UNDECLARED", path, "no machine-readable behavioral contract",
                           "error" if require_contract else "warning")
            else:
                contracts[path] = signature.contract
                for finding in audit_contract(core, signature.contract).findings:
                    if finding.severity == "error":
                        report.add(finding.code, path, finding.message)
            if signature.contract is not None and not signature.contract.conditions():
                report.add("BEHAVIOR_UNPROVEN", path, "no executable guarantees declared", "warning")
            for direction in ("inputs", "outputs"):
                face = signature.face[direction]
                wired = node.get(direction) or {}
                if not isinstance(wired, dict):
                    raise DocumentAuditError(f"INVALID_WIRING: {direction}")
                if set(face) != set(wired):
                    report.add("PORT_SET_MISMATCH", path,
                               f"{direction}: missing {sorted(set(face)-set(wired))}; extra {sorted(set(wired)-set(face))}")
                for port in sorted(set(face) & set(wired)):
                    try:
                        absolute = resolve_wire(path, wired[port])
                        if absolute not in resolved_stores:
                            raise DocumentAuditError(f"MISSING_OR_INVALID_STORE: {absolute}")
                        schema = resolved_stores[absolute]
                        port_key, store_key = schema_key(core, face[port]), schema_key(core, schema)
                        if port_key != store_key:
                            report.add("TYPE_MISMATCH", path, f"{direction}.{port}: {port_key} versus {store_key} at {absolute}")
                        # Optional trusted coupling schema: only known semantic dimensions.
                        declaration = (signature.contract.coupling if signature.contract else {}).get(direction, {}).get(port, {})
                        store_decl = semantics.get(absolute, {})
                        for key, value in declaration.items():
                            if key not in ("quantity", "basis", "frame", "axes", "domain", "mode"):
                                report.add("COUPLING_UNSUPPORTED", path, f"{port}: {key}")
                            elif key == "mode":
                                if direction == "outputs" and value == "delta" and type(schema) not in (Float, Integer, Array):
                                    report.add("UPDATE_MODE_MISMATCH", path, f"{port}: delta needs native additive store")
                                elif direction == "outputs" and value == "absolute" and not isinstance(schema, Overwrite):
                                    report.add("UPDATE_MODE_MISMATCH", path, f"{port}: absolute needs overwrite store")
                                elif (direction == "inputs" and value != "read") or (direction == "outputs" and value not in ("delta", "absolute")):
                                    report.add("UPDATE_MODE_UNSUPPORTED", path, f"{port}: {value}")
                            elif key not in store_decl:
                                report.add("COUPLING_UNKNOWN", path, f"{absolute}: undeclared {key}")
                            elif store_decl[key] != value:
                                report.add("COUPLING_MISMATCH", path, f"{port} {key}: {value!r} != {store_decl[key]!r}")
                        report.rows.append({"edge": list(path), "direction": direction,
                                            "port": port, "store": list(absolute), "type": port_key})
                        if direction == "outputs":
                            writers.setdefault(absolute, []).append((path, port, schema))
                    except Exception as exc:
                        report.add("WIRE_UNRESOLVED", path, f"{direction}.{port}: {exc}")
            edge_nodes[path] = node
        except Exception as exc:
            report.add("EDGE_UNRESOLVED", path, str(exc))
    for path, ports in writers.items():
        if len(ports) > 1 and not all(type(schema) in (Float, Integer, Array)
                                     for _, _, schema in ports):
            report.add("MULTI_WRITER_MERGE", path, "multiple writers without known additive merge")
    if report.ok:
        ext = _extract_edges(edge_nodes, bridge or {}, contracts, absolute_only=True)
        report.wiring = audit_wiring(ext["stores"], bridge_inputs=set(ext["bridge_in"]))
        for f in report.wiring.findings:
            severity = f.get("severity", "warning")
            if f.get("outcome") != "discharged":
                report.add("WIRE_" + f.get("outcome", "UNKNOWN").upper(), (), str(f),
                           "error" if severity == "error" else "warning")
    return report


def audit_runtime_parity(core, report, composite):
    """Compare the actual realized wiring and instance face against the audit."""
    expected = {(tuple(r["edge"]), r["direction"], r["port"], tuple(r["store"]), repr(r["type"]))
                for r in report.rows}
    actual = set()
    for path, node in composite.edge_paths.items():
        instance = node.get("instance")
        face = instance.interface()
        for d in ("inputs", "outputs"):
            wires = node.get(d) or {}
            if set(wires) != set(face[d]):
                raise DocumentAuditError(f"RUNTIME_PORT_MISMATCH: {path} {d}")
            for port, wire in wires.items():
                absolute = resolve_wire(path, wire)
                declared_type = schema_key(core, face[d][port])
                # Verify realized store type as well as wiring, including array shape.
                realized_schema = at_path(composite.schema, absolute)
                if schema_key(core, realized_schema) != declared_type:
                    raise DocumentAuditError(f"RUNTIME_STORE_TYPE_MISMATCH: {absolute}")
                actual.add((path, d, port, absolute, repr(declared_type)))
    if actual != expected or set(composite.edge_paths) != set(report.signatures):
        raise DocumentAuditError(f"RUNTIME_PARITY_FAILURE: missing={expected-actual}; extra={actual-expected}")
    return True
