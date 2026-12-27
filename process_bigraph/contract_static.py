"""Static, document-level contract audit (design-by-contract Layer 1c, static mirror).

:func:`static_audit` inspects a composite **document** — the declared spec, before a
:class:`~process_bigraph.composite.Composite` is constructed — rather than a live
composite. For each edge it resolves the process **class** from the node's ``address``
via the core's link registry (or a module path), reads the class-level
:class:`~bigraph_schema.contract.ProcessContract`, restricts its conditions to the
stores the document wires its ports to (reusing :mod:`process_bigraph.contract_wiring`'s
sound restriction logic and :func:`_collect_edge_obligations`), and runs the **same**
``bigraph_schema.contract_discharge.audit_wiring`` engine the live audit runs.

Because the extraction and discharge are shared with
:func:`process_bigraph.contract_wiring.audit_composite` — and because omitted face ports
are completed to their default stores the way construction completes them (see
:func:`_wired_stores`) — the static **value-discharge** findings coincide with the
runtime audit on a composite whose contracts are declared at class level and whose wiring
is explicit or default (same-named) wiring. So the static audit is a cheap,
construction-free pre-check that agrees with the runtime one on the value axis for
admissible graphs. (Config-dependent contracts, declared only once an instance is
configured, remain a static blind spot — reported as ``missing_contracts`` and resolved
only by the runtime audit.)

The **coupling** axis (update-mode wire semantics) that
:func:`~process_bigraph.contract_wiring.audit_composite` folds in is a **runtime-only**
axis: detecting a shift needs a live composite's *resolved* store types (via
``core.traverse`` over ``find_wire_shifts``), which the document alone does not have. The
static pre-check therefore does **not** see coupling obligations — a construction-free
all-clear here does not certify the coupling axis; run the live
:func:`~process_bigraph.contract_wiring.audit_composite` (or ``check_wires``) for that.

**Honesty — it never invents an obligation, it lists what it cannot see:**

- An edge whose class declares no *semantic* contract (no ``pre``/``post``/``invariant``
  condition) is recorded in ``missing_contracts`` — a listed coverage gap, not a guess.
  A config-dependent contract (declared only once an instance is configured) is
  therefore reported as missing here and resolved only by the runtime audit.
- An ``address`` that does not resolve to a class is recorded in ``unresolved_addresses``
  (a document the composite could not even construct) and fails the audit.
- A contract-``face`` port the document does not wire is recorded in ``wiring_gaps``
  (stale / missing wiring); the obligation on it is skipped rather than forced.
- Undischarged obligations (``composition_error`` / ``unfed_input`` = an unknown required
  obligation) come straight from the shared discharge engine and fail the audit.
"""
from __future__ import annotations

from dataclasses import dataclass

from bigraph_schema.contract import resolve_contract
from bigraph_schema.protocols import local_lookup_module

from process_bigraph.contract_wiring import (
    _collect_edge_obligations,
    _resolve_wire,
)


def _is_edge(node):
    """A document node is an edge iff it is a dict marked as a process/step or
    carrying an ``address`` — the same marker :mod:`process_bigraph.composite_spec`
    uses to tell an edge from an ordinary store."""
    return isinstance(node, dict) and (
        node.get('_type') in ('process', 'step') or 'address' in node)


def resolve_edge_class(address, core):
    """Resolve an edge's ``address`` to its process/step **class** without
    instantiating it: a core-registered link name first (``local:Prod`` ->
    ``core.link_registry.get('Prod')``), then a dotted module path
    (``local:pkg.mod.Class``). Returns ``None`` when it cannot be resolved — never
    raises, so a malformed address is reported, not crashed on."""
    if not isinstance(address, str):
        return None
    name = address.split(':', 1)[1] if ':' in address else address
    try:
        cls = core.link_registry.get(name)
    except Exception:  # noqa: BLE001 - a registry miss is a report, not a crash
        cls = None
    if cls is not None:
        return cls
    if '.' in name:
        try:
            return local_lookup_module(name)
        except Exception:  # noqa: BLE001
            return None
    return None


def _has_semantic_conditions(contract):
    """True iff the contract declares at least one checkable obligation. A contract
    object with an empty ``face`` interface but no ``pre``/``post``/``invariant`` (what
    a bare ``@process`` yields) carries no semantic annotation to audit."""
    if contract is None:
        return False
    return bool(contract.conditions(kind='pre')
                or contract.conditions(kind='post')
                or contract.conditions(kind='invariant'))


def _face_wiring_gaps(contract, node, edge_path):
    """Ports the contract's ``face`` declares that the document does not *explicitly*
    wire. This is a surfaced coverage note, not a failure: such a port still binds to its
    default store at construction (see :func:`_wired_stores`) and its obligation is
    discharged there, so the gap flags reliance on default wiring, not broken wiring.
    Reads the declared face (``{'inputs': {...}, 'outputs': {...}}``) against the node's
    own ``inputs``/``outputs`` wiring maps."""
    face = getattr(contract, 'face', None) or {}
    gaps = []
    for role in ('inputs', 'outputs'):
        declared = (face.get(role) or {}) if isinstance(face.get(role), dict) else {}
        wired = (node.get(role) or {})
        for port in declared:
            if port not in wired:
                gaps.append((edge_path, role, port))
    return gaps


def _wired_stores(role, contract, node, edge_path):
    """Resolve the store each face port of an edge is wired to, for one ``role``
    (``inputs`` / ``outputs``).

    Crucially, a port the document *omits* is default-wired to a same-named store at the
    edge's parent — exactly the completion :class:`~process_bigraph.composite.Composite`
    performs at construction (an omitted ``y`` becomes ``{'y': ['y']}``). Reading only
    the explicit document wiring would make the static audit *miss* obligations the
    runtime sees on default-wired ports and pass a composite the runtime rejects, so the
    declared face ports are completed here. An explicit wire always overrides the default
    (and an explicitly wired port outside the face is still included)."""
    face = getattr(contract, 'face', None) or {}
    declared = (face.get(role) or {}) if isinstance(face.get(role), dict) else {}
    explicit = node.get(role) or {}
    store = {port: _resolve_wire(edge_path, [port]) for port in declared}
    for port, wire in explicit.items():
        store[port] = _resolve_wire(edge_path, wire)
    return store


@dataclass(frozen=True)
class StaticAuditReport:
    """Result of :func:`static_audit`.

    - ``wiring_report``: the ``bigraph_schema`` ``WiringReport`` from discharging the
      document's per-store obligations — the SAME object type the runtime
      :func:`process_bigraph.contract_wiring.audit_composite` returns, so the two are
      directly comparable.
    - ``missing_contracts``: edge paths whose class declares no semantic contract
      (listed, never guessed; includes config-dependent contracts invisible statically).
    - ``unresolved_addresses``: ``(edge_path, address)`` whose address did not resolve.
    - ``wiring_gaps``: ``(edge_path, role, port)`` a contract face declares but the
      document does not wire.
    - ``annotated_edges`` / ``total_edges``: contract coverage.
    """
    wiring_report: object
    missing_contracts: tuple
    unresolved_addresses: tuple
    wiring_gaps: tuple
    annotated_edges: tuple
    total_edges: int

    @property
    def ok(self):
        """Admissible iff the discharge engine is satisfied and every address
        resolved. A missing annotation or an unwired face port is *listed* (a coverage
        gap), not by itself a failure — honest reporting over a forced verdict."""
        return bool(self.wiring_report.ok) and not self.unresolved_addresses

    @property
    def coverage(self):
        """``(edges with a semantic contract, total edges)``."""
        return (len(self.annotated_edges), self.total_edges)


def _walk_edges(state, prefix=()):
    """Yield ``(edge_path, node)`` for every edge in a document state tree, recursing
    into non-edge dict stores. ``edge_path`` is the absolute tuple path, matching the
    ``edge_paths`` keys the live extractor uses."""
    if not isinstance(state, dict):
        return
    for key, node in state.items():
        path = prefix + (key,)
        if _is_edge(node):
            yield path, node
        elif isinstance(node, dict):
            yield from _walk_edges(node, path)


def static_audit(document, core):
    """Audit a composite **document** against the core, before construction.

    ``document`` is the declared spec — ``{'state': {...}, 'bridge': {...}}`` or a bare
    state dict. ``core`` is the process-bigraph core the composite would run on (its
    ``link_registry`` resolves addresses). Returns a :class:`StaticAuditReport`.

    Requires a bigraph-schema that provides ``contract_discharge`` (as the runtime
    audit does); raises a clear ``ImportError`` otherwise.
    """
    try:
        from bigraph_schema.contract_discharge import audit_wiring
    except ImportError as exc:  # pragma: no cover - exercised by the release gap
        raise ImportError(
            "static_audit requires bigraph_schema.contract_discharge (the "
            "wire-discharge engine); upgrade bigraph-schema to a version that "
            "provides it."
        ) from exc

    state = document.get('state', document) if isinstance(document, dict) else {}
    bridge = (document.get('bridge') or {}) if isinstance(document, dict) else {}

    stores: dict = {}
    writers: dict = {}
    invariants: list = []
    missing: list = []
    unresolved: list = []
    gaps: list = []
    annotated: list = []
    total = 0

    for edge_path, node in _walk_edges(state):
        total += 1
        cls = resolve_edge_class(node.get('address'), core)
        if cls is None:
            unresolved.append((edge_path, node.get('address')))
            continue
        contract = resolve_contract(cls)
        if not _has_semantic_conditions(contract):
            missing.append(edge_path)
            continue
        annotated.append(edge_path)
        gaps.extend(_face_wiring_gaps(contract, node, edge_path))
        # Face ports are completed to their default stores (omitted -> same-named at the
        # parent), matching construction, so static sees the same obligations as runtime.
        in_store = _wired_stores('inputs', contract, node, edge_path)
        out_store = _wired_stores('outputs', contract, node, edge_path)
        # ``writers`` is a throwaway accumulator for _collect_edge_obligations; like the
        # runtime audit_composite, audit_wiring below is driven by ``stores`` + bridge
        # inputs only, so no separate writer registration is needed here.
        _collect_edge_obligations(contract, in_store, out_store, edge_path,
                                  stores, writers, invariants)

    bridge_in = {_resolve_wire((), wire)
                 for wire in (bridge.get('inputs') or {}).values()}
    report = audit_wiring(stores, bridge_inputs=bridge_in)

    return StaticAuditReport(
        wiring_report=report,
        missing_contracts=tuple(missing),
        unresolved_addresses=tuple(unresolved),
        wiring_gaps=tuple(gaps),
        annotated_edges=tuple(annotated),
        total_edges=total,
    )
