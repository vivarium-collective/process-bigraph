"""Wire-discharge audit of a live :class:`Composite` (design-by-contract Layer 1c).

Extracts each child edge's resolved :class:`~bigraph_schema.contract.ProcessContract`
conditions and its port→store wiring from the composite, restricts every ``requires``
(``pre``) / ``ensures`` (``post``) to the store its port is wired to, and hands the
per-store producer/consumer obligations to :func:`bigraph_schema.contract_discharge.audit_wiring`
— which discharges them and classifies each undischarged obligation as a
``composition_error`` / ``composite_precondition`` / ``unfed_input``.

The store wiring is read from the composite's own resolved edge nodes, not
re-derived, so the audit sees exactly the wiring the composite runs. The extraction
is **sound**: a condition is restricted to a store only when it references exactly
one wired port and nothing it cannot map (``config``/``state``/multiple stores); any
other condition is skipped rather than forced into a store, so the audit never
invents a wire obligation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from bigraph_schema.contract import resolve_contract
from bigraph_schema.contract_expr import parse as _parse, names_in as _names_in

try:
    from bigraph_schema.coupling import coupling_of
except ImportError:  # release gap: an older bigraph-schema without coupling.py
    coupling_of = None
# bigraph_schema.contract_discharge (the wire-discharge engine) is imported lazily
# inside audit_composite so this module stays importable against a bigraph-schema
# release that predates it; audit_composite raises a clear error if it is missing.


def _resolve_wire(edge_path, wire):
    """Resolve a wire (a list of store keys, with ``..`` escapes) to an absolute
    store path, relative to the edge's parent — the store tree the edge lives in."""
    base = list(edge_path[:-1])
    for seg in wire:
        if seg == '..':
            if base:
                base.pop()
        else:
            base.append(seg)
    return tuple(base)


def _subst_tol(expr, tol):
    """Substitute a condition's numeric ``tol`` for the bare ``tol`` symbol, so the
    discharge engine reasons over the real tolerance (``>= -tol`` with tol=1e-9 →
    ``>= -1e-09``) instead of treating ``tol`` as a shared opaque constant — each
    condition carries its own tol. Matches bare ``tol`` only (not a ``.tol`` path
    segment or a longer identifier)."""
    return re.sub(r'(?<![\w.])tol(?![\w])', repr(float(tol)), expr)


def _store_var(store):
    """A canonical, parseable expression variable for a store path, shared by every
    condition restricted to that store so they compare on the same ``(reducer, path)``."""
    return 'store.' + '__'.join(str(seg) for seg in store) if store else 'store.__root'


def _restrict(expr, root, port_store):
    """Rewrite ``root.<port>`` to the port's store variable, returning
    ``(store, new_expr)``, or ``None`` when the condition is not a pure single-store
    obligation over ``root`` (so it is skipped, never forced)."""
    try:
        ast = _parse(expr)
    except Exception:  # noqa: BLE001
        return None
    paths = _names_in(ast)
    ports = {p[1] for p in paths if len(p) > 1 and p[0] == root}
    others = {p[0] for p in paths if p[0] != root}
    if len(ports) != 1 or others:
        return None
    port = next(iter(ports))
    store = port_store.get(port)
    if store is None:
        return None
    new_expr = re.sub(rf'\b{re.escape(root)}\.{re.escape(port)}(?![A-Za-z0-9_])',
                      _store_var(store), expr)
    return (store, new_expr)


def _restrict_multistore(expr, root, port_store):
    """Rewrite a condition relating SEVERAL of ``root``'s ports (a conservation law
    such as ``outputs.a + outputs.b == 0``) to their stores, returning
    ``(store_set, new_expr)`` where ``store_set`` is the sorted tuple of the distinct
    store paths it touches and ``new_expr`` is in store-var form.

    ``None`` unless every referenced path is a ``<root>.<port>`` that wires to a store
    and at least TWO distinct stores are involved — so a single-store or single-port
    condition is left to :func:`_restrict`, and a config/state or cross-root reference
    is dropped rather than forced, keeping the extraction sound (it never invents a
    wire obligation)."""
    try:
        ast = _parse(expr)
    except Exception:  # noqa: BLE001
        return None
    paths = _names_in(ast)
    if not paths or any(len(p) <= 1 or p[0] != root for p in paths):
        return None
    ports = {p[1] for p in paths}
    port_to_store = {}
    for port in ports:
        store = port_store.get(port)
        if store is None:
            return None
        port_to_store[port] = store
    store_set = tuple(sorted(set(port_to_store.values())))
    if len(store_set) < 2:
        return None
    new_expr = expr
    for port, store in port_to_store.items():
        new_expr = re.sub(rf'\b{re.escape(root)}\.{re.escape(port)}(?![A-Za-z0-9_])',
                          _store_var(store), new_expr)
    return (store_set, new_expr)


def _is_store_set(key):
    """True if a ``stores``/``writers`` key is a multi-store SET (a tuple of store
    paths, each itself a tuple) rather than a single store path (a tuple of segments)."""
    return bool(key) and all(isinstance(seg, tuple) for seg in key)


def _restrict_any(expr, roots, port_store_by_root):
    """``_restrict`` over each root in turn (first hit wins) — for a condition that
    may reference either an input or an output port, such as an invariant."""
    for root in roots:
        found = _restrict(expr, root, port_store_by_root[root])
        if found:
            return found
    return None


def _outer_rewrite(expr, store, port, root):
    """Rewrite a store variable back to a composite outer port, e.g. the store var
    for ``('y',)`` to ``outputs.y_out`` — the inverse of ``_restrict``'s rewrite."""
    return re.sub(re.escape(_store_var(store)) + r'(?![A-Za-z0-9_])',
                  f'{root}.{port}', expr)


def _collect_edge_obligations(contract, in_store, out_store, edge_path,
                              stores, writers, invariants):
    """Restrict an edge's contract conditions to the stores its ports wire to and
    record them on the shared accumulators (``stores`` producers/consumers, per-store
    ``writers`` ensures, ``invariants``). Sound: a condition enters a store only when
    it references exactly one wired port (:func:`_restrict`) or is a multi-store
    conservation law (:func:`_restrict_multistore`); anything referencing config/state,
    an unwired port or several roots is skipped, never forced. Shared by the
    live-composite extractor (:func:`_extract`) and the static document audit
    (:mod:`process_bigraph.contract_static`) so both reason with identical logic."""
    def _slot(store):
        return stores.setdefault(store, {'producers': [], 'consumers': []})
    by_root = {'inputs': in_store, 'outputs': out_store}
    for cond in contract.conditions(kind='pre'):      # requires
        expr = _subst_tol(cond.get('expr', ''), cond.get('tol', 0.0))
        found = _restrict(expr, 'inputs', in_store) \
            or _restrict_multistore(expr, 'inputs', in_store)
        if found:
            _slot(found[0])['consumers'].append(found[1])
    for cond in contract.conditions(kind='post'):     # ensures
        expr = _subst_tol(cond.get('expr', ''), cond.get('tol', 0.0))
        found = _restrict(expr, 'outputs', out_store) \
            or _restrict_multistore(expr, 'outputs', out_store)
        if found:
            _slot(found[0])['producers'].append(found[1])
            writers.setdefault(found[0], {}).setdefault(edge_path, []).append(found[1])
    for cond in contract.conditions(kind='invariant'):
        expr = _subst_tol(cond.get('expr', ''), cond.get('tol', 0.0))
        found = _restrict_any(expr, ('inputs', 'outputs'), by_root)
        if found:
            invariants.append(found)


def _extract(composite):
    """Pull from a live Composite the per-store producer/consumer obligations
    (store-var form), the per-store writer edges and their ensures, each edge's
    invariant conditions mapped to a store, which stores are read vs written, and the
    bridge store↔outer-port maps. Sound: a condition enters a store only when it
    references exactly one wired port (see ``_restrict``)."""
    stores: dict = {}
    writers: dict = {}          # store -> {edge_path: [ensures expr]}
    invariants: list = []       # [(store, expr)] in store-var form
    read_stores: set = set()
    written_stores: set = set()
    costs: dict = {}            # edge_path -> cost dict (declared performance profile)
    edge_count: int = 0         # total real edges (for cost completeness, not just declarers)

    for edge_path, node in composite.edge_paths.items():
        if not isinstance(node, dict):
            continue
        edge_count += 1
        in_store = {port: _resolve_wire(edge_path, wire)
                    for port, wire in (node.get('inputs') or {}).items()}
        out_store = {port: _resolve_wire(edge_path, wire)
                     for port, wire in (node.get('outputs') or {}).items()}
        read_stores.update(in_store.values())
        written_stores.update(out_store.values())
        # Every edge that WRITES a store is a writer of it, independent of whether it
        # carries a contract or any restrictable ensures — so a silent co-writer is
        # never invisible to meet()/invariant promotion (which would then over-claim).
        for store in out_store.values():
            writers.setdefault(store, {}).setdefault(edge_path, [])
        instance = node.get('instance')
        contract = resolve_contract(instance) if instance is not None else None
        if contract is None:
            continue
        # cost is read via getattr so an older bigraph-schema without the field is fine
        edge_cost = getattr(contract, 'cost', None)
        if isinstance(edge_cost, dict) and edge_cost:
            costs[edge_path] = dict(edge_cost)
        _collect_edge_obligations(contract, in_store, out_store, edge_path,
                                  stores, writers, invariants)

    bridge = composite.bridge or {}
    bridge_in = {_resolve_wire((), wire): port
                 for port, wire in (bridge.get('inputs') or {}).items()}
    bridge_out = {_resolve_wire((), wire): port
                  for port, wire in (bridge.get('outputs') or {}).items()}
    return {
        'stores': stores, 'writers': writers, 'invariants': invariants,
        'read_stores': read_stores, 'written_stores': written_stores,
        'bridge_in': bridge_in, 'bridge_out': bridge_out, 'costs': costs,
        'edge_count': edge_count,
    }


def _sum_cost(costs, total_edges):
    """Roll a composite's per-edge cost annotations into one profile. Cost SUMS
    along the dataflow (unlike ensures, which discharge); the per-edge breakdown is
    kept under ``terms`` so nothing symbolic (e.g. ``complexity``) is lost. Empty
    when no edge declares a cost.

    Soundness: a boolean flag (``parallelizable``/``releases_gil``) is a UNIVERSAL
    claim over every edge, so it is reported ONLY when every one of the composite's
    ``total_edges`` declares it (then AND-ed); an edge that is silent, un-profiled,
    or contract-less leaves the flag UNKNOWN and it is omitted — never reported True
    on partial evidence (the silent-co-writer over-claim the ensures/meet aggregation
    was fixed for). ``per_step_seconds`` is a sum over the edges that declare it: a
    genuine lower bound, marked ``per_step_seconds_partial`` when not every edge
    contributed. The sum is also schedule-unweighted — edges running at different
    intervals are not yet scaled by their step count."""
    if not costs:
        return {}
    agg = {'terms': dict(costs)}
    seconds = [c['per_step_seconds'] for c in costs.values()
               if isinstance(c.get('per_step_seconds'), (int, float))
               and not isinstance(c.get('per_step_seconds'), bool)]
    if seconds:
        agg['per_step_seconds'] = sum(seconds)
        agg['per_step_seconds_partial'] = len(seconds) != total_edges
    for flag in ('parallelizable', 'releases_gil'):
        votes = [c[flag] for c in costs.values() if isinstance(c.get(flag), bool)]
        if votes and len(votes) == total_edges:  # fully known across every edge
            agg[flag] = all(votes)
    return agg


def _fold_coupling(report, composite):
    """Fold the **coupling axis** into a value-discharge ``WiringReport``: each
    wiring that would change what an update means (the #319 hazard) becomes a
    coupling obligation (``outcome='composition_error'``, tagged
    ``axis='coupling'``) alongside the value findings.

    Detection is unchanged from #319 — the detector is
    :func:`process_bigraph.wire_check.find_wire_shifts`, now driven by the
    bigraph-schema coupling kernel. Only *failures* (shifts) are recorded, never
    a per-fact annotation, so a compatible coupling cannot lower a composite's
    value trust. ``find_wire_shifts`` carries its own kernel fallback, so this
    needs no bigraph-schema beyond what ``audit_composite`` already requires.
    Coupling dispatches on the update mode only; units are not compared here."""
    from process_bigraph.wire_check import find_wire_shifts
    shifts = find_wire_shifts(composite)
    for shift in shifts:
        report.findings.append({
            'store': shift.store,
            'outcome': 'composition_error',
            'severity': 'error',
            'axis': 'coupling',
            'expr': str(shift),
            'port': shift.port,
            'declared': shift.declared,
            'applied': shift.applied,
            'declared_by': list(shift.declared_by),
        })
    if shifts:
        report.ok = False
    return report


def _fold_authored_coupling(report, composite):
    """Reconcile each edge's AUTHORED coupling
    (``ProcessContract.coupling[direction][port]``) against the coupling
    INFERRED from the port's type, appending a ``composition_error``
    (``axis='coupling'``, ``reason='authored_coupling_conflict'``) for every key
    the author restates in a way that disagrees with the type.

    Inference is the floor: authoring may supply a non-inferable dimension (the
    type infers ``None``), but it never silently contradicts an inferred value.
    Release-safe: a contract with no ``coupling`` attribute reads as ``{}``; with
    no coupling kernel available, inference is unavailable and this is a no-op.
    Dispatches on ``update_mode``/``dimension`` only (units are a Phase-3
    concern); a conflict is recorded regardless of wiring."""
    if coupling_of is None:
        return report
    from process_bigraph.wire_check import _edge_ports
    core = composite.core
    for edge_path, node in composite.edge_paths.items():
        if not isinstance(node, dict):
            continue
        instance = node.get('instance')
        contract = resolve_contract(instance) if instance is not None else None
        authored = getattr(contract, 'coupling', None) or {}
        if not authored:
            continue
        for role in ('inputs', 'outputs'):
            role_entries = authored.get(role) or {}
            if not role_entries:
                continue
            ports = _edge_ports(node, role, core)
            for port, schema in ports.items():
                entry = role_entries.get(port) or {}
                if not entry:
                    continue
                inferred = coupling_of(schema)
                for key, inferred_val in (('update_mode', inferred.update_mode),
                                          ('dimension', inferred.dimension)):
                    if key in entry and inferred_val is not None \
                            and entry[key] != inferred_val:
                        report.findings.append({
                            'store': tuple(edge_path[:-1]),
                            'outcome': 'composition_error',
                            'severity': 'error',
                            'axis': 'coupling',
                            'reason': 'authored_coupling_conflict',
                            'edge': tuple(edge_path),
                            'direction': role,
                            'port': port,
                            'key': key,
                            'authored': entry[key],
                            'inferred': inferred_val,
                        })
                        report.ok = False
    return report


def audit_composite(composite):
    """Audit a live :class:`Composite`'s wiring. Returns a
    :class:`bigraph_schema.contract_discharge.WiringReport` carrying both the
    value-discharge findings and the coupling-axis obligations (see
    :func:`_fold_coupling`). Requires a bigraph-schema that provides
    ``contract_discharge``."""
    try:
        from bigraph_schema.contract_discharge import audit_wiring
    except ImportError as exc:  # pragma: no cover - exercised by the release gap
        raise ImportError(
            "audit_composite requires bigraph_schema.contract_discharge "
            "(the wire-discharge engine); upgrade bigraph-schema to a version "
            "that provides it."
        ) from exc
    ext = _extract(composite)
    report = audit_wiring(ext['stores'], bridge_inputs=set(ext['bridge_in']))
    _fold_coupling(report, composite)
    return _fold_authored_coupling(report, composite)


@dataclass(frozen=True)
class CompositeContract:
    """The contract derived from a Composite's wiring (design-by-contract Layer 2).

    - ``requires``: obligations the environment must meet, on the composite's outer
      input ports (undischarged bridge-input preconditions, pushed back).
    - ``ensures``: guarantees the composite makes on its outer output ports (each
      bridge-output store's writers met — the weakest common guarantee — pushed up).
    - ``frame``: store paths the composite passes through unchanged (read, never written).
    - ``invariants``: store predicates every writer preserves (store-var form).
    - ``obligations``: error-severity findings — internal composition errors, unfed
      inputs, and invariants asserted but not preserved.
    - ``cost``: the rolled-up performance profile (summed per-step cost, AND-ed flags,
      per-edge ``terms``); empty when no edge declares a cost. See :func:`_sum_cost`.
    - ``coupling``: the positive coupling guarantees — one
      :class:`process_bigraph.wire_check.ResolvedCoupling` per shared store whose
      updates all apply as declared (producer present, no shift). The complement
      of the coupling obligations folded into ``obligations``; empty when the
      coupling kernel is absent (an older bigraph-schema).
    """
    requires: tuple
    ensures: tuple
    frame: tuple
    invariants: tuple
    obligations: tuple
    cost: dict = field(default_factory=dict)
    coupling: tuple = field(default_factory=tuple)


def derive_composite_contract(composite):
    """Derive the :class:`CompositeContract` for a live Composite. Requires a
    bigraph-schema that provides ``contract_discharge``."""
    try:
        from bigraph_schema.contract_discharge import audit_wiring, implies, meet
    except ImportError as exc:  # pragma: no cover - exercised by the release gap
        raise ImportError(
            "derive_composite_contract requires bigraph_schema.contract_discharge "
            "(the wire-discharge engine); upgrade bigraph-schema to a version "
            "that provides it."
        ) from exc

    ext = _extract(composite)
    writers, bridge_in, bridge_out = ext['writers'], ext['bridge_in'], ext['bridge_out']
    report = audit_wiring(ext['stores'], bridge_inputs=set(bridge_in))
    # coupling obligations (wiring shifts + authored conflicts) are error-severity
    # findings, so they flow into `obligations` below alongside value errors.
    _fold_coupling(report, composite)
    _fold_authored_coupling(report, composite)

    # requires: each pulled-up bridge-input precondition, mapped to its outer input port.
    requires = set()
    for finding in report.findings:
        if finding['outcome'] != 'composite_precondition':
            continue
        port = bridge_in.get(finding['store'])
        if port is not None:
            requires.add(_outer_rewrite(finding['expr'], finding['store'], port, 'inputs'))

    # ensures: per bridge-output store, the writers' met guarantee on the outer port.
    ensures = set()
    for store, port in bridge_out.items():
        writer_map = writers.get(store)
        if not writer_map:
            continue
        for expr in meet(list(writer_map.values())):
            ensures.add(_outer_rewrite(expr, store, port, 'outputs'))

    # conservation ensures: a multi-store relation the writers guarantee is surfaced on
    # the outer ports when EVERY store it touches is a bridge output (else it stays
    # internal — sound: a relation reaching a non-exposed store is not a composite
    # guarantee). Each store var is rewritten back to its own outer port.
    for store_set, writer_map in writers.items():
        if not _is_store_set(store_set) or not writer_map:
            continue
        if not all(store in bridge_out for store in store_set):
            continue
        for expr in meet(list(writer_map.values())):
            outer = expr
            for store in store_set:
                outer = _outer_rewrite(outer, store, bridge_out[store], 'outputs')
            ensures.add(outer)

    # frame: stores read but never written — passed through unchanged.
    frame = tuple(sorted(ext['read_stores'] - ext['written_stores']))

    # invariants: a store predicate every writer's ensures preserves is promoted;
    # one asserted but not preserved by some writer is an obligation.
    obligations = [f for f in report.findings if f['severity'] == 'error']
    invariants = set()
    for store, inv_expr in ext['invariants']:
        writer_map = writers.get(store)
        if not writer_map:
            continue  # no writer here -> preservation unestablished; do not promote (sound)
        preserved = all(any(implies(e, inv_expr) for e in exprs)
                        for exprs in writer_map.values())
        if preserved:
            invariants.add(inv_expr)
        else:
            obligations.append({'store': store, 'expr': inv_expr,
                                'outcome': 'invariant_not_preserved', 'severity': 'error'})

    # coupling: the positive per-store guarantees (complement of the shift
    # obligations). find_resolved_couplings carries its own kernel fallback.
    from process_bigraph.wire_check import find_resolved_couplings
    coupling = tuple(find_resolved_couplings(composite))

    return CompositeContract(
        requires=tuple(sorted(requires)),
        ensures=tuple(sorted(ensures)),
        frame=frame,
        invariants=tuple(sorted(invariants)),
        obligations=tuple(obligations),
        cost=_sum_cost(ext['costs'], ext['edge_count']),
        coupling=coupling,
    )
