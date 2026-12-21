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

from bigraph_schema.contract import resolve_contract
from bigraph_schema.contract_expr import parse as _parse, names_in as _names_in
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


def audit_composite(composite):
    """Audit a live :class:`Composite`'s wiring. Returns a
    :class:`bigraph_schema.contract_discharge.WiringReport`. Requires a
    bigraph-schema that provides ``contract_discharge``."""
    try:
        from bigraph_schema.contract_discharge import audit_wiring
    except ImportError as exc:  # pragma: no cover - exercised by the release gap
        raise ImportError(
            "audit_composite requires bigraph_schema.contract_discharge "
            "(the wire-discharge engine); upgrade bigraph-schema to a version "
            "that provides it."
        ) from exc

    stores: dict = {}

    def _slot(store):
        return stores.setdefault(store, {'producers': [], 'consumers': []})

    for edge_path, node in composite.edge_paths.items():
        instance = node.get('instance') if isinstance(node, dict) else None
        if instance is None:
            continue
        contract = resolve_contract(instance)
        if contract is None:
            continue
        in_store = {port: _resolve_wire(edge_path, wire)
                    for port, wire in (node.get('inputs') or {}).items()}
        out_store = {port: _resolve_wire(edge_path, wire)
                     for port, wire in (node.get('outputs') or {}).items()}
        for cond in contract.conditions(kind='pre'):     # requires
            expr = _subst_tol(cond.get('expr', ''), cond.get('tol', 0.0))
            found = _restrict(expr, 'inputs', in_store)
            if found:
                _slot(found[0])['consumers'].append(found[1])
        for cond in contract.conditions(kind='post'):    # ensures
            expr = _subst_tol(cond.get('expr', ''), cond.get('tol', 0.0))
            found = _restrict(expr, 'outputs', out_store)
            if found:
                _slot(found[0])['producers'].append(found[1])

    bridge_inputs = {_resolve_wire((), wire)
                     for wire in ((composite.bridge or {}).get('inputs') or {}).values()}
    return audit_wiring(stores, bridge_inputs=bridge_inputs)
