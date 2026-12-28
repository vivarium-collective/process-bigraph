"""Opt-in check that wiring does not change what an update means (issue #210, Q7).

A port's type decides how its updates merge into a store: a plain numeric port
is summed, an ``overwrite[...]`` port replaces (see
``docs/concepts/port-merge-contracts.md``). But the store has one type, shared
by every port wired to it. If any one of them, even an input, declares
``overwrite[float]``, the whole store becomes ``overwrite[float]``, and a
process that declared a plain ``float`` and returns a change now has that
change written over the store instead of added to it. Nothing raises.

A Composite setting ``check_wires`` in {off, record, raise}; off by default and
zero-cost. When on, ``Composite.initialize`` compares every wired output port
with the store it lands in, once, and reports each place where the store would
replace or ignore an update that the port declares as something else.

The opposite direction is not reported because it is not a hazard: an
``overwrite`` output wired to a plain store keeps its meaning. The store takes
on the port's wrapper, or, for a process writing its own ``interval``, the
engine applies the wrapper when it writes the update.

Units are not compared.

The check runs when process instances already exist but before any step runs,
and re-runs whenever a structural update changes the edges (a division daughter,
an ``_add``-ed agent), so every edge the update *realizes* is covered by the
same mode (``record`` updates ``composite.wire_shifts``; ``raise`` fails loud).
It audits what exists: an added subtree whose edge does not instantiate mid-run
(e.g. a deeply nested compartment the realize path leaves unrealized) has no
producer to shift, so it is simply not yet covered — a limitation of structural
realization, not of the check. Call ``find_wire_shifts(composite)`` to check a
composite at any other time.
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

from bigraph_schema import resolve_path
from bigraph_schema.schema import (
    And, Array, Boolean, Const, List as ListSchema, Map, Number, Or, Overwrite,
    Path, Quote, Set as SetSchema, String, Tree, Tuple as TupleSchema, Wrap, Xor)

try:
    # bigraph-schema owns the type system, so it owns the schema -> coupling
    # classification. Driving the leaf through coupling_of means a rename of a
    # bigraph-schema-internal schema class cannot silently degrade detection to
    # a false negative (the concern #319's review raised).
    from bigraph_schema.coupling import coupling_of, couples
except ImportError:  # release gap: an older bigraph-schema without coupling.py
    coupling_of = None
    couples = None

CHECK_MODES = ('off', 'record', 'raise')

StorePath = Tuple[Any, ...]


class WireSemanticsError(Exception):
    """Raised in ``raise`` mode when wiring changes what an update means."""


@dataclass(frozen=True)
class WireShift:
    """One output port whose updates the store would apply differently."""

    path: StorePath            # the process or step
    cls: str
    port: str                  # dotted when the difference is inside the port
    store: StorePath
    declared: Optional[str]    # how the port's own type applies an update (or units, or None)
    applied: Optional[str]     # how the store will apply it (or units, or None)
    declared_by: Tuple[str, ...] = ()   # other ports that gave the store its type

    def __str__(self) -> str:
        # declared/applied hold an update mode on a mode shift, or a units
        # string (or None) on a Phase-3 dimension shift — render both.
        declared = _DESCRIBE.get(self.declared) or (
            f'units {self.declared!r}' if self.declared else 'no units')
        applied = _DESCRIBE.get(self.applied) or (
            f'units {self.applied!r}' if self.applied else 'no units')
        text = (f'{self.cls} at {_fmt(self.path)!r}: output {self.port!r} declares '
                f'{declared}, but store {_fmt(self.store)!r} {applied}')
        if self.declared_by:
            text += f' (declared by {", ".join(self.declared_by)})'
        return text


_DESCRIBE = {
    'add': 'updates that are added',
    'append': 'updates that are appended',
    'union': 'updates that are merged into a set',
    'merge': 'updates that are merged key by key',
    'or': 'updates that are combined with "or"',
    'and': 'updates that are combined with "and"',
    'xor': 'updates that are combined with "xor"',
    'replace': 'replaces its value with each update',
    'keep': 'is constant and ignores updates',
}


@dataclass(frozen=True)
class ResolvedCoupling:
    """A shared store whose coupling is resolved and safe: it has at least one
    producer and no wired output shifts how its updates apply. The positive
    complement of :class:`WireShift` — the guarantee a trust/MCP consumer reads.
    """

    store: StorePath           # the wired store
    update_mode: Optional[str]  # how the store applies updates (coupling_of)
    dimension: Optional[str]   # the store's declared units, or None
    producers: int             # how many wired outputs write it
    trust: str = 'structural'  # the type is the evidence -> structural tier


def validate_mode(mode: Optional[str]) -> str:
    mode = mode or 'off'
    if mode not in CHECK_MODES:
        raise ValueError(f'check_wires must be one of {CHECK_MODES}, got {mode!r}')
    return mode


def _fmt(path: StorePath) -> str:
    return '/'.join(str(step) for step in path)


def _unwrap(schema: Any) -> Any:
    """Strip wrappers whose ``apply`` defers to the wrapped type (``maybe``,
    the ``divide_*`` family), keeping the ones that change it."""
    while isinstance(schema, Wrap) and not isinstance(schema, (Overwrite, Const, Quote)):
        schema = schema._value
    return schema


def _update_rule_local(schema: Any) -> Optional[str]:
    """Fallback kernel for a bigraph-schema that predates ``coupling.py``.
    Mirrors ``coupling_of(schema).update_mode`` exactly (a parity test guards
    the two); used only when the coupling module cannot be imported."""
    schema = _unwrap(schema)
    if isinstance(schema, (Overwrite, Quote, String, Path)):
        return 'replace'
    if isinstance(schema, Const):
        return 'keep'
    for bool_type, rule in ((Or, 'or'), (And, 'and'), (Xor, 'xor'), (Boolean, 'replace')):
        if isinstance(schema, bool_type):
            return rule
    if isinstance(schema, (Number, Array)):
        return 'add'
    if isinstance(schema, ListSchema):
        return 'append'
    if isinstance(schema, SetSchema):
        return 'union'
    if isinstance(schema, (Map, Tree, dict)):
        return 'merge'
    return None


def update_rule(schema: Any) -> Optional[str]:
    """How ``apply`` treats an update for ``schema``, or ``None`` when the type
    has no single answer (``union``, ``any``, custom nodes) and is not judged.
    Delegates to the bigraph-schema coupling kernel; falls back to the local
    mirror against an older bigraph-schema without it."""
    if coupling_of is not None:
        return coupling_of(schema).update_mode
    return _update_rule_local(schema)


def _states_own_rule(schema: Any) -> bool:
    """True when the port states its own apply rule — a self-asserting wrapper
    (``Overwrite``/``Const``/``Quote``). A CLASS fact (not the port's update
    mode): a plain ``string``/``boolean``/``path`` has mode ``replace`` but does
    NOT state its own rule, so a ``const`` store ignoring its update is still a
    shift. Read from the coupling kernel (so it is not an ``isinstance`` against
    bigraph-schema internals); falls back locally."""
    if coupling_of is not None:
        return coupling_of(schema).states_own_rule
    return isinstance(_unwrap(schema), (Overwrite, Const, Quote))


def iter_shifts(port: Any, store: Any, path: StorePath = ()) -> Iterator[Tuple[StorePath, str, str]]:
    """Yield ``(path inside the port, declared rule, applied rule)`` wherever
    ``store`` replaces or ignores an update that ``port`` declares otherwise."""
    port, store = _unwrap(port), _unwrap(store)
    if _states_own_rule(port):
        return      # the port states its own rule, and the engine honours it
    declared, applied = update_rule(port), update_rule(store)
    if declared is None or applied is None:
        return
    if applied in ('replace', 'keep'):
        # a leaf hazard: the store replaces or ignores the update. couples is the
        # per-level verdict (not own-rule, not unjudged, store mode in replace/keep
        # & != producer mode); it is exactly ``declared != applied`` here.
        if couples is not None:
            if not couples(coupling_of(port), coupling_of(store)).ok:
                yield path, declared, applied
        elif declared != applied:
            yield path, declared, applied
        return

    if declared in ('or', 'and', 'xor') and applied in ('or', 'and', 'xor'):
        # Phase 2: both sides declare an explicit boolean-combine mode; a leaf
        # hazard when they differ (the store combines the update differently
        # than the producer declared). Gated through couples (the kernel), with
        # the same ``declared != applied`` fallback when it is unavailable.
        if couples is not None:
            if not couples(coupling_of(port), coupling_of(store)).ok:
                yield path, declared, applied
        elif declared != applied:
            yield path, declared, applied
        return

    if isinstance(port, dict) and isinstance(store, (dict, Map)):
        for key, sub in port.items():
            if isinstance(key, str) and key.startswith('_'):
                continue
            target = store._value if isinstance(store, Map) else store.get(key)
            if target is not None:
                yield from iter_shifts(sub, target, path + (key,))
    elif isinstance(port, Map) and isinstance(store, Map):
        yield from iter_shifts(port._value, store._value, path + ('*',))
    elif isinstance(port, Map) and isinstance(store, dict):
        for key, target in store.items():
            if not (isinstance(key, str) and key.startswith('_')):
                yield from iter_shifts(port._value, target, path + (key,))
    elif isinstance(port, Tree) and isinstance(store, Tree):
        yield from iter_shifts(port._leaf, store._leaf, path + ('*',))
    elif isinstance(port, TupleSchema) and isinstance(store, TupleSchema):
        for index, (sub, target) in enumerate(zip(port._values, store._values)):
            yield from iter_shifts(sub, target, path + (index,))
    else:
        # Phase 3: a scalar leaf the mode branches above did not handle (e.g. an
        # additive store). A units (dimension) shift is silent in core (passes
        # as scale 1.0) — consult couples' dimension verdict, reporting the units
        # involved. The replace/keep and combine leaves above already route
        # through couples (which now judges units too) and returned. Needs the
        # kernel; without it the fallback cannot judge units.
        if couples is not None and coupling_of is not None:
            producer, resolved = coupling_of(port), coupling_of(store)
            if (producer.dimension or resolved.dimension) \
                    and not couples(producer, resolved).ok:
                yield path, producer.dimension, resolved.dimension


def _iter_wires(ports: Dict[str, Any], wires: Any, parent: StorePath,
                prefix: StorePath = ()) -> Iterator[Tuple[StorePath, Any, StorePath]]:
    """Yield ``(port path, port schema, absolute store path)`` for each wire,
    following nested wiring into the port's own structure."""
    if not isinstance(wires, dict) or not isinstance(ports, dict):
        return
    for key, wire in wires.items():
        schema = ports.get(key)
        if schema is None:
            continue
        if isinstance(wire, dict):
            yield from _iter_wires(schema, wire, parent, prefix + (key,))
        elif isinstance(wire, (list, tuple)):
            store = resolve_path(tuple(parent) + tuple(wire))
            if isinstance(store, tuple):
                yield prefix + (key,), schema, store


def _edge_ports(node: Dict[str, Any], role: str, core: Any) -> Dict[str, Any]:
    """The edge's declared ports, with any ``_inputs``/``_outputs`` override."""
    instance = node.get('instance')
    declared = dict((getattr(instance, role)() if instance is not None else None) or {})
    override = node.get(f'_{role}')
    if isinstance(override, dict):
        declared.update(override)
    return {key: core.access(schema) for key, schema in declared.items()}


def find_wire_shifts(composite: Any) -> List[WireShift]:
    """Every wired output whose updates ``composite`` applies differently from
    what the port declares. Reads the live wiring and never changes it."""
    core = composite.core
    outputs = []
    wrapped_at: Dict[StorePath, List[Tuple[StorePath, str]]] = {}

    for edge_path, node in composite.edge_paths.items():
        if not isinstance(node, dict):
            continue
        edge_path = tuple(edge_path)
        for role in ('inputs', 'outputs'):
            ports = _edge_ports(node, role, core)
            for port, schema, store in _iter_wires(ports, node.get(role), edge_path[:-1]):
                if _states_own_rule(schema):
                    label = f'{_fmt(edge_path)!r} {role[:-1]} {_fmt(port)!r}'
                    wrapped_at.setdefault(store, []).append((edge_path, label))
                if role == 'outputs':
                    outputs.append((edge_path, type(node.get('instance')).__name__,
                                    port, schema, store))

    shifts = []
    for edge_path, cls, port, schema, store in outputs:
        try:
            store_schema, _ = core.traverse(composite.schema, composite.state, list(store))
        except Exception:  # noqa: BLE001 - a store that cannot be read is not judged
            continue
        for inner, declared, applied in iter_shifts(schema, store_schema):
            shifts.append(WireShift(
                path=edge_path, cls=cls,
                port='.'.join(str(step) for step in port + inner),
                store=store + inner, declared=declared, applied=applied,
                declared_by=tuple(label for _, label in wrapped_at.get(store, ()))))
    return shifts


def _on_same_line(a: StorePath, b: StorePath) -> bool:
    """True when paths ``a`` and ``b`` lie on one root-to-leaf line: one is a
    prefix of the other (equal counts). A hazard at a nested leaf therefore
    taints both that leaf and every container it sits in."""
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def find_resolved_couplings(composite: Any) -> List[ResolvedCoupling]:
    """Every shared store whose coupling is resolved and safe: it has at least
    one wired output and no detected shift lies on its path. The positive
    complement of :func:`find_wire_shifts` — a store that shift touches is
    reported there, never here. Reads the live wiring and never changes it.
    Empty when the coupling kernel is absent (an older bigraph-schema), since
    the store's mode and units come from it.

    The exclusion is driven by ``find_wire_shifts``'s own output, keyed at the
    nested-leaf granularity it uses (``store + inner``), so a producer that
    writes a whole container which shifts at an inner leaf and a second producer
    that writes that leaf directly can never collide on one path being both an
    obligation and a guarantee: any store on the same root-to-leaf line as a
    hazard is withheld."""
    if coupling_of is None:
        return []
    core = composite.core
    # Authoritative hazards, at the exact (store + inner) paths the detector uses.
    hazards = [shift.store for shift in find_wire_shifts(composite)]

    producers: Dict[StorePath, int] = {}
    for edge_path, node in composite.edge_paths.items():
        if not isinstance(node, dict):
            continue
        edge_path = tuple(edge_path)
        ports = _edge_ports(node, 'outputs', core)
        for port, schema, store in _iter_wires(ports, node.get('outputs'), edge_path[:-1]):
            producers[store] = producers.get(store, 0) + 1

    resolved = []
    for store, count in sorted(producers.items()):
        if any(_on_same_line(store, hazard) for hazard in hazards):
            continue
        try:
            store_schema, _ = core.traverse(
                composite.schema, composite.state, list(store))
        except Exception:  # noqa: BLE001 - unreadable store is not guaranteed
            continue
        coupling = coupling_of(store_schema)
        resolved.append(ResolvedCoupling(
            store=store, update_mode=coupling.update_mode,
            dimension=coupling.dimension, producers=count))
    return resolved


def check_wires(composite: Any, mode: str,
                previous: Optional[List[WireShift]] = None) -> List[WireShift]:
    """Run the check for ``mode``: ``raise`` raises ``WireSemanticsError``
    listing every shift; ``record`` returns them and emits one ``wire.shift``
    event per shift. ``previous`` (the shifts from an earlier check on this
    composite) suppresses re-emission of shifts already reported, so a
    structural re-check reports only the *newly* introduced hazards rather than
    re-warning each tick about an unchanged one; the returned list is always the
    full current set."""
    if mode == 'off':
        return []
    shifts = find_wire_shifts(composite)
    if shifts and mode == 'raise':
        raise WireSemanticsError(
            'wiring changes what these updates mean:\n  '
            + '\n  '.join(str(shift) for shift in shifts))
    emitter = getattr(composite, '_em', None)
    if emitter is not None:
        already = set(previous or ())
        for shift in shifts:
            if shift in already:
                continue  # reported at an earlier check -> do not re-emit
            emitter.event('wire.shift', level='warning', component='wire_check',
                          path=list(shift.path), cls=shift.cls, port=shift.port,
                          store=list(shift.store), declared=shift.declared,
                          applied=shift.applied, declared_by=list(shift.declared_by))
    return shifts
