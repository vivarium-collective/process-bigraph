"""Unified composite declaration for process-bigraph.

A CompositeSpec is the declarative descriptor a composite is authored as —
either inline data (``state`` + optional ``schema``) for a static composite, or
a ``builder`` callable for a generator composite. It carries the dashboard/UI
metadata (parameters, default_n_steps, visualizations, analyses, emitters,
requires) and produces a runtime ``process_bigraph.Composite``.

This unifies (and is the new home of) the two front-ends that previously lived
separately in pbg-superpowers: the static ``composite_spec`` spec-file format
and the ``composite_generator`` decorator. Those become thin shims over this.
"""
from __future__ import annotations

import re
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Callable, Any

logger = logging.getLogger(__name__)

CANONICAL_TYPES = {"integer", "float", "string", "boolean", "list", "map"}

_TYPE_ALIASES = {
    "integer": "integer", "int": "integer",
    "float": "float", "number": "float", "double": "float",
    "string": "string", "str": "string",
    "boolean": "boolean", "bool": "boolean",
    "list": "list", "array": "list",
    "map": "map", "object": "map", "dict": "map",
}


def normalize_type(t: str) -> str:
    """Map a parameter ``type`` string onto the canonical vocabulary.

    Known aliases collapse (int→integer, number→float, bool→boolean,
    object→map, array→list); an unknown type passes through unchanged.
    """
    return _TYPE_ALIASES.get(t, t)


_FULL_PLACEHOLDER = re.compile(r"^\$\{([a-zA-Z_][a-zA-Z0-9_]*)\}$")
_INLINE_PLACEHOLDER = re.compile(r"\$\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def _cast(value: Any, declared_type: "str | None") -> Any:
    if declared_type is None:
        return value
    t = normalize_type(declared_type)
    if t == "float":
        return float(value)
    if t == "integer":
        return int(value)
    if t == "string":
        return str(value)
    if t == "boolean":
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return bool(value)
    return value


class ParameterTypeError(TypeError):
    """A parameter value that does not fit its declared type."""


_TRUE_WORDS = ("true", "1", "yes", "on")
_FALSE_WORDS = ("false", "0", "no", "off")

_VALIDATION_CORE = None


def _validation_core(core=None):
    """A core to type-check parameter values against.

    Prefers the caller's core; otherwise builds a base-types-only core once.
    ``allocate_core()`` costs seconds because it walks every installed
    package, and checking ``float``/``integer``/``string``/``boolean`` needs
    none of that — keeping ``to_document`` the cheap dict walk it has always
    been.
    """
    if core is not None:
        return core

    global _VALIDATION_CORE
    if _VALIDATION_CORE is None:
        from bigraph_schema import Core
        from bigraph_schema.schema import BASE_TYPES
        _VALIDATION_CORE = Core(BASE_TYPES)
    return _VALIDATION_CORE


def _reject(name, declared, value, why):
    label = f"parameter '{name}'" if name else "parameter"
    raise ParameterTypeError(
        f"{label} is declared '{declared}' but got {value!r} "
        f"({type(value).__name__}): {why}")


def _coerce(value, declared_type, name=None, core=None):
    """Coerce a parameter value to its declared type, refusing to mangle it.

    ``_cast`` coerced silently: ``int(3.7)`` quietly became ``3`` and any
    unrecognized string quietly became ``False``, so a typo in an override
    produced a plausible-looking but wrong simulation. The coercions callers
    genuinely rely on still pass — an ``int`` for a ``float`` parameter, a
    numeric string from a form field — but a lossy or meaningless one now
    raises, naming the parameter, its declared type and the offending value.

    The coerced result is then checked against the declared type with
    ``core.check``. A declared type this core does not know is left alone
    rather than guessed at.
    """
    if declared_type is None:
        return value

    declared = normalize_type(declared_type)

    if value is None:
        _reject(name, declared, value, "no value was supplied")

    # bool is a subclass of int, so it would silently satisfy the numeric
    # coercions; a boolean where a number belongs is a mistake, not a widening.
    if declared in ("float", "integer") and isinstance(value, bool):
        _reject(name, declared, value, "a boolean is not a number")

    if declared == "float":
        if isinstance(value, str):
            try:
                float(value)
            except ValueError:
                _reject(name, declared, value, "not a number")
        elif not isinstance(value, (int, float)):
            _reject(name, declared, value, "not a number")

    elif declared == "integer":
        if isinstance(value, float) and value != int(value):
            _reject(name, declared, value,
                    "would lose its fractional part")
        elif isinstance(value, str):
            try:
                int(value)
            except ValueError:
                _reject(name, declared, value, "not a whole number")
        elif not isinstance(value, (int, float)):
            _reject(name, declared, value, "not a whole number")

    elif declared == "boolean":
        if isinstance(value, str):
            if value.strip().lower() not in _TRUE_WORDS + _FALSE_WORDS:
                _reject(name, declared, value,
                        f"not a recognized boolean "
                        f"(use one of {list(_TRUE_WORDS + _FALSE_WORDS)})")
        elif not isinstance(value, (bool, int)):
            _reject(name, declared, value, "not a boolean")

    elif declared in ("list", "map"):
        expected = list if declared == "list" else dict
        if not isinstance(value, expected):
            _reject(name, declared, value, f"not a {declared}")

    coerced = _cast(value, declared_type)

    # Final guarantee: the coerced value really is of the declared type.
    #
    # An unrecognized declared type (a workspace type this core does not
    # define) is left alone — but *asked about* rather than discovered by
    # catching whatever `check` throws. A blanket `except Exception: return
    # coerced` here made "this core doesn't know that type" and "the type
    # checker itself broke" the same outcome: the value passed through
    # unvalidated either way, so a genuine bug in `check` silently disabled
    # parameter validation for every spec. `access` answers the question
    # directly — it hands back a schema for a type it knows and the bare
    # string for one it doesn't — and any failure inside `check` now
    # propagates instead of being read as permission.
    validation_core = _validation_core(core)
    if isinstance(validation_core.access(declared), str):
        return coerced

    if not validation_core.check(declared, coerced):
        _reject(name, declared, value,
                f"resolved to {coerced!r}, which is not a valid {declared}")

    return coerced


def _resolve_value(value, params, overrides, core=None):
    if not isinstance(value, str):
        return value
    m = _FULL_PLACEHOLDER.match(value)
    if m:
        pname = m.group(1)
        if pname not in params:
            raise KeyError(f"parameter '{pname}' referenced in state but not declared")
        pdef = params[pname]
        raw = overrides.get(pname, pdef.get("default"))
        if raw is None and "default" not in pdef:
            raise KeyError(f"parameter '{pname}' has no default and no override")
        return _coerce(raw, pdef.get("type"), name=pname, core=core)
    if _INLINE_PLACEHOLDER.search(value):
        def repl(match):
            pname = match.group(1)
            if pname not in params:
                raise KeyError(f"parameter '{pname}' referenced in state but not declared")
            raw = overrides.get(pname, params[pname].get("default"))
            return str(raw)
        return _INLINE_PLACEHOLDER.sub(repl, value)
    return value


def substitute_parameters(state, params, overrides=None, core=None):
    """Recursively substitute ``${name}`` placeholders. Returns a new structure.

    Each substituted value is type-checked against its declared parameter type
    (see :func:`_coerce`); ``core`` is only needed to resolve a declared type
    the base types do not cover.
    """
    overrides = overrides or {}
    if isinstance(state, dict):
        return {k: substitute_parameters(v, params, overrides, core) for k, v in state.items()}
    if isinstance(state, list):
        return [substitute_parameters(v, params, overrides, core) for v in state]
    return _resolve_value(state, params, overrides, core)


def _resolve_builder(builder, module, core=None):
    """Resolve a builder callable; a dotted ``pkg.mod:fn`` string is imported.

    The import is gated by the bigraph-schema allowlist (GHSA-4985-344h-4qmm) so a
    document-supplied builder cannot name an arbitrary module; pass ``core`` to
    honor the resolving core's registered/allowed modules."""
    if callable(builder):
        return builder
    from bigraph_schema import safe_import, check_resolved
    mod_name, _, qual = str(builder).partition(":")
    mod = safe_import(mod_name or module, sink='composite builder', core=core)
    obj = mod
    for part in qual.split("."):
        obj = getattr(obj, part)
    # Re-check the drilled-into object's origin: a ``:qual`` can walk from an
    # allowed module into a re-exported stdlib callable (GHSA-4985-344h-4qmm).
    return check_resolved(obj, sink='composite builder', core=core)


def _iter_edge_intervals(node):
    """Yield the numeric ``interval`` of every edge node in a state tree.

    An edge node is a dict that declares an ``interval`` together with an
    edge marker (``_type`` of ``process``/``step`` or an ``address``). The
    extra marker keeps an unrelated dict that happens to carry an ``interval``
    key from being mistaken for a process.
    """
    if isinstance(node, dict):
        interval = node.get("interval")
        is_edge = (
            node.get("_type") in ("process", "step") or "address" in node)
        if is_edge and isinstance(interval, (int, float)) and not isinstance(
                interval, bool):
            yield interval
        for value in node.values():
            yield from _iter_edge_intervals(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_edge_intervals(value)


def _derive_global_time_precision(doc):
    """Derive a ``global_time_precision`` from a document's edge intervals.

    Returns the shared decimal precision when every edge interval in the
    document lives on one decimal grid (e.g. all on the 0.1 grid -> 1), else
    ``None`` (no intervals, or a mix of grids we must not round across).
    """
    from process_bigraph.composite import shared_time_precision

    state = doc.get("state", doc) if isinstance(doc, dict) else doc
    return shared_time_precision(_iter_edge_intervals(state))


@dataclass
class CompositeSpec:
    id: str
    name: str
    description: str = ""
    tags: list = field(default_factory=list)
    parameters: dict = field(default_factory=dict)
    default_n_steps: "int | None" = None
    # Preferred run duration as a unit-bearing quantity string, e.g. "2 hours",
    # "500 years" — the composite's own run timescale (typically coarser than
    # its internal processes' intervals). A UI hint for the Run window; it does
    # not change the engine (runs still advance in steps). None = unset.
    preferred_time: "str | None" = None
    visualizations: list = field(default_factory=list)
    analyses: list = field(default_factory=list)
    emitters: list = field(default_factory=list)
    requires: dict = field(default_factory=dict)
    schema: dict = field(default_factory=dict)
    state: "dict | None" = None
    builder: "Callable | str | None" = None
    default_state_ref: "str | None" = None
    module: str = ""
    core_extensions: list = field(default_factory=list)
    # Short modeling-method tags, e.g. ["PHREEQC speciation", "FiPy FVM transport"].
    # Optional + backward-compatible; old composites that declare none get [].
    methods: list = field(default_factory=list)
    # Honest label for whether this composite wraps a genuine simulator
    # ("real") or is a coarse-grained hand-rolled reproduction ("reproduction").
    # Empty string when undeclared. Optional + backward-compatible.
    fidelity: str = ""
    global_time_precision: "float | int | None" = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("CompositeSpec.name is required (non-empty string)")
        has_state = self.state is not None
        has_builder = self.builder is not None
        if has_state == has_builder:
            raise ValueError("CompositeSpec needs exactly one of `state` or `builder`")
        if has_builder and self.schema:
            raise ValueError("`schema` is for static specs; a generator's schema comes "
                             "from the builder document")
        if self.default_state_ref is not None and not has_builder:
            raise ValueError("`default_state_ref` requires a `builder`")
        # normalize parameter types (non-mutating rebuild)
        self.parameters = {
            k: ({**v, "type": normalize_type(v["type"])}
                if isinstance(v, dict) and "type" in v else v)
            for k, v in self.parameters.items()
        }

    @property
    def kind(self) -> str:
        return "generator" if self.builder is not None else "spec"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("core_extensions", None)  # callables are not serializable
        if callable(self.builder):
            module = self.module if self.module else getattr(self.builder, '__module__', '')
            d["builder"] = f"{module}:{self.builder.__name__}"
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CompositeSpec":
        d = dict(d)
        d.pop("core_extensions", None)
        return cls(**d)

    @classmethod
    def from_file(cls, path) -> "CompositeSpec":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            import yaml
            raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise ValueError(f"composite spec {path} must parse to a dict")
        name = raw.get("name")
        # id: prefer an explicit id, else "<file-stem-stripped>.<name>"; keep stable + simple
        stem = path.name.replace(".composite.yaml", "").replace(".composite.json", "")
        spec_id = raw.get("id") or f"{stem}.{name}"
        builder = raw.get("builder")
        return cls(
            id=spec_id, name=name, description=raw.get("description", ""),
            tags=list(raw.get("tags") or []),
            parameters=dict(raw.get("parameters") or {}),
            default_n_steps=raw.get("default_n_steps"),
            preferred_time=raw.get("preferred_time"),
            visualizations=list(raw.get("visualizations") or []),
            analyses=list(raw.get("analyses") or []),
            emitters=list(raw.get("emitters") or []),
            requires=dict(raw.get("requires") or {}),
            schema=dict(raw.get("schema") or {}) if builder is None else {},
            state=raw.get("state") if builder is None else None,
            builder=builder,
            default_state_ref=raw.get("default_state_ref"),
            module=raw.get("module", ""),
            methods=list(raw.get("methods") or []),
            fidelity=raw.get("fidelity", ""),
            global_time_precision=raw.get("global_time_precision"),
        )

    def _merged_params(self, overrides):
        overrides = overrides or {}
        unknown = set(overrides) - set(self.parameters)
        if unknown:
            raise KeyError(f"unknown override(s): {sorted(unknown)}")
        merged = {k: v.get("default") for k, v in self.parameters.items()}
        merged.update(overrides)
        return merged

    def to_document(self, overrides=None, core=None, emit=True) -> dict:
        """Build the composite document.

        ``emitters`` is a first-class field of a spec, so the document it
        produces carries the declared sinks — otherwise a composite built
        through this API observes nothing. Pass ``emit=False`` for the bare
        document (e.g. to inspect or re-emit it under different sinks).
        """
        # Validate overrides for both static and generator specs
        self._merged_params(overrides)
        if self.kind == "spec":
            doc = {
                "schema": substitute_parameters(self.schema, self.parameters, overrides, core),
                "state": substitute_parameters(self.state, self.parameters, overrides, core),
            }
        else:
            fn = _resolve_builder(self.builder, self.module, core=core)
            doc = fn(core=core, **self._merged_params(overrides))

        doc = self._with_global_time_precision(doc)
        return self._with_emitters(doc, core) if emit else doc

    def _with_global_time_precision(self, doc):
        """Carry ``global_time_precision`` as a top-level document key.

        A ``Composite`` reads ``global_time_precision`` from the top level of
        its document (``config_schema['global_time_precision']``) and uses it to
        round each step's target time. Without it, ``global_time`` is a running
        float sum of intervals, so e.g. ten ``interval: 0.1`` steps reach
        ``0.9999999999999999`` and non-dyadic intervals can drop a final step.
        ``CompositeSpec`` dropped the key entirely; this restores it.

        An explicit ``global_time_precision`` on the spec always wins. A
        document that already carries one (e.g. from a generator builder) is
        left untouched. Otherwise the precision is auto-derived from the edge
        intervals in the document — but only when every interval shares one
        decimal grid, so a mixed-grid document is left alone rather than
        rounded to a grid that does not fit all of its processes.

        The key is a top-level ``Composite`` config field, so it is only added
        to a proper document (one with a ``state`` key). A builder that returns
        a bare state tree is left untouched rather than having a config key
        injected into its state.
        """
        if not isinstance(doc, dict) or "state" not in doc:
            return doc
        if self.global_time_precision is not None:
            return {**doc, "global_time_precision": self.global_time_precision}
        if "global_time_precision" in doc:
            return doc
        derived = _derive_global_time_precision(doc)
        if derived is None:
            return doc
        return {**doc, "global_time_precision": derived}

    def _with_emitters(self, doc, core=None):
        """Install this spec's declared emitters into a built document.

        The declared ``emitters`` are a *default* observation sink, applied
        only when the builder produced a document that observes nothing. A
        builder that already installs and configures its own emitter — e.g. a
        workspace generator that resolves a run-specific ``out_dir`` and nests
        a fully-built emitter instance inside an agent sub-composite — keeps
        it untouched: reinstalling the bare declaration on top would add a
        second, differently-configured sink (which, for a ParquetEmitter,
        realizes with an empty ``out_dir`` and fails). A composite built
        through the pure API whose builder installs no sink still gets the
        declared one, so the pure-API path is not left observing nothing.

        Installing is idempotent — the declared sinks land at fixed
        ``emitter`` / ``emitter_<i>`` keys — so a caller that installs the same
        declaration again rewrites the same slots rather than adding a second
        sink.
        """
        from process_bigraph.emitter import install_emitters, document_has_emitter

        if not self.emitters or not isinstance(doc, dict):
            return doc

        if "state" in doc:
            state = doc["state"] or {}
            if document_has_emitter(state, core):
                return doc
            return {**doc, "state": install_emitters(state, self.emitters, core=core)}

        # A builder that returned a bare state tree.
        if document_has_emitter(doc, core):
            return doc
        return install_emitters(doc, self.emitters, core=core)

    def to_composite(self, overrides=None, core=None, emit=True):
        from process_bigraph import Composite, allocate_core
        if core is None:
            core = allocate_core()
        for ext in self.core_extensions:
            ext(core)
        doc = self.to_document(overrides, core=core, emit=emit)
        return Composite(doc, core=core)

    def default_state(self, base_dir=None) -> "dict | None":
        if self.state is not None:
            return self.state
        if self.default_state_ref and base_dir is not None:
            artifact = Path(base_dir) / self.default_state_ref
            if artifact.is_file():
                data = json.loads(artifact.read_text(encoding="utf-8"))
                return data.get("state", data)
        return None


def regenerate_default_state(spec: CompositeSpec, base_dir, core=None) -> "Path":
    """Run a generator's builder with default params, serialize the materialized
    state, and write the ``default_state_ref`` artifact (+ a provenance stamp).

    This is the one step that needs the heavy build environment (e.g. a ParCa
    cache for v2ecoli baseline). Display thereafter reads the artifact, no build.
    """
    if spec.kind != "generator" or not spec.default_state_ref:
        raise ValueError("regenerate_default_state requires a generator with default_state_ref")
    comp = spec.to_composite(core=core)
    state = comp.serialize_state()
    param_sig = {k: v.get("default") for k, v in spec.parameters.items()}
    out = Path(base_dir) / spec.default_state_ref
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"state": state, "_provenance": {"param_signature": param_sig}},
                              indent=2), encoding="utf-8")
    return out


_REGISTRY: "dict[str, CompositeSpec]" = {}


def register(spec: CompositeSpec) -> None:
    _REGISTRY[spec.id] = spec


def get(spec_id: str) -> "CompositeSpec | None":
    return _REGISTRY.get(spec_id)


def all_specs() -> "dict[str, CompositeSpec]":
    return dict(_REGISTRY)


def clear_registry() -> None:
    _REGISTRY.clear()


def composite_spec(*, name, description="", parameters=None, visualizations=None,
                   emitters=None, analyses=None, tags=None, default_n_steps=None,
                   preferred_time=None, core_extensions=None, default_state_ref=None,
                   methods=None, fidelity=""):
    """Decorator: register a generator function as a CompositeSpec.

    The wrapped fn becomes the spec's ``builder``; its id is
    ``"<fn.__module__>.<name>"``. Returns the original fn unchanged.

    ``methods`` / ``fidelity`` are optional modeling-provenance metadata (see
    the :class:`CompositeSpec` field docs): a list of short method tags and a
    ``"real"``/``"reproduction"`` honesty label. Both default to empty.
    """
    def decorate(fn):
        spec = CompositeSpec(
            id=f"{fn.__module__}.{name}",
            name=name,
            description=description or (fn.__doc__ or "").strip().split("\n")[0],
            tags=list(tags or []),
            parameters=dict(parameters or {}),
            default_n_steps=default_n_steps,
            preferred_time=preferred_time,
            visualizations=list(visualizations or []),
            analyses=list(analyses or []),
            emitters=list(emitters or []),
            builder=fn,
            module=fn.__module__,
            default_state_ref=default_state_ref,
            core_extensions=list(core_extensions or []),
            methods=list(methods or []),
            fidelity=fidelity or "",
        )
        register(spec)
        return fn
    return decorate


# --- spec-generator plugin surface -------------------------------------------
#
# The engine must NOT hard-import any downstream skills package to find code
# generators (that is a dependency inversion). Instead it exposes two inbound
# registration surfaces that downstream packages (e.g. pbg_superpowers) plug
# into; ``discover_specs`` fans out over both:
#
#   1. The ``process_bigraph.spec_generators`` setuptools entry-point group.
#      A package declares e.g.::
#
#          [project.entry-points."process_bigraph.spec_generators"]
#          pbg_superpowers = "pbg_superpowers.composite_generator:discover_generators"
#
#      Each entry point loads to a zero-arg callable whose side effect is to
#      register specs (via the ``@composite_spec`` / ``@composite_generator``
#      decorators, which call ``register`` in this module).
#
#   2. ``register_spec_generator(hook)`` — an imperative registration hook for
#      callers that would rather register at import time than ship an entry
#      point (e.g. tests, notebooks, dynamically-loaded code).
#
# Discovery failures are logged (never silently swallowed).

_SPEC_GENERATOR_HOOKS: "list[Callable[[], Any]]" = []

_SPEC_GENERATOR_ENTRY_POINT_GROUP = "process_bigraph.spec_generators"


def register_spec_generator(hook: "Callable[[], Any]") -> "Callable[[], Any]":
    """Register a zero-arg callable whose side effect populates the spec
    registry when :func:`discover_specs` runs.

    This is the imperative alternative to the ``process_bigraph.spec_generators``
    entry-point group. Idempotent: registering the same callable twice is a
    no-op. Returns the hook so it can be used as a decorator.
    """
    if hook not in _SPEC_GENERATOR_HOOKS:
        _SPEC_GENERATOR_HOOKS.append(hook)
    return hook


def _iter_spec_generator_entry_points():
    """Yield entry points registered under ``process_bigraph.spec_generators``.

    Tolerates the ``importlib.metadata.entry_points`` API differences between
    Python versions (3.10+ accepts ``group=``; older returns a dict-like).
    """
    try:
        from importlib.metadata import entry_points
    except Exception:  # pragma: no cover - importlib.metadata always present on 3.8+
        return []
    try:
        eps = entry_points(group=_SPEC_GENERATOR_ENTRY_POINT_GROUP)
    except TypeError:
        # Python < 3.10: entry_points() takes no kwargs, returns a mapping.
        eps = entry_points().get(_SPEC_GENERATOR_ENTRY_POINT_GROUP, [])
    return list(eps)


def _run_spec_generators() -> bool:
    """Fire every registered spec-generator plugin (entry points + hooks).

    Returns True if at least one plugin was found (regardless of whether it
    raised), so ``discover_specs`` can tell whether the modern plugin surface
    is in use before deciding on the legacy fallback.
    """
    ran_any = False
    for ep in _iter_spec_generator_entry_points():
        ran_any = True
        try:
            hook = ep.load()
            hook()
        except Exception:
            logger.warning(
                "spec-generator entry point %r failed to run",
                getattr(ep, "name", ep), exc_info=True)
    for hook in list(_SPEC_GENERATOR_HOOKS):
        ran_any = True
        try:
            hook()
        except Exception:
            logger.warning(
                "spec-generator hook %r failed to run",
                getattr(hook, "__name__", hook), exc_info=True)
    return ran_any


def _legacy_discover_generators_fallback() -> None:
    """Best-effort fallback for environments where pbg_superpowers is installed
    but has not (yet) declared the ``process_bigraph.spec_generators`` entry
    point. Preserves pre-existing discovery behaviour during migration.

    A missing pbg_superpowers is expected and stays quiet (it is an optional,
    downstream package); any *other* failure is logged rather than swallowed.
    """
    try:
        from pbg_superpowers.composite_generator import discover_generators
    except ImportError:
        return  # pbg_superpowers not installed — nothing to discover, and fine
    try:
        discover_generators()  # fires @composite_spec / @composite_generator
    except Exception:
        logger.warning(
            "legacy pbg_superpowers.discover_generators() failed", exc_info=True)


def discover_specs(workspace=None) -> "dict[str, CompositeSpec]":
    """Populate + return the registry: run registered spec-generator plugins
    AND scan a workspace for ``*.composite.{yaml,json}`` files.

    Code generators are discovered through the ``process_bigraph.spec_generators``
    entry-point group and :func:`register_spec_generator` hooks. If neither is
    present, a logged best-effort fallback imports ``pbg_superpowers`` directly
    (legacy path, retained for backward compatibility during migration).
    """
    ran_any = _run_spec_generators()
    if not ran_any:
        _legacy_discover_generators_fallback()
    if workspace is not None:
        for pat in ("*.composite.yaml", "*.composite.json"):
            for fp in Path(workspace).rglob(pat):
                try:
                    register(CompositeSpec.from_file(fp))
                except Exception:
                    continue  # a malformed file must not break discovery
    return all_specs()
