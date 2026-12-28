"""
composite.py

This module defines the core execution logic for compositional simulation workflows using the
Process Bigraph Protocol (PBP). It includes:

- `Composite`: A process orchestrator supporting nested processes, steps, and synchronization.
- `Step`: A process steps triggered by dependency updates.
- `Process`: A time-driven process unit.
- Utility functions for dependency tracking, merging, scheduling, and update application.

Used as part of the Vivarium 2.0 ecosystem for modular biological modeling.
"""

import os
import copy
import json
import math
import warnings
import heapq
import inspect
import time as _time
import contextvars


# Set by ``Composite.run`` for the duration of the run loop so Steps
# / nested code can reach their parent Composite without going through
# wires. Used by cell-as-Composite division where the inner
# CompositeDivision needs the parent's full cell tree state to build
# daughter cell trees — and where Ray actors' module globals can't be
# set from the driver. Each actor's Composite sets the contextvar on
# its own run; Steps invoked inside read it.
current_composite_var: contextvars.ContextVar = contextvars.ContextVar(
    'current_composite', default=None)


def get_current_composite():
    """Get the Composite currently driving a ``run`` invocation, if any."""
    return current_composite_var.get()


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------
# Invocation tracing, per-process profiling, the run heartbeat and exception
# context all live in ``process_bigraph.events`` (one module, one set of
# switches -- see its docstring). ``_summarize_value`` is re-exported here for
# callers that imported it from ``composite``.
from process_bigraph import events as _events
from process_bigraph.events import _summarize_value  # noqa: F401  (re-export)
from process_bigraph.update_check import (
    check_update, handle_update_violations,
    validate_mode as validate_update_check_mode)
from process_bigraph.wire_check import (
    check_wires, validate_mode as validate_wire_check_mode)

from dataclasses import dataclass, field
from typing import (
    Any, Dict, List, Optional, Set, Tuple, Union
)

from bigraph_schema import (
    Edge,
    get_path, set_path, hierarchy_depth,
    is_schema_key, strip_schema_keys)

from bigraph_schema.protocols import local_lookup_module
from bigraph_schema.methods.events import NodeAdded, NodeRemoved, Divided
from bigraph_schema.methods.events import (
    ReconcileSummary, install_reconcile_sink, uninstall_reconcile_sink)

# Step-scheduling graph extracted to scheduling.py; re-imported here so
# `process_bigraph.composite.<fn>` (and the package top-level re-exports)
# keep resolving for external callers and internal Composite use.
from process_bigraph.scheduling import (  # noqa: F401
    assert_interface,
    find_step_triggers,
    wire_step_layers,
    explode_path,
    merge_collections,
    empty_front,
    find_leaves,
    build_step_network,
    build_trigger_state,
    find_downstream,
    determine_steps,
    find_step_cycle,
)


# =========================
# Timing summary (per run)
# =========================

@dataclass
class TimingSummary:
    """Wall-clock breakdown of one ``Composite.run()`` call.

    ``process_time`` is the sum of all process ``invoke()`` durations
    accumulated during the run. ``framework_time`` is the remainder of the
    total wall-clock time after subtracting ``process_time`` (i.e. view,
    project, apply, realize, scheduling). ``per_process`` maps each
    process path to its cumulative ``invoke()`` time over the run.

    Processes dispatched through a runtime's ``tick_lifecycle`` batch hook
    (e.g. shard managers, EC2/Ray runtimes) are attributed under a single
    synthetic key ``("<batched>", "<RuntimeClassName>")`` because the
    framework hands the whole batch to the runtime in a single call and
    does not see per-process invoke times.
    """

    total: float
    process_time: float
    framework_time: float
    per_process: Dict[Tuple[Any, ...], float] = field(default_factory=dict)

    def fraction_in_processes(self) -> float:
        """Share of total time spent inside process ``invoke()`` calls."""
        return self.process_time / self.total if self.total > 0 else 0.0

    def top(self, n: int = 5) -> List[Tuple[Tuple[Any, ...], float]]:
        """Return the ``n`` slowest processes as ``(path, seconds)`` tuples."""
        return sorted(
            self.per_process.items(), key=lambda kv: kv[1], reverse=True
        )[:n]

    def format(self, top_n: int = 10) -> str:
        """Multi-line, human-readable summary suitable for printing."""
        if self.total <= 0:
            return "TimingSummary(run() not yet called)"
        lines = [
            f"Composite run: total {self.total:.3f}s "
            f"(process {self.process_time:.3f}s = "
            f"{self.fraction_in_processes() * 100:.0f}%, "
            f"framework {self.framework_time:.3f}s)"]
        if self.per_process:
            lines.append("")
            lines.append(f"Top {min(top_n, len(self.per_process))} processes by invoke time:")
            for path, seconds in self.top(top_n):
                share = seconds / self.process_time if self.process_time > 0 else 0.0
                path_str = "/".join(str(p) for p in path) if isinstance(path, tuple) else str(path)
                lines.append(f"  {seconds:7.3f}s  {share * 100:5.1f}%  {path_str}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()


# =========================
# Process Utility Functions
# =========================

def _strip_paths(state: Dict[str, Any],
                 paths: set) -> Dict[str, Any]:
    """Return ``state`` with subtrees at ``paths`` removed.

    Each path in ``paths`` is a tuple of segments (absolute path
    from ``state`` root). Builds a new dict — does NOT mutate
    ``state``. Used by ``Composite.apply_updates`` to drop
    conduit-bound data from the per-tick update before local apply,
    so the data flows only through the bridge.

    Example::

        _strip_paths({'a': 1, 'b': {'c': 2}}, {('b',)})
        # → {'a': 1}

    Implementation: top-level keys that are conduit roots are
    skipped; non-conduit keys are kept by reference (cheap, no
    deep copy).
    """
    if not paths:
        return state
    # Build the set of top-level keys we need to skip or descend into.
    skip_roots = set()
    descend_paths_by_root: Dict[Any, set] = {}
    for p in paths:
        if not p:
            continue
        if len(p) == 1:
            skip_roots.add(p[0])
        else:
            descend_paths_by_root.setdefault(p[0], set()).add(p[1:])
    result = {}
    for k, v in state.items():
        if k in skip_roots:
            continue
        if k in descend_paths_by_root and isinstance(v, dict):
            sub = _strip_paths(v, descend_paths_by_root[k])
            if sub:
                result[k] = sub
        else:
            result[k] = v
    return result


def find_instances(
    state: Dict[str, Any],
    instance_type: str = 'process_bigraph.composite.Process'
) -> Dict[str, Any]:
    """
    Recursively find all dictionary entries that contain an 'instance' of the given type.

    Edge boundaries are opaque — recursion stops at any Process- or
    Step-bearing dict regardless of whether it matches the searched
    type. Without this, an outer Composite searching for Steps would
    walk INTO an inner Composite's config.state and discover that
    inner cell's encapsulated steps, then try to resolve their wires
    from the outer's perspective (where relative paths overshoot the
    top). This breaks the cell-as-Composite-as-Process pattern.

    Args:
        state: Nested state dictionary.
        instance_type: Fully qualified path to the target class (e.g., 'module.Class').

    Returns:
        A dictionary of matching subtrees keyed by their path segment.
    """
    process_class = local_lookup_module(instance_type)
    # Edge bases — recursion stops at either.
    process_base = local_lookup_module('process_bigraph.composite.Process')
    step_base = local_lookup_module('process_bigraph.composite.Step')
    found: Dict[str, Any] = {}

    for key, inner in state.items():
        if isinstance(inner, dict):
            instance = inner.get('instance')

            if isinstance(instance, process_class):
                found[key] = inner

            elif isinstance(instance, (process_base, step_base)):
                # It's an edge but not the type being searched for.
                # Don't recurse — boundary is opaque.
                continue

            elif not is_schema_key(key):
                sub_instances = find_instances(inner, instance_type)
                if sub_instances:
                    found[key] = sub_instances

    return found


_INSTANCE_CLASSES_CACHE = None


def _instance_classes():
    """Lazily resolve (Process, Step) classes — they're defined later in
    this module so we can't reference them at import-time at this position.
    """
    global _INSTANCE_CLASSES_CACHE
    if _INSTANCE_CLASSES_CACHE is None:
        _INSTANCE_CLASSES_CACHE = (
            local_lookup_module('process_bigraph.composite.Process'),
            local_lookup_module('process_bigraph.composite.Step'))
    return _INSTANCE_CLASSES_CACHE


def state_has_instance(state: Any) -> bool:
    """Return True if ``state`` contains any Process or Step instance
    anywhere in its tree.

    Used by ``Composite.update`` to decide whether a bridge input might
    introduce new processes/steps (requiring a full structural rebuild)
    or is purely state values (where the structural layout cannot have
    changed and ``find_instance_paths`` / ``_build_view_project_cache``
    can be skipped).

    For remote bridges (Ray, REST) instances cannot cross the boundary —
    only pure state — so this check virtually always returns False
    there. For local bridges, instances CAN cross (e.g. an outer
    composite handing a freshly-instantiated process to an inner one),
    so this check is what makes that case still correct.
    """
    if not isinstance(state, dict):
        return False
    classes = _instance_classes()
    inst = state.get('instance')
    if isinstance(inst, classes):
        return True
    for key, inner in state.items():
        if isinstance(inner, dict) and not is_schema_key(key):
            if state_has_instance(inner):
                return True
    return False


def find_instance_paths(
    state: Dict[str, Any],
    instance_type: str = 'process_bigraph.composite.Process'
) -> Dict[Tuple[str, ...], Any]:
    """
    Find all paths to instances of a given type in the state.

    Args:
        state: The full nested state dictionary.
        instance_type: Fully qualified class name to match.

    Returns:
        A dictionary mapping full paths (as tuples) to instance-containing subtrees.
    """
    instances = find_instances(state, instance_type)
    return hierarchy_depth(instances)


def document_leaf_paths(state, prefix=()):
    """Yield the path to every non-dict leaf in a raw document state tree.

    Used to record which stores a document sets explicitly, so a process's
    ``initial_state()`` fills only the stores the document left to their type
    default and never overwrites a document-stated value (#200). Dicts recurse;
    every non-dict (scalar, list, array, process node leaf) is a leaf. Paths
    into process nodes are harmless here — they never collide with the store
    paths a port wires to.
    """
    if isinstance(state, dict):
        for key, value in state.items():
            yield from document_leaf_paths(value, prefix + (key,))
    else:
        yield prefix


def without_document_leaves(update, document_leaves, prefix=()):
    """Return ``update`` with any leaf the document set explicitly removed.

    A leaf whose absolute path is in ``document_leaves`` is dropped (the
    document value keeps precedence); dicts recurse and now-empty branches are
    pruned so nothing empty is merged (#200).
    """
    if not isinstance(update, dict):
        return update
    result = {}
    for key, value in update.items():
        child = prefix + (key,)
        if isinstance(value, dict):
            pruned = without_document_leaves(value, document_leaves, child)
            if pruned:
                result[key] = pruned
        elif child not in document_leaves:
            result[key] = value
    return result


def state_has_value_at(state, path):
    """True iff ``path`` resolves to a present, non-None value in ``state``.

    Used to keep only the document leaves that realize materialized as actual
    state values. A store declared by type alone (e.g. ``'level': 'float'``)
    moves to the schema and leaves no state value, so it is NOT treated as a
    document-stated value and a process's ``initial_state()`` may fill it (#200).
    """
    node = state
    for key in path:
        if isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return False
    return node is not None


def interval_time_precision(timestep: float) -> int:
    """
    Compute the number of decimal places required to represent the given timestep.

    Args:
        timestep: Time interval as float.

    Returns:
        The number of digits after the decimal point.
    """
    return len(str(timestep).split('.')[1]) if '.' in str(timestep) else 0


def shared_time_precision(intervals) -> Optional[int]:
    """The common decimal precision of a set of edge intervals, or None.

    Returns the shared ``interval_time_precision`` when every interval lives on
    one decimal grid (all on the 0.1 grid -> 1, all on the 0.01 grid -> 2,
    etc.). Returns None when there are no intervals, or when they mix grids —
    so a mixed-grid document is never rounded to a grid that does not fit all
    of its processes.
    """
    precisions = {interval_time_precision(interval) for interval in intervals}
    if len(precisions) == 1:
        return precisions.pop()
    return None


# ===============
# Process Classes
# ===============

def validate_config_keys(instance, config, core):
    """Reject config keys not declared in ``config_schema`` when strict mode is on.

    Opt-in "strict config" mode (issue #232). By default a Process/Step
    silently ignores config keys that aren't part of its ``config_schema``,
    so a typo'd or unsupported key passes unnoticed. When the core carries
    ``strict_config`` truthy (set it directly or via
    :func:`process_bigraph.allocate_core(strict=True)`), any such undeclared
    key raises a clear :class:`ValueError` naming the offending key(s) and the
    process type.

    This is a no-op when ``strict_config`` is falsy/absent on the core, so the
    default behavior of every existing workspace is unchanged.
    """
    if config is None or core is None:
        return
    if not getattr(core, 'strict_config', False):
        return
    declared = set((getattr(instance, 'config_schema', None) or {}).keys())
    unknown = [key for key in config if key not in declared]
    if unknown:
        type_name = type(instance).__name__
        raise ValueError(
            f"{type_name} received unknown config key(s) {sorted(unknown)!r} "
            f"that are not declared in its config_schema "
            f"(declared keys: {sorted(declared)!r}). Strict-config mode is on "
            f"(core.strict_config is set / allocate_core(strict=True)); pass "
            f"only declared keys, fix the typo, or disable strict mode.")


class SyncUpdate:
    """
    Wrapper for synchronous process updates.

    This object encapsulates an update dictionary and provides a `.get()` method
    for compatibility with deferred or lazy update execution pipelines.
    """

    def __init__(self, update: Dict[str, Any]) -> None:
        """
        Args:
            update: The process update to wrap.
        """
        self.update = update

    def get(self) -> Dict[str, Any]:
        """
        Returns:
            The stored process update.
        """
        return self.update


class Open(Edge):
    METHOD_COMMANDS = (
        'initial_state', 'inputs', 'outputs', 'update')

    ATTRIBUTE_READ_COMMANDS = (
        'config', 'schema', 'state')


    def __init__(self, config=None, core=None):
        self._command_result: Any = None
        self._pending_command: Optional[
            Tuple[str, Optional[tuple], Optional[dict]]] = None

        # Opt-in strict-config check (issue #232): reject undeclared config
        # keys before the edge fills/initializes. No-op unless the core has
        # strict_config set, so default behavior is unchanged.
        validate_config_keys(self, config, core)

        super().__init__(config, core=core)

    def pre_send_command(
            self, command: str, args: Optional[tuple], kwargs:
            Optional[dict]) -> None:
        '''Run pre-checks before starting a command.

        This method should be called at the start of every
        implementation of :py:meth:`send_command`.

        Args:
            command: The name of the command to run.
            args: A tuple of positional arguments for the command.
            kwargs: A dictionary of keyword arguments for the command.

        Raises:
            RuntimeError: Raised when a user tries to send a command
                while a previous command is still pending (i.e. the user
                hasn't called :py:meth:`get_command_result` yet for the
                previous command).
        '''
        if self._pending_command:
            raise RuntimeError(
                f'Trying to send command {(command, args, kwargs)} but '
                f'command {self._pending_command} is still pending.')
        self._pending_command = command, args, kwargs


    def send_command(
            self, command: str, args: Optional[tuple] = None,
            kwargs: Optional[dict] = None,
            run_pre_check: bool = True) -> None:
        '''Handle :term:`process commands`.

        This method handles the commands listed in
        :py:attr:`METHOD_COMMANDS` by passing ``args``
        and ``kwargs`` to the method of ``self`` with the name
        of the command and saving the return value as the result.

        This method handles the commands listed in
        :py:attr:`ATTRIBUTE_READ_COMMANDS` by returning the attribute of
        ``self`` with the name matching the command, and it handles the
        commands listed in :py:attr:`ATTRIBUTE_WRITE_COMMANDS` by
        setting the attribute in the command to the first argument in
        ``args``. The command must be named ``set_attr`` for attribute
        ``attr``.

        To add support for a custom command, override this function in
        your subclass. Each command is defined by a name (a string)
        and accepts both positional and keyword arguments. Any custom
        commands you add should have associated methods such that:

        * The command name matches the method name.
        * The command and method accept the same positional and keyword
          arguments.
        * The command and method return the same values.

        If all of the above are satisfied, you can use
        :py:meth:`Process.run_command_method` to handle the command.

        Your implementation of this function needs to handle all the
        commands you want to support.  When presented with an unknown
        command, you should call the superclass method, which will
        either handle the command or call its superclass method. At the
        top of this recursive chain, this ``Process.send_command()``
        method handles some built-in commands and will raise an error
        for unknown commands.

        Any overrides of this method must also call
        :py:meth:`pre_send_command` at the start of the method. This
        call will check that no command is currently pending to avoid
        confusing behavior when multiple commands are started without
        intervening retrievals of command results. Since your overriding
        method will have already performed the pre-check, it should pass
        ``run_pre_check=False`` when calling the superclass method.

        Args:
            command: The name of the command to run.
            args: A tuple of positional arguments for the command.
            kwargs: A dictionary of keyword arguments for the command.
            run_pre_check: Whether to run the pre-checks implemented in
                :py:meth:`pre_send_command`. This should be left at its
                default value unless the pre-checks have already been
                performed (e.g. if this method is being called by a
                subclass's overriding method.)

        Returns:
            None. This method just starts the command running.

        Raises:
            ValueError: For unknown commands.
        '''
        if run_pre_check:
            self.pre_send_command(command, args, kwargs)
        args = args or tuple()
        kwargs = kwargs or {}
        if command in self.METHOD_COMMANDS:
            self._command_result = self.run_command_method(
                command, args, kwargs)
        elif command in self.ATTRIBUTE_READ_COMMANDS:
            self._command_result = getattr(self, command)
        # elif command in self.ATTRIBUTE_WRITE_COMMANDS:
        #     assert command.startswith('set_')
        #     assert args
        #     setattr(self, command[len('set_'):], args[0])
        else:
            raise ValueError(
                f'Process {self} does not understand the process '
                f'command {command}')

    def run_command_method(
            self, command: str, args: tuple, kwargs: dict) -> Any:
        '''Run a command whose name and interface match a method.

        Args:
            command: The command name, which must equal to a method of
                ``self``.
            args: The positional arguments to pass to the method.
            kwargs: The keywords arguments for the method.

        Returns:
            The result of calling ``self.command(*args, **kwargs)`` is
            returned for command ``command``.
        '''
        return getattr(self, command)(*args, **kwargs)

    def get_command_result(self) -> Any:
        '''Retrieve the result from the last-run command.

        Returns:
            The result of the last command run. Note that this method
            should only be called once immediately after each call to
            :py:meth:`send_command`.

        Raises:
            RuntimeError: When there is no command pending. This can
                happen when this method is called twice without an
                intervening call to :py:meth:`send_command`.
        '''
        if not self._pending_command:
            raise RuntimeError(
                'Trying to retrieve command result, but no command is '
                'pending.')
        self._pending_command = None
        result = self._command_result
        self._command_result = None
        return result

    def run_command(
            self, command: str, args: Optional[tuple] = None,
            kwargs: Optional[dict] = None) -> Any:
        '''Helper function that sends a command and returns result.'''
        self.send_command(command, args, kwargs)
        return self.get_command_result()


class Step(Open):
    """
    Step base class.

    A `Step` is a stateless, non-temporal computational unit within a composite process.
    It is triggered when its data dependencies are satisfied, functioning like a reaction
    or transformation rule.

    Override the `.update()` method to define custom behavior.

    Override `.triggers()` to control which input ports trigger the step.
    By default all inputs trigger — the step runs whenever any input changes.
    To make some inputs "silent" (received but not triggering), return only
    the triggering subset from `triggers()`.

    Class attributes for memoization:
        ``_cache`` — ``'none'`` (default) or ``'by_hash'``. When
            ``'by_hash'``, ``invoke()`` hashes the Step's config and the
            incoming state, keys a class-level cache by
            ``(schema_version, hash)``, and reuses prior outputs on a
            hit. Requires ``_schema_version``.
        ``_schema_version`` — opaque string identifying the Step's
            output-relevant implementation version. Bumping invalidates
            all prior cache entries under the old version. Required when
            ``_cache == 'by_hash'``.
    """

    _cache: str = 'none'
    _schema_version: Optional[str] = None
    # Per-instance by-hash result cache. Declared here only as a ``None``
    # sentinel so the attribute always exists; the real dict is created
    # lazily *per Step instance* by ``_get_by_hash_cache``. It is NOT a
    # shared class-level mutable — that would leak cached results across
    # every Step of this type and across every Composite in the process.
    # Because the dict lives on the instance, it is garbage-collected with
    # the Step (and therefore with its owning Composite).
    _by_hash_cache: Optional[Dict[Any, Any]] = None

    def _get_by_hash_cache(self) -> Dict[Any, Any]:
        """Return this instance's by-hash cache, creating it on first use.

        The cache is stored in the instance ``__dict__`` so two Step
        instances (e.g. the same Step type used in two different
        Composites running in one process) never share cached results.
        """
        cache = self.__dict__.get('_by_hash_cache')
        if cache is None:
            cache = {}
            self._by_hash_cache = cache
        return cache

    def triggers(self):
        """Return the subset of input ports that trigger this step.

        By default, all inputs trigger — the step runs whenever any
        input path is updated. Override to make some inputs "silent"
        (the step still receives them but they don't cause re-triggering).

        Returns:
            A dict of port names to type expressions, like inputs().
            Only these ports generate trigger edges in the step network.
        """
        return self.inputs()

    def scatter_port(self):
        """Return the name of this step's scatter input port, or ``None``.

        A port is a scatter port when its declared schema is a dict
        carrying ``_cardinality: 'per_match'``. At most one scatter port
        is permitted per Step; declaring more than one raises — multiple
        scatter axes must be materialised upstream by a ``Combine`` Step
        (see ``process_bigraph.plumbing``).

        The scatter annotation drives Nextflow channel semantics
        (queue-channel + per-item process invocation) and is available
        to any downstream interpreter that wants instance-reuse
        scattering at native runtime.
        """
        found = []
        for port_name, port_schema in self.inputs().items():
            if isinstance(port_schema, dict) and port_schema.get('_cardinality') == 'per_match':
                found.append(port_name)
        if len(found) > 1:
            raise ValueError(
                f"{type(self).__name__} declares _cardinality 'per_match' on "
                f"multiple input ports ({found!r}); at most one scatter axis "
                f"per Step is permitted. Upstream a Combine step to materialise "
                f"the product into a single match set."
            )
        return found[0] if found else None

    def invoke(self, state: Dict[str, Any], _: Optional[float] = None) -> SyncUpdate:
        """
        Run the step using the given state and return its update.

        When the Step declares a scatter port (``_cardinality: 'per_match'``
        on one of its inputs), this method loops ``update()`` once per
        match in the incoming match-set, reusing the single Step instance
        (Steps are stateless by design). Each per-output value is
        collected into a dict keyed by the match key, so the returned
        update has shape ``{port: {match_key: value}}``. Downstream
        consumers see the aggregated dict at the output wire's path.

        Non-scatter Steps take the fast path: a single ``update()`` call.

        When the Step declares ``_cache = 'by_hash'``, the (config, state)
        pair is hashed and the result looked up in a class-level cache
        keyed by ``(_schema_version, hash)``. Hits skip ``update()``
        entirely and return the prior output.
        """
        cache = self._get_by_hash_cache() if self._cache == 'by_hash' else None
        cache_key = self._cache_key(state) if cache is not None else None
        if cache_key is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                return SyncUpdate(cached)

        scatter_port = self.scatter_port()
        if scatter_port is None:
            result = self.update(state)
            if cache_key is not None:
                cache[cache_key] = result
            return SyncUpdate(result)

        match_set = state.get(scatter_port)
        if isinstance(match_set, dict):
            items = list(match_set.items())
        elif isinstance(match_set, list):
            items = list(enumerate(match_set))
        elif match_set is None:
            items = []
        else:
            raise TypeError(
                f"{type(self).__name__}: scatter port {scatter_port!r} expects "
                f"a dict or list match-set, got {type(match_set).__name__}"
            )

        per_port_entries: Dict[str, Dict[Any, Any]] = {}
        for key, item in items:
            per_state = dict(state)
            per_state[scatter_port] = item
            per_update = self.update(per_state) or {}
            for port, value in per_update.items():
                per_port_entries.setdefault(port, {})[key] = value

        # Wrap each port's per-match dict as an ``_add`` sentinel so the
        # update composes with a plain ``map[X]`` destination (no type
        # retyping required by the caller). ``_add`` on an existing key
        # overwrites, so re-runs with the same match set are idempotent.
        aggregated: Dict[str, Dict[str, Any]] = {
            port: {'_add': entries}
            for port, entries in per_port_entries.items()
        }

        if cache_key is not None:
            cache[cache_key] = aggregated
        return SyncUpdate(aggregated)

    def _cache_key(self, state: Dict[str, Any]) -> Tuple[str, str]:
        """Hash the Step's config + incoming state into a cache key.

        Raises if ``_schema_version`` is unset — the spec requires an
        explicit version when caching is enabled so old entries don't
        silently leak through implementation changes.
        """
        version = self._schema_version
        if version is None:
            raise ValueError(
                f"{type(self).__name__}: _cache = 'by_hash' requires "
                f"_schema_version to be set (a string identifying the "
                f"output-relevant implementation version). See the "
                f"Step docstring."
            )

        import hashlib
        import json
        payload = json.dumps(
            {'config': getattr(self, 'config', {}), 'state': state},
            sort_keys=True, default=repr,
        )
        digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        return (version, digest)

    def register_shared(self, instance):
        """
        Register a reference to a shared instance, e.g., for access to core or context.

        Args:
            instance: A reference to the external object being shared with the step.
        """
        self.instance = instance

    def update(self, state: Dict[str, Any], interval=None) -> Dict[str, Any]:
        """
        Compute and return the update for the step.

        Override this method in subclasses to define the step's logic.

        Args:
            state: The current simulation state at the step's inputs.

        Returns:
            A dictionary representing the update to apply.
        """
        return {}


class Process(Open):
    """
    Process base class.

    A `Process` is a temporal unit of computation that operates on state and advances in time.
    Each subclass must implement the `update()` method and optionally the `invoke()` method.

    Processes are stateful and typically used for simulations of continuous or discrete dynamics.
    """

    def invoke(self, state: Dict[str, Any], interval: float):
        """
        Execute the process update for a given state and time interval.

        Args:
            state: The current simulation state for this process.
            interval: The time step over which to apply the update.

        Returns:
            A SyncUpdate containing the update result.
        """
        update = self.update(state, interval)
        return SyncUpdate(update)

    def calculate_timestep(self, interval, state):
        return interval

    def update(self, state: Dict[str, Any], interval: float) -> Dict[str, Any]:
        """
        Override this method to implement the process logic.

        Args:
            state: The current simulation state at the process ports.
            interval: The time step over which to simulate.

        Returns:
            A dictionary representing the update to apply to the state.
        """
        return {}

    def reconfigure(self, config: Dict[str, Any]) -> None:
        """Re-bind cheap, per-sim configuration without re-running the
        expensive parts of ``initialize``.

        Default implementation re-runs ``initialize(config)``, which
        preserves backwards compatibility but pays the full cold-start
        cost. Subclasses with expensive state (loaded scientific models,
        JIT caches, GPU contexts, persistent solver bases) should
        override to update only the cheap fields, leaving the
        expensive ones in place.

        Used by ``ActorPool`` + ``Session`` (see
        ``docs/distributed_lifecycles.md``) to claim a pool actor for
        one Composite's sim and rebind its per-sim parameters
        (e.g. cell_keys for a sharded dFBA actor) without paying the
        cobra-Model load again. Without this hook, every
        ``with Session(pool, ...)`` would have to spawn fresh actors,
        defeating the pool's point.

        Args:
            config: New per-sim configuration. Subclasses decide which
                keys are cheap to rebind vs. require a full re-init;
                ones that require full re-init can fall through to
                ``self.initialize(config)``.
        """
        self.initialize(config)


def as_step(inputs, outputs, name=None, aliases=None):
    """
    Decorator: convert an `update_*` pure function into a Step subclass.

    - Does NOT register into any core.
    - Adds metadata so discover_packages can register nice aliases (e.g. "add").
    """
    def decorator(func):
        if not func.__name__.startswith("update_"):
            raise AssertionError("Function name must be of the form update_*")

        step_name = name or func.__name__[len("update_"):]
        step_aliases = list(aliases or [])
        # default alias: the function-derived name, e.g. update_add -> "add"
        if step_name not in step_aliases:
            step_aliases.insert(0, step_name)

        class FunctionStep(Step):
            def inputs(self): return inputs
            def outputs(self): return outputs
            def update(self, state): return func(state)

        FunctionStep.__name__ = f"{step_name}Step"

        # IMPORTANT: make this class look like it belongs to the user's module
        FunctionStep.__module__ = func.__module__

        # Discovery metadata
        FunctionStep.__pb_kind__ = "step"
        FunctionStep.__pb_aliases__ = step_aliases
        FunctionStep.__pb_wrapped__ = func

        return FunctionStep
    return decorator


def as_process(inputs, outputs, name=None, aliases=None):
    """
    Decorator: convert an `update_*` function into a Process subclass.

    - Does NOT register into any core.
    - Adds metadata so discover_packages can register nice aliases (e.g. "odeint").
    """
    def decorator(func):
        if not func.__name__.startswith("update_"):
            raise AssertionError("Function name must be of the form update_*")

        process_name = name or func.__name__[len("update_"):]
        process_aliases = list(aliases or [])
        if process_name not in process_aliases:
            process_aliases.insert(0, process_name)

        class FunctionProcess(Process):
            def inputs(self): return inputs
            def outputs(self): return outputs
            def update(self, state, interval): return func(state, interval)

        FunctionProcess.__name__ = f"{process_name}Process"

        # IMPORTANT: make this class look like it belongs to the user's module
        FunctionProcess.__module__ = func.__module__

        # Discovery metadata
        FunctionProcess.__pb_kind__ = "process"
        FunctionProcess.__pb_aliases__ = process_aliases
        FunctionProcess.__pb_wrapped__ = func

        return FunctionProcess
    return decorator


# ---------------------------------------------------------------------------
# @process / @step — config_schema inferred from typed keyword-only defaults
# ---------------------------------------------------------------------------
#
# The dominant real-world process re-declares every config value's type twice:
# once in a ``config_schema`` dict, again as a ``float()``/``int()`` recast in
# ``initialize``. ``@process`` collapses both: the config values ARE the
# decorated function's keyword-only arguments, and their bigraph
# ``config_schema`` is inferred from those parameters' type hints and defaults.
#
#   @process(inputs={"S": "float"}, outputs={"S": "float"})
#   def decay(state, interval, *, rate: float = 0.1):
#       return {"S": -rate * state["S"] * interval}
#
# The class-based ``Process``/``Step`` API stays the escape hatch for
# ``initialize``-heavy or stateful edges; ``@process`` targets the ~70% of
# processes that are a pure typed function of ``(state, interval)`` + config.

# Python scalar annotation -> bigraph type-name. These four cover the common
# config shapes; anything else raises a named error pointing at the class-based
# escape hatch (see ``_infer_config_schema``).
_PY_TYPE_TO_BIGRAPH = {
    float: 'float',
    int: 'integer',
    bool: 'boolean',
    str: 'string',
}


def _infer_config_schema(func):
    """Infer a ``config_schema`` from a function's keyword-only parameters.

    Each keyword-only parameter becomes one config field. Its type annotation
    maps to a bigraph type (``float``->'float', ``int``->'integer',
    ``bool``->'boolean', ``str``->'string'); a *string* annotation is taken
    verbatim as a bigraph type name (the escape hatch for ``"map[float]"``
    etc.); with no annotation the scalar default's Python type is used. The
    parameter default, when present, becomes the field's ``_default``.

    Returns ``(config_schema, config_keys)`` where ``config_keys`` is the
    ordered list of keyword-only parameter names to forward from ``self.config``
    into the wrapped function.

    Raises ``TypeError`` naming the offending parameter when a type cannot be
    inferred — the deliberate signal to reach for the class-based API.
    """
    import typing

    sig = inspect.signature(func)
    # get_type_hints resolves ``rate: float`` to the type ``float``; it raises
    # for un-resolvable string annotations (e.g. a bigraph type name like
    # "map[float]"), so fall back to the raw annotations in that case.
    try:
        hints = typing.get_type_hints(func)
    except Exception:
        hints = dict(getattr(func, '__annotations__', {}) or {})

    schema = {}
    config_keys = []
    for pname, param in sig.parameters.items():
        if param.kind is not inspect.Parameter.KEYWORD_ONLY:
            continue
        config_keys.append(pname)

        annotation = hints.get(pname, param.annotation)
        has_default = param.default is not inspect.Parameter.empty

        if annotation in _PY_TYPE_TO_BIGRAPH:
            declared = _PY_TYPE_TO_BIGRAPH[annotation]
        elif isinstance(annotation, str):
            # verbatim bigraph type name (e.g. "map[float]"); map the scalar
            # aliases so "float" still lands on the canonical name.
            declared = annotation
        elif has_default and type(param.default) in _PY_TYPE_TO_BIGRAPH:
            declared = _PY_TYPE_TO_BIGRAPH[type(param.default)]
        else:
            raise TypeError(
                f"@process/@step cannot infer a config type for keyword-only "
                f"parameter '{pname}' (annotation: {annotation!r}). "
                f"Annotate it with float/int/bool/str, give it a scalar "
                f"default, or use the class-based Process/Step API with an "
                f"explicit config_schema.")

        field = {'_type': declared}
        if has_default:
            field['_default'] = param.default
        schema[pname] = field

    return schema, config_keys


def _coerce_config(config, config_schema, config_keys, core):
    """Coerce each declared config value to its inferred type, reusing the
    repo's own :func:`composite_spec._coerce` (which *refuses* a lossy or
    meaningless override rather than silently mangling it). Returns the kwargs
    dict forwarded into the wrapped function.
    """
    from process_bigraph.composite_spec import _coerce
    return {
        key: _coerce(config[key], config_schema[key]['_type'], name=key, core=core)
        for key in config_keys
    }


def process(inputs, outputs, name=None, aliases=None):
    """Decorator: turn a typed ``def f(state, interval, *, **config)`` into a
    :class:`Process` subclass whose ``config_schema`` is inferred from the
    keyword-only parameters.

    The config values ARE the function's keyword arguments — no ``config_schema``
    dict, no ``initialize`` recast::

        @process(inputs={"S": "float"}, outputs={"S": "float"})
        def decay(state, interval, *, rate: float = 0.1):
            return {"S": -rate * state["S"] * interval}

    ``inputs``/``outputs`` are the port schemas (same as ``Process.inputs``/
    ``outputs``). Register the returned class like any process
    (``core.register_process(name, DecoratedClass)``); it also carries the
    ``__pb_kind__``/``__pb_aliases__`` discovery metadata the auto-registrar
    reads. The class-based ``Process`` remains the escape hatch for stateful
    edges.
    """
    def decorator(func):
        config_schema, config_keys = _infer_config_schema(func)

        proc_name = name or func.__name__
        proc_aliases = list(aliases or [])
        if proc_name not in proc_aliases:
            proc_aliases.insert(0, proc_name)

        class FunctionProcess(Process):
            def inputs(self):
                return inputs

            def outputs(self):
                return outputs

            def initialize(self, config):
                self._config_kwargs = _coerce_config(
                    config, config_schema, config_keys, self.core)

            def update(self, state, interval):
                return func(state, interval, **self._config_kwargs)

        FunctionProcess.config_schema = config_schema
        FunctionProcess.__name__ = func.__name__
        FunctionProcess.__qualname__ = func.__name__
        FunctionProcess.__doc__ = func.__doc__
        FunctionProcess.__module__ = func.__module__

        FunctionProcess.__pb_kind__ = "process"
        FunctionProcess.__pb_aliases__ = proc_aliases
        FunctionProcess.__pb_wrapped__ = func

        return FunctionProcess
    return decorator


def step(inputs, outputs, name=None, aliases=None):
    """Decorator: turn a typed ``def f(state, *, **config)`` into a :class:`Step`
    subclass whose ``config_schema`` is inferred from the keyword-only
    parameters. The :class:`Step` analogue of :func:`process` (a step's
    ``update`` takes only ``state``; there is no ``interval``).
    """
    def decorator(func):
        config_schema, config_keys = _infer_config_schema(func)

        step_name = name or func.__name__
        step_aliases = list(aliases or [])
        if step_name not in step_aliases:
            step_aliases.insert(0, step_name)

        class FunctionStep(Step):
            def inputs(self):
                return inputs

            def outputs(self):
                return outputs

            def initialize(self, config):
                self._config_kwargs = _coerce_config(
                    config, config_schema, config_keys, self.core)

            def update(self, state):
                return func(state, **self._config_kwargs)

        FunctionStep.config_schema = config_schema
        FunctionStep.__name__ = func.__name__
        FunctionStep.__qualname__ = func.__name__
        FunctionStep.__doc__ = func.__doc__
        FunctionStep.__module__ = func.__module__

        FunctionStep.__pb_kind__ = "step"
        FunctionStep.__pb_aliases__ = step_aliases
        FunctionStep.__pb_wrapped__ = func

        return FunctionStep
    return decorator


class ProcessEnsemble(Process):
    """
    ProcessEnsemble base class.

    A container for multiple sub-processes that exposes a combined interface by unifying
    their inputs and outputs. Useful when combining multiple related processes into a single one.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, core: Optional[Any] = None) -> None:
        """
        Args:
            config: Configuration dictionary for the ensemble process.
            core: Optional shared core/context for schema operations and initialization.
        """
        super().__init__(config=config, core=core)

    def union_interface(self) -> Dict[str, Dict[str, Any]]:
        """
        Generate a unified interface by combining all inputs_*/outputs_* methods defined in the subclass.

        Returns:
            A dictionary with 'inputs' and 'outputs' schemas merged from all sub-process interfaces.
        """
        union_inputs: Dict[str, Any] = {}
        union_outputs: Dict[str, Any] = {}

        for attr_name in dir(self):
            if attr_name.startswith('inputs_'):
                inputs_func = getattr(self, attr_name)
                if callable(inputs_func):
                    inputs = inputs_func()
                    union_inputs = self.core.resolve(union_inputs, inputs)

            if attr_name.startswith('outputs_'):
                outputs_func = getattr(self, attr_name)
                if callable(outputs_func):
                    outputs = outputs_func()
                    union_outputs = self.core.resolve(union_outputs, outputs)

        return {
            'inputs': union_inputs,
            'outputs': union_outputs
        }


class Defer:
    """
    Defer a computation by holding a reference to a function and its arguments
    until a later time when `.get()` is called.

    This is used to delay the application of a function to a value until all
    required data is available, typically used for processing deferred updates
    in simulation pipelines.

    Attributes:
        defer (SupportsGet): An object that supports `.get()` and returns the input to the function.
        f (Callable[[Any, Any], Any]): A binary function to apply to the result of `defer.get()` and `args`.
        args (Any): Arguments passed to the function alongside the deferred value.
    """

    def __init__(
            self,
            defer,
            f,
            args
    ) -> None:
        """
        Args:
            defer: Any object that implements `.get()` and returns a value.
            f: A function that takes two arguments: the result of `defer.get()` and `args`.
            args: A secondary argument passed to `f`.
        """
        self.defer = defer
        self.f = f
        self.args = args

    def get(self) -> Any:
        """
        Perform the deferred computation by calling the stored function with the
        deferred result and provided arguments.

        Returns:
            The result of `f(defer.get(), args)`.
        """
        return self.f(self.defer.get(), self.args)


def _update_check_ports(composite: Any, process_path: Any, ports_key: str) -> Tuple[str, Dict[str, Any]]:
    """``(class name, {port: schema})`` for the edge at ``process_path``.

    The schemas are the edge's declared ports (``outputs()`` or ``inputs()``
    per ``ports_key``) overlaid with any ``_outputs``/``_inputs`` override on
    its state node. Cached per ``(path, ports_key)`` on the composite and
    cleared with the other per-path caches in ``_invalidate_caches``."""
    key = (tuple(process_path) if isinstance(process_path, (list, tuple)) else (process_path,), ports_key)
    cached = composite._update_check_ports.get(key)
    if cached is not None:
        return cached
    node = composite.state
    for step in key[0]:
        node = node[step]
    instance = node.get('instance') if isinstance(node, dict) else None
    ports: Dict[str, Any] = {}
    if instance is not None:
        declared = instance.outputs() if ports_key == 'outputs' else instance.inputs()
        ports.update(declared or {})
    override = node.get(f'_{ports_key}') if isinstance(node, dict) else None
    if isinstance(override, dict):
        ports.update(override)
    result = (type(instance).__name__ if instance is not None else '?', ports)
    composite._update_check_ports[key] = result
    return result


def _check_process_updates(
        composite: Any, update_results: List[Any], ports_key: str,
        process_path: Any, mode: str) -> None:
    """Run the #99 update checks on each update a process returned."""
    cls, ports = _update_check_ports(composite, process_path, ports_key)
    violations = []
    for update_result in update_results:
        violations.extend(check_update(update_result, ports, composite.core, ports_key=ports_key))
    if violations:
        global_time = composite.state.get('global_time') if isinstance(composite.state, dict) else None
        handle_update_violations(
            violations, mode=mode,
            path=tuple(process_path) if isinstance(process_path, (list, tuple)) else (process_path,),
            cls=cls, composite=composite, global_time=global_time)


def _project_process_update(update_results: Any, args: Tuple[Any, str, Any]) -> Any:
    """Project a resolved process update into global-state terms.

    Module-level so ``process_update`` doesn't allocate a fresh closure per
    invoke (76k–149k allocations on a moderate run). ``args`` carries the
    everything the projection needs — ``(composite, ports_key, process_path)``
    — since a module function can't close over ``self``. Behaviour is identical
    to the previous per-call closure.
    """
    composite, ports_key, process_path = args
    if not isinstance(update_results, list):
        update_results = [update_results]
    check_mode = getattr(composite, '_check_updates', 'off')
    if check_mode != 'off':
        _check_process_updates(composite, update_results, ports_key, process_path, check_mode)
    return [
        composite._cached_project(process_path, update_result, ports_key)
        for update_result in update_results
    ]


def match_star_path(
    path: Tuple[str, ...],
    star_path: Tuple[str, ...]
) -> bool:
    """
    Compare two paths where elements in `star_path` may contain wildcards (*).

    Args:
        path: A tuple representing the actual path (e.g., ('cells', 'A', 'growth')).
        star_path: A tuple that may contain '*' wildcards to match any segment.

    Returns:
        True if the paths match, treating '*' as a wildcard; False otherwise.

    Example:
        match_star_path(('cells', 'A', 'growth'), ('cells', '*', 'growth'))  # True
        match_star_path(('cells', 'A'), ('cells', '*', 'growth'))            # False
    """
    # ``zip`` stops at the shorter sequence, so without a length check a
    # shorter ``path`` (e.g. ('cells', 'A')) would spuriously match a longer
    # ``star_path`` (e.g. ('cells', '*', 'growth')) by matching only the
    # overlapping prefix. The paths must have the same number of segments.
    if len(path) != len(star_path):
        return False
    for element, star_element in zip(path, star_path):
        if star_element != "*" and element != star_element:
            return False
    return True


class Composite(Process):
    """
    A Composite process contains a dynamic network of child Processes and Steps
    connected via a schema and bridge. It manages time, state, dependencies, and
    update propagation during simulation.
    """

    config_schema = {
        'schema': 'schema',
        'state': 'tree[node]',
        'interface': {
            'inputs': 'schema',
            'outputs': 'schema'
        },
        'bridge': {
            'inputs': 'wires',
            'outputs': 'wires'
        },
        'global_time_precision': 'maybe[float]',
        'run_steps_on_init': 'boolean{false}',
        # Non-deterministic step-cycle policy (issue #30): 'raise' (default) |
        # 'warn'. A zero-time step cycle whose members share a priority has no
        # priority-fixed order, so building rejects it by default (issue #233).
        # 'warn' opts into a warning and builds anyway, for a document whose
        # wiring forms such a cycle and whose author accepts the scheduler's
        # fallback ordering. Unset here, the PROCESS_BIGRAPH_CYCLE_POLICY env
        # var is consulted; otherwise 'raise'.
        'cycle_policy': 'maybe[string]',
        # Inner-layer parallelism: when True, run_steps fans out the
        # steps in each layer across a ThreadPoolExecutor. Threads
        # share memory and don't trigger the daemon-process restriction,
        # so this composes cleanly with outer multiprocess distribution
        # (Nextflow, joblib, ProcessPoolExecutor) — each sim still runs
        # in one Python process. The speedup depends on whether the
        # step hot path releases the GIL (numpy / scipy / numba / C
        # extensions: yes; pure-Python loops: no).
        'parallel_steps': 'boolean{false}',
        'orchestration': 'string{temporal}',
        # Debug check of every process/step update: off (default, zero-cost)
        # | record | raise. Flags writes to undeclared ports, NaN/inf values
        # and values that do not fit the port schema. See update_check.py.
        'check_updates': 'string{off}',
        # Check of the wiring itself, run once by ``initialize``: off (default,
        # zero-cost) | record | raise. Flags an output port whose updates the
        # store would replace or ignore although the port declares them as
        # additive. See wire_check.py.
        'check_wires': 'string{off}',
        # Time-scheduled processes: when True, the per-tick `run` loop
        # fans out invocations across a thread pool. Right tool when
        # processes' update() releases the GIL (network I/O, numpy /
        # scipy / C extensions, Ray actor calls). Wrong tool when
        # update() is mostly pure Python — threads will just trade the
        # GIL and you'll see no speedup. The thread pool is shared with
        # parallel_steps and bounded by parallel_workers.
        'parallel_processes': 'boolean{false}',
        'parallel_workers': 'maybe[integer]',
        # Temporal-scheduler strategy for the serial per-tick loop:
        #   'scan' — the original loop that calls run_process on every
        #            process every tick (O(P) per tick; O(P^2) total when
        #            intervals differ, because tick count grows with P).
        #   'heap' — an event min-heap keyed on each process's next due time:
        #            pop only the due processes, skip the wasted input slice
        #            for a process whose next step overruns the run horizon,
        #            and drop such a process until the next run() (it cannot
        #            fire again this run). ~O(P log P); bit-identical to 'scan'.
        #            5x-55x faster on many-rate composites, ~5% slower on
        #            single-rate ones (heap bookkeeping with nothing to gain).
        #   'auto' — (default) use 'heap' when the composite has more than one
        #            distinct process interval, else 'scan'. Never engages for
        #            parallel_processes or runtime-batched (tick_lifecycle)
        #            composites, which keep the scan path.
        'scheduler': 'string{auto}',
        # When True, ``initialize`` trusts ``state`` as-is and skips the
        # per-process ``link_state`` + ``combine`` pass that normally
        # seeds initial values. Set this when loading from a saved
        # bundle (e.g. daughter_state from a workflow generation):
        # the saved state already contains everything processes would
        # have contributed, and re-combining their ``initial_state()``
        # overwrites correctly-divided values with mother-shaped ones.
        'skip_process_state': 'boolean{false}',
    }


    # ==============================
    # Initialization & Configuration
    # ==============================

    @property
    def _em(self) -> '_events.EventEmitter':
        """The process-wide event emitter (process_bigraph.events); resolved
        lazily so a Composite built before ``events.configure()`` still
        picks up the configured sinks."""
        em = self.__dict__.get('_events')
        if em is None:
            em = self._events = _events.get_emitter()
        return em

    def initialize(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize the composite model from its config.

        This method:
        - Adds `global_time` to schema/state if missing
        - Generates the full schema/state tree
        - Finds all step/process instances
        - Resolves the schema bridge
        - Prepares the step execution network
        - Computes initial front (per-process timeline)

        Args:
            config: Optional override configuration (usually not needed).
        """

        # Get the initial schema schema from config.
        initial_schema = self.config.get('schema', {})

        # Ensure 'global_time' is explicitly declared in the schema.
        if 'global_time' not in initial_schema:
            initial_schema['global_time'] = 'float'

        # Get the initial state from config.
        initial_state = self.config.get('state', {})

        # Ensure the initial simulation state has a global_time initialized.
        if 'global_time' not in initial_state:
            initial_state['global_time'] = 0.0

        # Reject open template holes BEFORE realizing, over the document as
        # given. Realization cannot cope with a site where it expects a type
        # or an address: a declared `schema` entry silently swallows a `state`
        # site (it realizes the declared type and drops the hole, so the
        # composite runs on the type default with no error — case A), and an
        # open `address` site crashes deep in `realize_link` with an opaque
        # `KeyError: 'data'` (case B). Checking the raw document first turns
        # both into the same clear "not ground" error that names the site.
        self._require_ground_input(initial_schema, initial_state)

        # Record which stores the document sets explicitly, BEFORE realize
        # fills type defaults everywhere. These values keep precedence over a
        # process's initial_state() (#200).
        document_leaves = set(document_leaf_paths(initial_state))

        # Generate internal schema and state structures using the core engine.
        # Top-level realize: realize_root defaults to () so no merges escape.
        self.schema, self.state, _ = self.core.realize(
            initial_schema,
            initial_state)

        # Ensure numpy arrays in self.state are writeable. Ray puts
        # large arrays in plasma with the read-only flag for zero-copy,
        # which then breaks any in-place ``state['count'][idx] += d``
        # apply later. Cheap walk — only touches arrays in-place via
        # ``setflags(write=True)``.
        try:
            from bigraph_schema import make_arrays_writeable
            make_arrays_writeable(self.state)
        except Exception:
            pass

        self._require_ground_document()

        # Load the bridge configuration, which defines how inputs/outputs connect to the world.
        self.bridge = self.config.get('bridge', {})

        # CONDUITS: bridge outputs that propagate to bridge_updates
        # ONLY — NOT applied to the local inner state. Same wire shape
        # as ``bridge.outputs`` (``{port_name: wire_path}``), declared
        # under ``bridge.conduits``. Used when a step writes a payload
        # that's meant ENTIRELY for the outer composite — e.g. a
        # ``CompositeDivision`` _add/_remove sentinel that the bridge
        # should hand to the outer.agents map but that must NOT also
        # land locally (where it would create nested daughter cell-
        # Composites inside the mother and cascade through divide
        # again). Conduit paths are stripped from the per-tick update
        # state before ``apply_updates`` reconciles + applies.
        self._conduit_paths = set()
        for _wire in (self.bridge.get('conduits') or {}).values():
            if isinstance(_wire, (list, tuple)):
                self._conduit_paths.add(tuple(_wire))

        # initialize an empty front for finding the instance paths
        self.front = {}

        # Identify all Process and Step instances in the state tree.
        self.find_instance_paths(self.state)

        # Merge both process and step paths into a single edge dictionary.
        self.edge_paths = {**self.process_paths, **self.step_paths}

        # Initialize each process/step's state and accumulate it into a unified state tree.
        # ``skip_process_state`` short-circuits this when the caller supplied
        # state that already contains everything processes would have seeded
        # (e.g. a daughter_state bundle from a previous workflow generation).
        # Without the skip, ``combine`` overwrites correctly-divided values
        # with full mother-shaped ones from each process's ``initial_state()``.
        if not self.config.get('skip_process_state', False):
            edge_schema = {}
            edge_state = {}
            for path, edge in self.edge_paths.items():
                # Generate the initial state for this specific edge (process or step).
                initial_schema, initial_state = self.core.link_state(
                    edge,
                    path)

                # Merge the new edge state with the global state tree, checking for conflicts.
                try:
                    edge_schema, edge_state = self.core.combine(
                        edge_schema, edge_state,
                        initial_schema, initial_state)

                except Exception as e:
                    raise Exception(
                        f'initial state from edge does not match initial state from other edges:\n'
                        f'{path}\n{edge}\n{edge_state}\n'
                        f'{e}'
                    )

            # Apply the merged edge_state into the global state. ``self.state``
            # here is the document with realize's type defaults filled in, so
            # it must NOT be the winning update — a default 0.0 / False would
            # outrank a process's initial_state() for overwrite[float]/boolean
            # ports (#200). Apply edge_state as the update so initial_state()
            # beats realize-filled defaults, but first drop the leaves the
            # document set explicitly so those keep precedence over both.
            if edge_state:
                # Keep only the document leaves that realize materialized as
                # real state values — a type-only store declaration leaves no
                # value, so initial_state() must still fill it (#200).
                explicit_leaves = {
                    path for path in document_leaves
                    if state_has_value_at(self.state, path)}
                edge_state = without_document_leaves(edge_state, explicit_leaves)
                if edge_state:
                    self.schema, self.state = self.core.combine(
                        self.schema, self.state,
                        edge_schema, edge_state)

        # Build the effective bridge dict: conduits are merged into
        # outputs for the purposes of process_schema / read_bridge /
        # wire_schema (both feed into bridge_updates). Conduit paths
        # are separately tracked for local-apply stripping.
        effective_bridge = dict(self.bridge)
        if self.bridge.get('conduits'):
            effective_outputs = dict(self.bridge.get('outputs') or {})
            effective_outputs.update(self.bridge['conduits'])
            effective_bridge['outputs'] = effective_outputs
        self._effective_bridge = effective_bridge

        # Wire the input/output schema for the Composite from the
        # bridge config. By default we derive each port's schema from
        # its destination slot via ``wire_schema``.
        #
        # OUTPUTS override: ``config['interface']['outputs']`` (if set)
        # replaces the wire-derived schema. Inputs are NOT overridable
        # here — they still come from wire_schema so existing
        # wholesale-set semantics through Composite.update's merge()
        # remain unchanged.
        #
        # The outputs override is what makes deeply-nested Composite-
        # as-Process patterns affordable: without it, a cell-Composite
        # bridging cell.state.agents to outer.agents propagates the
        # ENTIRE inner cell tree's schema (Map[cell_tree]) up via
        # port_merges, which then materializes the cell's processes
        # (bulk-timeline, global_clock, etc.) as duplicates at the
        # outer level (the cell tree's defaults expand into outer
        # state during realize). Declaring a narrow output schema
        # (e.g. ``map[any]``) scopes the bridge propagation to just
        # the divide-event payload shape, no schema leak.
        user_interface = self.config.get('interface', {}) or {}
        self.process_schema = {}
        for port in ['inputs', 'outputs']:
            wired = self.core.wire_schema(
                self.schema, self.state, effective_bridge.get(port, {}))
            override = (
                user_interface.get(port)
                if port == 'outputs' and isinstance(user_interface, dict)
                else None)
            if override:
                # User-declared port schemas override wire-derived
                # ones. Resolve string-form declarations
                # (e.g. ``'map[any]'``) into Node instances.
                merged = {}
                for port_name, port_decl in override.items():
                    merged[port_name] = self.core.access(port_decl)
                # Fill in any wired ports the user didn't redeclare.
                if isinstance(wired, dict):
                    for k, v in wired.items():
                        merged.setdefault(k, v)
                self.process_schema[port] = merged
            else:
                self.process_schema[port] = wired

        # Set the global time precision used to round step time advances.
        # A plain Composite (built directly, not via CompositeSpec) gets the
        # same interval-derived default CompositeSpec applies, so float drift
        # does not defer the last scheduled update (#266) — e.g. 100 steps of
        # 0.02 reach 2.0000000000000013 and would otherwise skip the 100th.
        # An explicit config value always wins; a mixed-grid document is left
        # unrounded (shared_time_precision returns None).
        global_time_precision = self.config.get('global_time_precision')
        if global_time_precision is None:
            global_time_precision = shared_time_precision(
                edge['interval']
                for edge in self.edge_paths.values()
                if isinstance(edge, dict)
                and isinstance(edge.get('interval'), (int, float))
                and not isinstance(edge.get('interval'), bool))
        self.global_time_precision = global_time_precision

        # Inner-layer parallelism: optional ThreadPoolExecutor that
        # fans out the steps in each layer. See the parallel_steps
        # field in interface_schema for the rationale (threading vs.
        # multiprocessing for inner parallelism).
        self._parallel_steps = bool(self.config.get('parallel_steps', False))
        # Debug update checking (#99). The config value wins when it turns
        # checking on; otherwise a core-wide ``check_updates`` attribute can.
        check_updates = self.config.get('check_updates')
        if check_updates in (None, '', 'off'):
            check_updates = getattr(self.core, 'check_updates', 'off')
        self._check_updates = validate_update_check_mode(check_updates)
        self._update_check_ports = {}
        self.update_violations = []
        self.update_violations_dropped = 0
        # Wiring check (#210 Q7), resolved the same way; it runs below, once
        # the wiring is final.
        wire_check_mode = self.config.get('check_wires')
        if wire_check_mode in (None, '', 'off'):
            wire_check_mode = getattr(self.core, 'check_wires', 'off')
        wire_check_mode = validate_wire_check_mode(wire_check_mode)
        # Retained so a structural update can re-run the wiring check on the new
        # edges (Phase 4), with the mode the composite was built with.
        self._wire_check_mode = wire_check_mode
        self._parallel_processes = bool(self.config.get('parallel_processes', False))
        self._parallel_workers = self.config.get('parallel_workers')
        self._step_executor = None  # lazy: created on first run_steps need

        # Temporal scheduler strategy (see the 'scheduler' config field).
        self._scheduler_mode = self.config.get('scheduler') or 'auto'
        if self._scheduler_mode not in ('auto', 'heap', 'scan'):
            raise ValueError(
                f"scheduler must be 'auto', 'heap' or 'scan', got {self._scheduler_mode!r}")
        self._use_heap = False       # decided per run() in _decide_scheduler
        self._event_heap = None      # event min-heap, (re)built lazily by the heap path

        # Initialize a "front" dictionary tracking the next update time and update data per process.
        self.front = {
            path: empty_front(self.state['global_time'])
            for path in self.process_paths
        }

        # A buffer for updates to be emitted at the composite's output interface.
        self.bridge_updates: List[Any] = []

        # Timing accumulators for profiling (reset on each run() call)
        self.process_update_time: float = 0.0
        self.framework_time: float = 0.0
        # Per-process invoke() time, keyed by path. Batched-runtime processes
        # share a single ``("<batched>", "<RuntimeClass>")`` key.
        self._per_process_time: Dict[Tuple[Any, ...], float] = {}
        self._last_run_total_time: float = 0.0
        # Per-process invoke attribution costs a dict write on every invoke
        # (the hot path). It is opt-in: the aggregate process/framework split
        # (``process_update_time``/``framework_time``, hence
        # ``TimingSummary.total``/``process_time``/``framework_time``) is always
        # collected; ``TimingSummary.per_process`` is populated only when this
        # is enabled. Set ``composite._profile_per_process = True`` before
        # ``run()`` to get the per-path breakdown. Defaults to the
        # ``PROCESS_BIGRAPH_PROFILE_PROCESSES`` env var so a run can be profiled
        # without code changes.
        self._events = _events.get_emitter()
        self._profile_per_process: bool = self._events.detail_timing
        # ``run.start``/``run.end`` rate limit (per Composite instance). A
        # protocol runtime drives one Composite.run per remote step, so an
        # unthrottled pair is 2 x cells x ticks events. The first run and any
        # run that ends in error always emit; otherwise at most one pair per
        # ``heartbeat_s``, and the runs skipped in between are folded into the
        # next ``run.end`` (``runs=N`` with the summed totals).
        self._run_emitted_at: Optional[float] = None
        self._runs_folded: int = 0
        self._folded_total: float = 0.0
        self._folded_process_time: float = 0.0
        self._folded_ticks: int = 0

        # Precompile view/project operations for fast runtime access.
        self._compiled_links = {}
        self._build_view_project_cache()

        # The process instances and the resolved store types both exist by now,
        # and no step has run yet.
        self.wire_shifts = check_wires(self, wire_check_mode)

        # Build the dependency network between steps and determine which steps should run first.
        self.build_step_network()

        # Optionally run all steps that are ready on the first cycle.
        if self._config.get('run_steps_on_init', False):
            self.run_steps(self.to_run)
            # Clear the drained queue so the first ``run()``'s opening
            # ``run_step_network`` does not re-fire these init steps at t=0
            # (issue #296).
            self.to_run = []

    @classmethod
    def load(cls, path: str, core: Optional[Any] = None) -> "Composite":
        """
        Load a Composite from a saved JSON file.

        Args:
            path: Path to the saved schema file.
            core: Optional core context providing deserialization.

        Returns:
            A new Composite instance.
        """
        with open(path) as data:
            document = json.load(data)
            return cls(document, core=core)

    def describe_contract(self):
        """Derive this Composite's contract from its wiring and its edges' contracts
        (design-by-contract Layer 2): requires on the outer input ports, ensures on
        the outer output ports, the frame, promoted invariants, and obligations.
        Returns a :class:`~process_bigraph.contract_wiring.CompositeContract`.
        Requires a bigraph-schema that provides ``contract_discharge``."""
        from process_bigraph.contract_wiring import derive_composite_contract
        return derive_composite_contract(self)

    def clean_front(self, state):
        self.find_instance_paths(state)

    def _flush_protocol_runtimes(self) -> None:
        """Run each active protocol runtime's ``flush_pending`` to resolve
        any per-tick batched work (e.g. Ray RPCs) before deltas get pulled
        from their Defers in ``apply_updates``. No-op when no protocol
        runtime is active — backwards-compatible with all-local docs."""
        runtimes = getattr(self, '_active_protocol_runtimes', None)
        if not runtimes:
            return
        for rt in runtimes:
            flush = getattr(rt, 'flush_pending', None)
            if flush is not None:
                try:
                    flush()
                except BaseException as exc:
                    self._em.exception(
                        exc, event_name='runtime.error', runtime=type(rt).__name__,
                        global_time=self.state.get('global_time'))
                    raise

    def _partition_processes_by_runtime(self):
        """Inspect every process_path and split into:

        - ``managed_paths``: set of process paths whose ``_protocol_runtime``
          implements ``tick_lifecycle``. These are skipped in the per-process
          invoke loop and instead dispatched once-per-runtime via
          ``_run_tick_lifecycle``.
        - ``runtime_groups``: list of ``(runtime, [(path, process), ...])``,
          one entry per distinct runtime that opted into tick_lifecycle.

        Runtimes that only implement the older ``flush_pending`` hook (no
        ``tick_lifecycle``) keep going through the per-process loop —
        their batching of remote dispatch is unchanged.

        Cached, and invalidated wherever the layer walk is: the answer is a
        function of the process network's structure, which does not change
        between ticks, but this ran a full ``get_path`` walk of every process
        on every tick to rediscover it. The overwhelmingly common document
        has no protocol runtime at all, so the common case is now a single
        cached empty result rather than an O(processes) scan.
        """
        cached = getattr(self, '_runtime_partition_cache', None)
        if cached is not None:
            return cached

        managed: set = set()
        groups: dict = {}
        for path in self.process_paths:
            process = get_path(self.state, path)
            instance = process.get('instance') if isinstance(process, dict) else None
            if instance is None:
                continue
            rt = getattr(instance, '_protocol_runtime', None)
            if rt is None or not hasattr(rt, 'tick_lifecycle'):
                continue
            managed.add(path)
            entry = groups.setdefault(id(rt), (rt, []))
            entry[1].append((path, process))

        partition = (managed, list(groups.values()))
        self._runtime_partition_cache = partition
        return partition

    def _run_tick_lifecycle(
            self,
            runtime,
            group,
            end_time: float,
            full_step: float,
            force_complete: bool,
    ) -> float:
        """Delegate the full invoke+apply lifecycle for a runtime's managed
        processes to its ``tick_lifecycle`` method. Returns the updated
        ``full_step`` (smallest interval across all groups + plain procs).

        The runtime returns one combined Defer covering all its processes;
        we stash that under a ``common_path`` key in ``self.front`` so the
        apply pass walks the schema once for the entire batch instead of
        N times (one per process).
        """
        # Build the list of ProcessTickRequest dicts the runtime expects.
        requests = [
            {
                'path': path,
                'instance': process['instance'],
                'interval': process.get('interval'),
            }
            for path, process in group
        ]
        # Pass composite (self) so the runtime can use whatever it needs
        # — state (composite.state), schema (composite.schema), core
        # (composite.core), and projection helpers (composite._cached_project)
        # — without us prematurely committing to a narrower contract.
        tick_t0 = _time.monotonic()
        result = runtime.tick_lifecycle(
            processes=requests,
            composite=self,
            global_time=self.state['global_time'],
            end_time=end_time,
            force_complete=force_complete,
        )
        # Attribute the whole batch's wall time under a synthetic key so
        # timing_summary() reports it without pretending per-process
        # attribution we don't have. process_update_time receives the same
        # delta so framework_time = total - process_time stays consistent.
        tick_dt = _time.monotonic() - tick_t0
        self.process_update_time += tick_dt
        batch_key = ('<batched>', type(runtime).__name__)
        self._per_process_time[batch_key] = (
            self._per_process_time.get(batch_key, 0.0) + tick_dt)
        if result is None:
            # Runtime declined — caller should fall back to per-process
            # path. We don't currently support partial fallback in the
            # same tick; runtimes that may decline should not implement
            # tick_lifecycle.
            return full_step

        next_time = result['next_time']
        process_paths = result['process_paths']
        applied = result.get('applied', False)

        interval = next_time - self.state['global_time']
        if interval < full_step:
            full_step = interval

        # Update each process's front entry with the next scheduled time —
        # other Composite logic (expire_process_paths, scheduling) reads
        # these per-path. Keep them in sync with the runtime's batch.
        for p in process_paths:
            if p not in self.front:
                self.front[p] = empty_front(self.state['global_time'])
            self.front[p]['time'] = next_time
            # Per-process update slot empty: the actual delta is either
            # carried by the combined defer at common_path (v2 path) or
            # already applied to ``composite.state`` directly by the
            # runtime (v3 path with ``applied=True``).
            self.front[p]['update'] = {}

        if applied:
            # v3 — runtime mutated state directly. Skip apply_updates entirely
            # for these processes; the framework only needs to advance time.
            # Useful when per-cell/per-tick reconcile cost dominates and the
            # runtime can do a vectorized array op instead of a schema walk.
            #
            # ``run()`` decides whether to call ``apply_updates`` based on
            # whether front[path]['update'] is truthy — by leaving them all
            # empty here AND not placing a defer at common_path, we ensure
            # apply_updates is never called for this tick's managed group.
            return full_step

        # v2 — runtime returned a combined Defer; framework runs apply_updates
        # on it once for the whole batch.
        common_path = result['common_path']
        defer = result['defer']
        if common_path not in self.front:
            self.front[common_path] = empty_front(self.state['global_time'])
        self.front[common_path]['time'] = next_time
        self.front[common_path]['update'] = defer
        return full_step

    def find_instance_paths(self, state: Dict[str, Any]) -> None:
        """
        Identify all Step and Process instances in the current state.

        Populates:
            - self.process_paths
            - self.step_paths
            - self._active_protocol_runtimes (deduped by identity)
        """
        # Structural change incoming — drop schema-derived caches:
        # ``apply(dict)`` mutates schemas in place for ``_divide``
        # sentinels, so the promote() memo may now key off stale
        # schema layouts.
        self.core.invalidate_caches()
        self.process_paths = find_instance_paths(state, 'process_bigraph.composite.Process')
        if hasattr(self, 'step_paths'):
            previous_step_paths = self.step_paths.keys()
            self.step_paths = find_instance_paths(state, 'process_bigraph.composite.Step')
            if previous_step_paths != self.step_paths.keys():
                self.build_step_network()
        else:
            self.step_paths = find_instance_paths(state, 'process_bigraph.composite.Step')

        all_paths = set(
            list(self.process_paths.keys()) +
            list(self.step_paths.keys()))

        front_paths = set(
            self.front.keys())

        for removed_key in front_paths.difference(all_paths):
            # do we want to do anything with these?
            self.front.pop(removed_key)

        # Collect the deduped set of runtimes that batched-execution
        # protocols (Ray, REST-batching, …) attach to their shadow
        # processes via ``_protocol_runtime``. Each gets ``flush_pending``
        # called once between the per-tick invoke pass and apply_updates.
        runtimes = {}
        for path_dict in (self.process_paths, self.step_paths):
            for edge in path_dict.values():
                inst = edge.get('instance')
                rt = getattr(inst, '_protocol_runtime', None)
                if rt is not None:
                    runtimes[id(rt)] = rt
        self._active_protocol_runtimes = list(runtimes.values())

    def _realize_merge_subtrees(self, paths: List[tuple]) -> None:
        """Realize only the subtrees touched by ``port_merges``.

        ``apply_updates`` collects every path that gained new schema
        info from a process's port defaults. The full-state realize
        that previously followed walked the whole tree on every tick
        with merges; on the brownian-particles test that meant ~2000
        full walks for 200s of sim. Incremental realize over just the
        affected paths is bounded by the merge count (~ports per tick).
        """
        for path in paths:
            try:
                sub_schema, sub_state = self.core.traverse(
                    self.schema, self.state, list(path))
            except Exception:
                continue
            if sub_schema is None:
                continue
            # realize_root defaults to ``path`` so port_merges produced
            # inside the subtree get applied locally with the prefix
            # stripped. Merges that escape the subtree (via ``..``
            # wires) come back as ``escape_merges`` and need to land
            # in ``self.schema`` at their absolute paths.
            new_sub_schema, new_sub_state, escape_merges = self.core.realize(
                sub_schema, sub_state, path=tuple(path))
            if escape_merges:
                escape_merge_schema = self.core.resolve_merges(
                    {}, escape_merges)
                self.schema = self.core.resolve(
                    self.schema, escape_merge_schema)
            if not path:
                self.state = new_sub_state
                continue
            parent_state = self.state
            missing = False
            for key in path[:-1]:
                if not isinstance(parent_state, dict) or key not in parent_state:
                    missing = True
                    break
                parent_state = parent_state[key]
            if missing or not isinstance(parent_state, dict):
                continue
            parent_state[path[-1]] = new_sub_state

    def _realize_structural_subtrees(self, events: List[Any]) -> None:
        """Realize only the subtrees that structural events touched.

        After ``apply`` emits ``NodeAdded`` / ``Divided`` events, the new
        subtrees contain raw process declarations (config dicts) that
        need realizing into Process instances. The rest of the tree is
        already realized — re-walking it is wasted work that scales
        O(N) per division and so O(N²) over the simulation.

        This walks each affected subtree via ``core.traverse`` to fetch
        its (sub_schema, sub_state), realizes that pair, and splices the
        realized state back into ``self.state``. ``NodeRemoved`` is a
        no-op here — there's nothing to realize at a removed path.
        ``self.schema`` is left untouched: container schemas (Map,
        Tree) don't change shape on add/divide; dict containers were
        already mutated in place by ``apply``'s divide handler.
        """
        affected_paths: List[tuple] = []
        for event in events:
            if isinstance(event, NodeAdded):
                affected_paths.append(event.path + (event.key,))
            elif isinstance(event, Divided):
                for d_key in event.daughter_keys:
                    affected_paths.append(event.path + (d_key,))

        for path in affected_paths:
            try:
                sub_schema, sub_state = self.core.traverse(
                    self.schema, self.state, list(path))
            except Exception:
                continue
            if sub_schema is None:
                # ``traverse`` does not expand a parametrized container's
                # per-key schema from its ``_value`` (a Map/Tree shares one
                # ``_value`` across every key), so an added leaf under such a
                # container — e.g. a division daughter at ``agents/<id>`` —
                # comes back with no schema and would be skipped. Skipping it
                # leaves the subtree un-realized: its edges' output port
                # schemas are never promoted into the live schema (see the
                # ``_value`` merge below), which a consumer edge's view then
                # needs to resolve its wired store. Recover the subtree schema
                # from the parent container's ``_value`` so that realize can
                # run and produce the promoted sub-schema.
                try:
                    parent_schema, _parent_state = self.core.traverse(
                        self.schema, self.state, list(path[:-1]))
                except Exception:
                    parent_schema = None
                value_schema = None
                if isinstance(parent_schema, dict):
                    value_schema = parent_schema.get('_value')
                elif parent_schema is not None:
                    value_schema = getattr(parent_schema, '_value', None)
                if value_schema is None:
                    continue
                sub_schema = value_schema
            # realize_root defaults to ``path`` so port_merges produced
            # inside the new subtree are applied with the prefix
            # stripped (correct for the local sub_schema). Merges that
            # escape (e.g. ``..`` wires writing to global fields) come
            # back as ``escape_merges`` and must land on ``self.schema``
            # at their absolute paths.
            new_sub_schema, new_sub_state, escape_merges = self.core.realize(
                sub_schema, sub_state, path=tuple(path))
            # The realized sub-SCHEMA carries the subtree's promoted edge port
            # schemas (e.g. the Allocator's ``allocate`` store promoted from
            # the container default to ``map[map[list[integer]]]``). View
            # resolution (``precompile_link`` / ``core.view``) is schema-driven,
            # so without this promotion a consumer edge resolves the store to
            # the un-promoted default (None) even though the realized STATE
            # holds the correct content. The agent schema is shared across keys
            # via the container's ``_value``; merge the promoted sub-schema
            # there so every key (mother + daughters) resolves the new ports.
            if new_sub_schema is not None and len(path) >= 1:
                live_parent = self.schema
                ok = True
                for key in path[:-1]:
                    if isinstance(live_parent, dict) and key in live_parent:
                        live_parent = live_parent[key]
                    else:
                        live_parent = getattr(live_parent, key, None)
                    if live_parent is None:
                        ok = False
                        break
                if ok:
                    if isinstance(live_parent, dict) and '_value' in live_parent:
                        live_parent['_value'] = self.core.resolve(
                            live_parent.get('_value') or {}, new_sub_schema)
                    elif hasattr(live_parent, '_value'):
                        live_parent._value = self.core.resolve(
                            getattr(live_parent, '_value') or {}, new_sub_schema)
            if escape_merges:
                escape_merge_schema = self.core.resolve_merges(
                    {}, escape_merges)
                self.schema = self.core.resolve(
                    self.schema, escape_merge_schema)
            # Splice the realized state back at its path. The parent
            # container is a mutable dict (Map keys are dict-keyed at
            # state level), so we rewrite the leaf entry. Schema dicts
            # may have been mutated by apply's divide handler already.
            #
            # Skip if any intermediate key has vanished — events on the
            # same tick can interact (e.g. an added daughter immediately
            # divided again, or a divided daughter removed by a step
            # cascade), leaving the path stale by the time we splice.
            # The corresponding NodeRemoved/Divided event covers the
            # cleanup; nothing to realize here.
            parent_state = self.state
            missing = False
            for key in path[:-1]:
                if not isinstance(parent_state, dict) or key not in parent_state:
                    missing = True
                    break
                parent_state = parent_state[key]
            if missing or not isinstance(parent_state, dict):
                continue
            parent_state[path[-1]] = new_sub_state

    def _collect_subtree_store_paths(self, root_path: tuple) -> List[tuple]:
        """Every non-schema store path under ``root_path``, skipping the
        internal state of edges (process/step nodes). These are the trigger
        seeds for the subtree's own steps — ``trigger_steps`` explodes each
        into its prefixes, so recording containers and leaves alike covers
        triggers at any depth."""
        seeds: List[tuple] = []

        def walk(node, path):
            if not isinstance(node, dict):
                return
            if 'instance' in node:
                return  # an edge — its ports are wired, not triggers
            for key, child in node.items():
                if is_schema_key(key):
                    continue
                child_path = path + (key,)
                seeds.append(child_path)
                walk(child, child_path)

        sub = get_path(self.state, list(root_path))
        walk(sub, tuple(root_path))
        return seeds

    def _fire_added_subtree_steps(self, events: List[Any]) -> None:
        """Run the steps of each newly added/divided subtree once, in
        dependency order, without disturbing the step-walk state of an
        outer cascade that may be mid-drain (division is itself a Step, so
        this can be reentered from inside ``run_steps``). We save the
        walk/trigger bookkeeping, fire the new steps via the normal
        ``trigger_steps`` path (seeded by the subtree's own store paths),
        then restore so the caller's cascade continues unaffected."""
        trigger_paths: List[tuple] = []
        for event in events:
            if isinstance(event, NodeAdded):
                trigger_paths.extend(
                    self._collect_subtree_store_paths(event.path + (event.key,)))
            elif isinstance(event, Divided):
                for d_key in event.daughter_keys:
                    trigger_paths.extend(
                        self._collect_subtree_store_paths(event.path + (d_key,)))
        if not trigger_paths:
            return

        # Snapshot the step-walk bookkeeping the trigger cascade mutates.
        saved = {
            'steps_run': set(getattr(self, 'steps_run', set())),
            'steps_remaining': set(getattr(self, 'steps_remaining', set())),
            'trigger_state': getattr(self, 'trigger_state', None),
            'to_run': list(getattr(self, 'to_run', []) or []),
            '_layer_walk_replay': getattr(self, '_layer_walk_replay', None),
            '_layer_walk_recording': getattr(self, '_layer_walk_recording', None),
            '_layer_walk_cache_key': getattr(self, '_layer_walk_cache_key', None),
        }
        try:
            # Fresh walk for the added subtree only. steps_run is reset so
            # the new steps (never run) are eligible; the seed matches only
            # their triggers, so sibling agents' steps are not pulled in.
            self.steps_run = set()
            self.trigger_steps(trigger_paths)
        finally:
            self.steps_run = saved['steps_run']
            self.steps_remaining = saved['steps_remaining']
            self.trigger_state = saved['trigger_state']
            self.to_run = saved['to_run']
            self._layer_walk_replay = saved['_layer_walk_replay']
            self._layer_walk_recording = saved['_layer_walk_recording']
            self._layer_walk_cache_key = saved['_layer_walk_cache_key']

    def _apply_structural_events(self, events: List[Any]) -> None:
        """Update process/step indexes from apply-emitted structural events.

        Replaces the full-state ``find_instance_paths`` rescan when apply
        tells us exactly which subtrees changed. For each:
        - ``NodeAdded``: scan the new subtree only and merge any
          discovered Process/Step instances into the existing index.
        - ``NodeRemoved``: drop entries at-or-under the removed path.
        - ``Divided``: drop the mother's entries, scan each daughter
          subtree.

        Schema-derived caches are invalidated unconditionally because
        ``apply(dict)``'s ``_divide`` branch mutates schemas in place.

        Step network rebuild is conditional on step_paths actually
        changing — value-only structural events that don't add/remove
        any Step instances skip the rebuild.
        """
        self.core.invalidate_caches()

        previous_step_paths = (set(self.step_paths.keys())
                               if hasattr(self, 'step_paths') else set())
        if not hasattr(self, 'step_paths'):
            self.step_paths = {}

        def _index_subtree(root_path: tuple, subtree_state: Any) -> None:
            """Walk subtree, merge Process/Step instances into indexes."""
            # find_instances takes a dict; if subtree is a dict, walk;
            # if it's a leaf or wrapped instance, check at this level.
            if not isinstance(subtree_state, dict):
                return
            instance = subtree_state.get('instance')
            from process_bigraph.composite import Process as _Proc
            from process_bigraph.composite import Step as _Step
            if isinstance(instance, _Proc):
                self.process_paths[root_path] = subtree_state
                return  # Don't recurse into a process's internal state
            if isinstance(instance, _Step):
                self.step_paths[root_path] = subtree_state
                return
            # Recurse into non-instance dict
            for key, child in subtree_state.items():
                if is_schema_key(key):
                    continue
                _index_subtree(root_path + (key,), child)

        def _drop_under(root_path: tuple) -> None:
            """Remove process/step/front entries at-or-under root_path."""
            for path in list(self.process_paths.keys()):
                if path == root_path or path[:len(root_path)] == root_path:
                    del self.process_paths[path]
            for path in list(self.step_paths.keys()):
                if path == root_path or path[:len(root_path)] == root_path:
                    del self.step_paths[path]
            for path in list(self.front.keys()):
                if path == root_path or path[:len(root_path)] == root_path:
                    del self.front[path]

        for event in events:
            if isinstance(event, NodeAdded):
                added_path = event.path + (event.key,)
                # Read fresh subtree from realized state — event.state is
                # pre-realize (no instances yet).
                subtree = get_path(self.state, list(added_path))
                if subtree is not None:
                    _index_subtree(added_path, subtree)
            elif isinstance(event, NodeRemoved):
                removed_path = event.path + (event.key,)
                _drop_under(removed_path)
            elif isinstance(event, Divided):
                mother_path = event.path + (event.mother_key,)
                _drop_under(mother_path)
                for d_key in event.daughter_keys:
                    d_path = event.path + (d_key,)
                    subtree = get_path(self.state, list(d_path))
                    if subtree is not None:
                        _index_subtree(d_path, subtree)

        # Step network only needs rebuild if step_paths changed
        current_step_paths = set(self.step_paths.keys())
        if current_step_paths != previous_step_paths:
            # Rebuild the STATIC step graph but preserve the live walk of any
            # in-flight cascade (division is itself a Step, so this runs mid-
            # cascade). Then prune the walk's bookkeeping of steps that no
            # longer exist (e.g. a divided mother), so the caller's
            # ``cycle_step_state`` never dereferences a removed step.
            self.build_step_network(reset_walk=False)
            removed = previous_step_paths - current_step_paths
            if removed:
                if hasattr(self, 'steps_run'):
                    self.steps_run -= removed
                if hasattr(self, 'steps_remaining'):
                    self.steps_remaining -= removed
                if getattr(self, 'to_run', None):
                    self.to_run = [s for s in self.to_run if s not in removed]
                if getattr(self, 'trigger_state', None):
                    for node_key, waiting in list(self.trigger_state.items()):
                        if isinstance(waiting, set):
                            waiting -= removed

        # Sync front buffer: drop entries for paths no longer present
        all_paths = set(self.process_paths.keys()) | current_step_paths
        for removed_key in set(self.front.keys()).difference(all_paths):
            self.front.pop(removed_key)

    def _recheck_wires_after_structural(self) -> None:
        """Re-audit the wiring after a structural update changed the edges, so a
        coupling shift introduced by an added/realized edge (a division daughter,
        an ``_add``-ed agent) is caught by the same check as the genesis wiring.

        Off by default -> zero cost. When on, refresh the edge index first — it
        is only (re)built at construction, not by either structural write path —
        so the check sees the new wiring; then ``record`` updates ``wire_shifts``
        and emits a ``wire.shift`` event for each *newly* introduced shift
        (hazards already reported at the last check are not re-emitted), while
        ``raise`` fails loud on any shift. The audit is a full re-walk, not just
        the new edges: a structural change can promote a shared store's type
        (e.g. a ``map`` ``_value``) and so shift a pre-existing producer, which a
        new-edges-only check would miss. Covers both the incremental
        (``_apply_structural_events``) and the full-realize fallback paths."""
        if getattr(self, '_wire_check_mode', 'off') == 'off':
            return
        self.edge_paths = {**self.process_paths, **self.step_paths}
        self.wire_shifts = check_wires(
            self, self._wire_check_mode, previous=self.wire_shifts)

    def _build_view_project_cache(self) -> None:
        """Precompile view/project operations for each process path.

        Delegates to core.precompile_link() which pre-resolves wire paths
        and precomputes projection schemas so that runtime view/project
        calls bypass schema traversal entirely.

        Populates ``self._compiled_links`` with a compiled entry per
        process/step path (skipping paths that precompile_link cannot
        resolve). ``_cached_view`` / ``_cached_project`` consult this
        cache and fall through to the slow ``core.view`` / ``core.project``
        path for any path not present.
        """
        self._compiled_links = {}

        for path in list(self.process_paths) + list(self.step_paths):
            compiled = self.core.precompile_link(
                self.schema, self.state, path)
            if compiled is not None:
                self._compiled_links[path] = compiled

    def _invalidate_caches(self) -> None:
        """Invalidate precompiled link caches, forcing rebuild on next use."""
        self._compiled_links = {}
        self._update_check_ports = {}
        self._runtime_partition_cache = None

    def _cached_view(self, path: Tuple[str, ...]) -> Dict[str, Any]:
        """View using precompiled link cache when available, falling back
        to the slow path otherwise.

        precompile_link resolves wire paths and precomputes projection
        schemas at build_step_network time so per-tick view calls
        bypass schema traversal. The fallback to core.view covers
        paths that weren't pre-compiled (e.g. freshly added processes
        between cache rebuilds)."""
        compiled = self._compiled_links.get(path)
        if compiled is not None:
            view_compiled = compiled.get('view')
            if view_compiled is not None:
                return self.core.view_fast(view_compiled, self.state)
        return self.core.view(self.schema, self.state, path)

    def _cached_project(self, path: Tuple[str, ...], view: Any,
                        ports_key: str = 'outputs') -> Any:
        """Project using precompiled link cache when available, falling
        back to the slow path otherwise. Only outputs are precompiled
        (inputs never get projected back into state); other ports fall
        through to the slow path."""
        if ports_key == 'outputs':
            compiled = self._compiled_links.get(path)
            if compiled is not None and compiled.get('project') is not None:
                return self.core.project_ports_fast(compiled['project'], view)
        return self.core.project(
            self.schema, self.state, path, view, ports_key)

    def merge(self, schema: Dict[str, Any], state: Dict[str, Any], path: Optional[List[str]] = None) -> None:
        """
        Merge a new schema/state subtree into the Composite.

        Args:
            schema: Schema dictionary to merge.
            state: State dictionary to merge.
            path: Path where merge should occur (default: root).
        """
        path = path or []
        self.schema, self.state = self.core.combine(
            self.schema,
            self.state,
            schema,
            state)

        self.find_instance_paths(self.state)
        self._build_view_project_cache()

    def merge_schema(
            self,
            schema: Dict[str, Any],
            path: Optional[List[str]] = None
    ) -> None:
        """
        Merge a new schema subtree into the current composite schema and regenerate state.

        Args:
            schema: The schema subtree to merge.
            path: Optional path at which to merge the schema (defaults to root).
        """
        path = path or []

        # Set the new schema subtree at the given path
        scoped_schema = set_path({}, path, schema)

        # Merge it into the existing schema
        self.schema = self.core.merge(self.schema, scoped_schema)

        # Re-generate state based on the new schema structure
        self.schema, self.state = self.core.generate(self.schema, self.state)

        # Re-scan the state tree for processes and steps
        self.find_instance_paths(self.state)

    def apply(self, update: Dict[str, Any], path: Optional[List[str]] = None) -> None:
        """
        Apply an update to the current state.

        Args:
            update: A state update dictionary.
            path: Optional path to scope the update under.
        """
        path = path or []
        scoped_update = set_path({}, path, update)
        self.state, merges = self.core.apply(self.schema, self.state, scoped_update)
        if merges:
            self.schema = self.core.resolve_merges(self.schema, merges)
        self.find_instance_paths(self.state)


    # ===================
    # Serialization & I/O
    # ===================

    def serialize_state(self) -> Dict[str, Any]:
        """
        Serialize the internal state using the core serializer.

        Returns:
            A serialized representation of the current state.
        """
        return self.core.serialize(self.schema, self.state)

    def serialize_schema(self) -> Dict[str, Any]:
        """
        Serialize the schema (schema) using the core serializer.

        Returns:
            A serialized schema representation.
        """
        return self.core.render(self.schema)

    def nextflow(self, options: Optional[Dict[str, Any]] = None) -> str:
        """Render this composite as a Nextflow DSL2 workflow document.

        Delegates to ``process_bigraph.nextflow.render_composite``. See
        that module for the full renderer description and the schema
        annotations (``_cardinality``, ``_nextflow``,
        ``_nextflow_directives``) it consumes.

        Args:
            options: optional renderer options; currently
                ``workflow_name`` (default ``'main'``) and ``header``
                (default ``nextflow.enable.dsl=2``) are recognized.

        Returns:
            The rendered Nextflow document as a string.
        """
        from process_bigraph.nextflow import render_composite
        return render_composite(self, options)

    def save(
            self,
            filename: str = 'composite.json',
            outdir: str = 'out',
            schema: bool = False,
            state: bool = False
    ) -> None:
        """
        Save the composite to a JSON file.

        Args:
            filename: Output filename.
            outdir: Output directory.
            schema: Whether to include the serialized schema.
            state: Whether to include the serialized state.
        """
        if not schema and not state:
            schema = state = True

        document = {}
        if state:
            document['state'] = self.serialize_state()
        if schema:
            document['schema'] = self.serialize_schema()

        os.makedirs(outdir, exist_ok=True)
        filepath = os.path.join(outdir, filename)
        # outjson = json.dumps(
        #     document,
        #     default=encode_key)

        with open(filepath, 'w') as outfile:
            json.dump(document, outfile, separators=(',', ':'))
            print(f"Saved composite to {filepath}")

    def save_bundle(
            self,
            outdir: str = 'out/bundle',
            schema: bool = False,
            state: bool = False,
            min_bytes: int = 10_000,
    ) -> Dict[str, Any]:
        """Save the composite as a directory bundle with externalized arrays.

        Uses the dispatched ``bundle`` method to serialize state, which
        writes large arrays directly to Parquet files (skipping the
        intermediate Python-list representation). The remaining document
        (with ``$bundle_ref`` markers) is written to ``outdir/document.json``.

        Args:
            outdir: Bundle directory path (will be created).
            schema: Whether to include the serialized schema.
            state: Whether to include the serialized state.
            min_bytes: Minimum raw byte size to externalize an array.

        Returns:
            Summary dict with file counts and sizes.
        """
        from bigraph_schema.methods.bundle import BundleContext

        if not schema and not state:
            schema = state = True

        arrays_dir = os.path.join(outdir, 'arrays')
        context = BundleContext(
            arrays_dir=arrays_dir, min_bytes=min_bytes)

        document = {}
        if state:
            # Use bundle dispatch — goes directly from numpy to Parquet,
            # no intermediate Python lists for large arrays.
            document['state'] = self.core.bundle(
                self.schema, self.state, context)
        if schema:
            document['schema'] = self.serialize_schema()

        # Write the document JSON (arrays already saved by bundle dispatch)
        os.makedirs(outdir, exist_ok=True)
        doc_path = os.path.join(outdir, 'document.json')

        # Sanity-check for ndarrays that bundle() should have externalized.
        import numpy as _np
        def _find_np(obj, path=''):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _find_np(v, f'{path}.{k}')
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    _find_np(v, f'{path}[{i}]')
            elif isinstance(obj, _np.ndarray):
                raise TypeError(
                    f'ndarray at {path} was not bundled (shape={obj.shape}, '
                    f'dtype={obj.dtype}) — schema probably mismatches the '
                    f'actual runtime type')
        _find_np(document)
        with open(doc_path, 'w') as f:
            json.dump(document, f, separators=(',', ':'))

        # Summary
        doc_size = os.path.getsize(doc_path)
        array_sizes = {}
        if os.path.isdir(arrays_dir):
            for fname in os.listdir(arrays_dir):
                fpath = os.path.join(arrays_dir, fname)
                array_sizes[fname] = os.path.getsize(fpath)
        total_array_bytes = sum(array_sizes.values())

        summary = {
            'document_size': doc_size,
            'num_arrays': len(context.refs),
            'total_array_bytes': total_array_bytes,
            'total_bytes': doc_size + total_array_bytes,
            'array_files': array_sizes,
        }

        print(f"Saved bundle to {outdir}/")
        print(f"  document.json: {doc_size / 1e6:.1f} MB")
        print(f"  arrays: {len(context.refs)} files, "
              f"{total_array_bytes / 1e6:.1f} MB")
        print(f"  total: {(doc_size + total_array_bytes) / 1e6:.1f} MB")

        return summary

    @classmethod
    def load_bundle(
            cls,
            bundle_dir: str,
            core: Optional[Any] = None,
            **kwargs,
    ) -> 'Composite':
        """Load a composite from a bundle directory.

        Reads ``document.json``, resolves ``$bundle_ref`` markers by
        loading the corresponding Parquet files, and constructs a new
        Composite.

        Args:
            bundle_dir: Path to the bundle directory.
            core: The bigraph-schema core (with registered types).
            **kwargs: Extra arguments passed to the Composite constructor
                (e.g. ``parallel_steps=True``).

        Returns:
            A new Composite instance.
        """
        from process_bigraph.bundle import load_bundle

        document = load_bundle(bundle_dir, as_numpy=True)
        # The bundle's state is authoritative — it was saved post-init
        # so it already contains every contribution the per-process
        # ``link_state`` pass would re-add. Combining ``initial_state()``
        # on top here would clobber correctly-divided values (e.g. a
        # daughter's halved bulk array) with mother-shaped originals.
        #
        # ``run_steps_on_init`` fires derivers (mass listeners,
        # post-division-mass-listener) at startup, mirroring v1's
        # ``Engine.run_steps()`` call in ``__init__``. The bundle was
        # saved with mother's pre-divide derived state (the post-divide
        # cascade halts at the structural change to match v1's
        # DivisionDetected exception). Running derivers on load
        # refreshes those values from the daughter's halved bulk before
        # any process reads them.
        config = {
            'skip_process_state': True,
            'run_steps_on_init': True,
            **document,
            **kwargs,
        }
        return cls(config, core=core)


    # ==================
    # Interface & Wiring
    # ==================

    def inputs(self) -> Dict[str, Any]:
        """Return the composite's input schema (wired to the bridge)."""
        return self.process_schema.get('inputs', {})

    def outputs(self) -> Dict[str, Any]:
        """Return the composite's output schema (wired to the bridge)."""
        return self.process_schema.get('outputs', {})

    def read_bridge(self, state: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """
        View the external bridge output ports using the current or provided state.

        This method uses the composite's interface and bridge configuration to extract
        the substate that corresponds to external output ports.

        Args:
            state: Optional state dictionary. If not provided, uses `self.state`.

        Returns:
            A dictionary of output values from the bridge view, or None if not found.
        """
        # Fast path: composites without an output bridge (like vEcoli)
        # call this on every apply_updates. Skip the view_ports call
        # entirely when there's nothing to read.
        # ``_effective_bridge`` merges ``bridge.outputs`` with
        # ``bridge.conduits`` so conduit data also flows up to the
        # outer (the difference is purely whether it ALSO gets
        # applied locally — see ``_strip_conduit_paths``).
        bridge_outputs = self._effective_bridge.get('outputs') if self._effective_bridge else None
        if not bridge_outputs:
            return None

        state = state or self.state

        bridge_view = self.core.view_ports(
            self.schema,
            state,
            (),
            self.interface()['outputs'],
            bridge_outputs)

        return bridge_view


    # =======================
    # Step Network Management
    # =======================

    def build_step_network(self, reset_walk: bool = True) -> None:
        """
        Construct the internal dependency network for all registered steps.

        This includes:
        - Finding trigger paths for each step based on their input wires
        - Registering wildcard triggers (e.g. `*`-based patterns)
        - Building a graph of data dependencies between steps
        - Initializing tracking structures for trigger state and pending steps
        - Populating the `self.to_run` queue with steps ready to execute

        ``reset_walk`` (default True) controls the dynamic walk state. At
        construction — and any time the whole network should run fresh — it
        is True: ``steps_run`` is cleared and ``reset_step_state`` /
        ``cycle_step_state`` seed ``self.to_run`` with the first runnable
        layer. On a MID-RUN structural rebuild (``_apply_structural_events``)
        it is False: only the static structure (triggers + dependency graph)
        is rebuilt, and the live walk bookkeeping of an in-flight cascade
        (``steps_run`` / ``steps_remaining`` / ``trigger_state`` / ``to_run``)
        is left untouched. Resetting it there re-ran already-run sibling
        steps and consumed the first layer out from under the caller's own
        ``cycle_step_state``; newly-added steps are instead fired explicitly
        by ``_fire_added_subtree_steps``.
        """
        self.step_triggers: Dict[Tuple[str, ...], List[Union[str, Tuple[str, ...]]]] = {}
        self.star_triggers: Dict[Tuple[str, ...], List[Union[str, Tuple[str, ...]]]] = {}

        # Collect triggers for each step's input schema
        for step_path, step in self.step_paths.items():
            step_triggers = find_step_triggers(step_path, step)
            self.step_triggers = merge_collections(self.step_triggers, step_triggers)

        # Identify wildcard-based triggers (those containing '*')
        for trigger_path in self.step_triggers:
            if "*" in trigger_path:
                self.star_triggers[trigger_path] = self.step_triggers[trigger_path]

        # Track which steps have already executed in the current cycle.
        # Preserve it on a mid-run structural rebuild so an in-flight
        # cascade's progress is not lost.
        if reset_walk or not hasattr(self, 'steps_run'):
            self.steps_run: Set[Union[str, Tuple[str, ...]]] = set()

        # Build the step execution dependency graph
        self.step_dependencies, self.node_dependencies = build_step_network(self.step_paths)

        # Reject only NON-DETERMINISTIC dependency cycles among zero-time
        # steps. The paper (Supplement 1, 3.8.4) guarantees the step network
        # is a DAG, but in practice ``determine_steps`` resolves a cycle by
        # firing the highest-priority runnable step first: that is
        # deterministic when the cyclic steps carry distinct priorities, and
        # ``find_step_cycle`` allows those (with a warning). It returns a
        # cycle here only when two of its members share a priority, so the
        # tie would fall through to a hash-seed-dependent order and the same
        # document would give different results in different processes
        # (issue #233).
        cycle = find_step_cycle(self.step_dependencies, self.node_dependencies)
        if cycle is not None:
            def _name(step_key):
                if isinstance(step_key, (tuple, list)):
                    return '/'.join(str(part) for part in step_key)
                return str(step_key)
            rendered = ' -> '.join(_name(step_key) for step_key in cycle)
            message = (
                f'non-deterministic step dependency cycle detected: '
                f'{rendered}. These steps form a zero-time feedback cycle AND '
                f'share a priority, so their evaluation order would depend on '
                f'PYTHONHASHSEED-driven set-iteration order and differ between '
                f'processes (process-bigraph paper, Supplement 1, 3.8.4; '
                f'issue #233). Resolve it by giving the cyclic steps '
                f'distinct priorities (the scheduler then orders them '
                f'deterministically), removing one of the mutual input/output '
                f'wirings, or modelling the feedback as a Process with a '
                f'non-zero time interval.')
            # Issue #30: an author who accepts such a cycle can opt into a
            # warning instead of the raise. Resolution: the Composite's own
            # ``config['cycle_policy']`` wins; otherwise the
            # ``PROCESS_BIGRAPH_CYCLE_POLICY`` env var; otherwise ``'raise'``.
            # Anything but an explicit ``'warn'`` fails CLOSED (raises), so a
            # typo never silently drops the guard. In warn mode the cycle is
            # ordered by ``determine_steps``' priority/``repr`` fallback, which
            # is deterministic across processes (#284) but arbitrary — distinct
            # priorities still give a meaningful order.
            policy = (self.config.get('cycle_policy')
                      or os.environ.get('PROCESS_BIGRAPH_CYCLE_POLICY')
                      or 'raise')
            if str(policy).strip().lower() == 'warn':
                warnings.warn(
                    message + ' Proceeding because cycle_policy="warn": the '
                    'scheduler orders this cycle deterministically but '
                    'arbitrarily.',
                    stacklevel=2)
            else:
                raise ValueError(message)

        if not reset_walk:
            # Mid-run structural rebuild: static graph is refreshed above;
            # leave the live walk (steps_remaining/trigger_state/to_run)
            # alone so the caller's in-flight cascade is undisturbed.
            return

        # Initialize trigger fulfillment state and steps remaining
        self.reset_step_state(self.step_paths)

        # Compute the initial set of runnable steps
        self.to_run = self.cycle_step_state()

        self.clean_front(self.state)


    def initialize_steps(self, steps_to_run):
        # Identify downstream steps dependent on triggered ones
        steps_to_run = find_downstream(
            self.step_dependencies,
            self.node_dependencies,
            steps_to_run,
        )

        # Exclude steps already triggered in this timestep
        steps_to_run = {s for s in steps_to_run if s not in self.steps_run}
        # Mark all as triggered
        self.steps_run.update(steps_to_run)

        # Layer-walk cache: the SEQUENCE of layers produced by the trigger
        # graph walk is deterministic given the initial set of triggered
        # steps (and the static step network). Cache the sequence keyed
        # by frozenset(steps_to_run); replay it on subsequent ticks
        # without re-running determine_steps. Invalidated by
        # _last_apply_structural via expire_layer_walk_cache().
        cache = getattr(self, '_layer_walk_cache', None)
        if cache is None:
            cache = {}
            self._layer_walk_cache = cache
        cache_key = frozenset(steps_to_run)
        cached = cache.get(cache_key)
        if cached is not None:
            # Cache hit — replay the sequence. Set up an iterator and
            # mark recording=False so cycle_step_state pulls from it.
            self._layer_walk_replay = iter(cached)
            self._layer_walk_recording = None
            self.to_run = next(self._layer_walk_replay, [])
            return

        # Cache miss — record the walk as it runs.
        self._layer_walk_replay = None
        self._layer_walk_recording = []
        self._layer_walk_cache_key = cache_key

        # Initialize trigger fulfillment state and steps remaining
        self.reset_step_state(steps_to_run)

        # Compute the initial set of runnable steps
        self.to_run = self.cycle_step_state()


    def reset_step_state(
            self,
            step_paths: Dict[Union[str, Tuple[str, ...]], Any]
        ) -> None:
        """
        Reset the trigger tracking state for a given set of steps.

        Args:
            step_paths: A dictionary of step paths (as keys).
        """
        # Start with a fresh trigger state from the dependency graph
        self.trigger_state = build_trigger_state(self.node_dependencies, step_paths)

        # Track steps still waiting to be executed in this cycle
        self.steps_remaining: Set[Union[str, Tuple[str, ...]]] = set(step_paths)

    def cycle_step_state(self) -> List[Union[str, Tuple[str, ...]]]:
        """
        Evaluate the current trigger state and determine which steps can run.

        Uses the layer-walk replay cache when available, falling back to
        determine_steps when recording (cache miss) or when no cache is
        active (e.g. invoked from build_step_network).

        Returns:
            A list of step paths that are ready to be invoked in this cycle.
        """
        replay = getattr(self, '_layer_walk_replay', None)
        if replay is not None:
            return next(replay, [])

        to_run, self.steps_remaining, self.trigger_state = determine_steps(
            self.step_dependencies,
            self.steps_remaining,
            self.trigger_state
        )

        recording = getattr(self, '_layer_walk_recording', None)
        if recording is not None:
            recording.append(list(to_run))
            if not to_run:
                # Walk complete — commit the recording to the cache.
                cache = self._layer_walk_cache
                cache[self._layer_walk_cache_key] = recording
                self._layer_walk_recording = None

        return to_run

    def expire_layer_walk_cache(self) -> None:
        """Drop the layer-walk replay cache. Called when structural changes
        invalidate the step network."""
        self._layer_walk_cache = {}
        self._layer_walk_replay = None
        self._layer_walk_recording = None
        # Same lifetime: both describe the shape of the process network.
        self._runtime_partition_cache = None

    def _get_step_executor(self, n_needed: int):
        """Lazily build (or grow) the inner thread pool for layer parallelism.

        Sized to max(n_needed) we've seen so far, bounded by
        `parallel_workers` if set. Workers are daemon threads so the
        process can exit cleanly without explicit shutdown.
        """
        from concurrent.futures import ThreadPoolExecutor
        bound = self._parallel_workers
        target = n_needed if bound is None else min(n_needed, bound)
        # Recreate if existing pool is smaller than what we need.
        if self._step_executor is None or getattr(
                self._step_executor, '_max_workers', 0) < target:
            if self._step_executor is not None:
                self._step_executor.shutdown(wait=False)
            self._step_executor = ThreadPoolExecutor(
                max_workers=target,
                thread_name_prefix='pb-step')
        return self._step_executor

    def trigger_steps(self, update_paths: List[Tuple[str, ...]]) -> None:
        """
        Determine and run step processes triggered by recent state updates.

        Args:
            update_paths: Paths in the state that were updated.
        """
        steps_to_run: List[Tuple[str, ...]] = []

        for update_path in update_paths:
            for path in explode_path(update_path):
                # Check direct trigger matches. Copy the registry's list so
                # the extend() below never mutates the persistent trigger
                # registry (which would grow it unboundedly and cause
                # spurious re-triggers on later ticks).
                step_paths = list(self.step_triggers.get(path, []))

                # Also handle wildcard (*) path matches
                if self.star_triggers:
                    for star_trigger, star_steps in self.star_triggers.items():
                        if match_star_path(path, star_trigger):
                            step_paths.extend(star_steps)

                # Add steps to the execution queue
                for step_path in step_paths:
                    if step_path is not None:
                        steps_to_run.append(step_path)

        self.initialize_steps(steps_to_run)
        self.run_steps(self.to_run)
        # The ready queue has now been drained (``run_steps`` self-cascades
        # through the whole layer walk). Clear it so the next ``run()``'s
        # opening ``run_step_network`` does not re-fire this same layer at the
        # unchanged ``global_time`` — the chunking-dependent duplicate steps /
        # emitter rows of issue #296. Mirrors ``run_step_network`` (which
        # already clears after draining).
        self.to_run = []

    def run_steps(self, step_paths: List[Tuple[str, ...]]) -> None:
        """
        Execute a list of step processes, apply their updates, and handle cascading triggers.

        When `parallel_steps` is enabled and the layer has multiple steps,
        the per-step view + invoke phase runs concurrently across a
        ThreadPoolExecutor. apply_updates remains single-threaded so
        update reconciliation is atomic.

        Args:
            step_paths: A list of step path tuples to run.
        """
        if step_paths:
            n_steps = len(step_paths)
            use_pool = self._parallel_steps and n_steps > 1

            if use_pool:
                # Lazy-init the thread pool, sized to the largest layer
                # we've seen (bounded by parallel_workers if set).
                pool = self._get_step_executor(n_steps)
                # Each task: build view, invoke, return Defer.
                # _cached_view and process_update only read self.state /
                # self.schema and write per-step Defer wrappers — no
                # shared mutable state across threads. apply_updates
                # (called below, single-threaded) reconciles the Defers.
                def _run_one(step_path):
                    step = get_path(self.state, step_path)
                    if step is None:
                        # Step removed by a structural update earlier in
                        # this cascade (e.g. a division dropped the mother
                        # whose shape_step was already queued). Skip it;
                        # the daughters' steps run via the rebuilt network.
                        return None
                    state = self._cached_view(step_path)
                    instance = step.get('instance')
                    # _view_resolved emits only port-key entries; no schema
                    # keys to strip. perform_update sees the same dict.
                    if instance is not None and hasattr(instance, 'perform_update'):
                        if not instance.perform_update(state):
                            return None
                    return self.process_update(
                        step_path, step, state, -1.0, 'outputs',
                        already_clean=True)
                # list() forces all futures to resolve before continuing
                updates = [u for u in pool.map(_run_one, step_paths) if u is not None]
            else:
                updates = []
                for step_path in step_paths:
                    step = get_path(self.state, step_path)
                    if step is None:
                        # Step removed by a structural update earlier in
                        # this cascade (e.g. a division dropped the mother
                        # whose shape_step was already queued). Skip it;
                        # the daughters' steps run via the rebuilt network.
                        continue
                    # Use the precompiled view cache when possible. The
                    # direct core.view call falls back to view_ports which
                    # walks the wires every tick (~104 calls/sim_sec for
                    # vEcoli).
                    state = self._cached_view(step_path)

                    instance = step.get('instance')
                    # _view_resolved emits only port-key entries; no schema
                    # keys to strip. perform_update sees the same dict.
                    if instance is not None and hasattr(instance, 'perform_update'):
                        if not instance.perform_update(state):
                            continue

                    # Steps are always invoked with interval = -1.0
                    step_update = self.process_update(
                        step_path, step, state, -1.0, 'outputs',
                        already_clean=True)

                    updates.append(step_update)

            self._flush_protocol_runtimes()
            update_paths = self.apply_updates(updates)
            self.expire_process_paths(update_paths)

            # Opt-in halt: caller (e.g. EcoliSim) sets
            # ``_halt_after_structural`` to abort the post-divide step
            # cascade so daughters save with mother's pre-divide derived
            # state — mirroring v1 vivarium's ``DivisionDetected``
            # behavior. Default behavior continues cascading for
            # dynamic-structure tests that rely on spawn chains.
            if (getattr(self, '_halt_after_structural', False)
                    and getattr(self, '_last_apply_structural', False)):
                return

            to_run = self.cycle_step_state()

            if to_run:
                self.run_steps(to_run)


    # ====================
    # Simulation Execution
    # ====================

    def run(self, interval: float, force_complete: bool = False) -> None:
        """
        Advance simulation by running processes until a target time is reached.

        The method loops through all registered processes and executes their updates
        incrementally based on their configured interval. Updates are applied and
        steps are triggered accordingly.

        Update-timing contract (matters only when intervals are unequal)
        ----------------------------------------------------------------
        A process reads its input ports from the shared state **at the start of
        its interval** (the moment it becomes due), computes its update right
        then, and the delta is applied when ``global_time`` reaches
        ``due_time + interval`` — the "stash" model (Supplement 1, §3.8.6).
        This is **not** the idealized read-at-event-time ``t*`` rule of
        Supplement 1, §3.8.2: the two agree when every process shares one
        interval and diverge otherwise, because a slow process applies a delta
        computed from inputs as they stood one interval earlier. See
        :meth:`run_process` and ``docs/concepts/composites-and-templates.md``
        ("Update timing with unequal intervals").

        Chunking caveat: the read-at-start guarantee holds only for a process
        whose whole next interval fits inside this ``run`` call. A process whose
        next due time falls past ``global_time + interval`` is deferred to the
        next ``run`` call and re-reads its inputs there, so ``run(T)`` once can
        differ from several shorter ``run`` calls over the same span. For
        chunking-invariant results, pass an ``interval`` at least as large as the
        largest process interval, or keep intervals equal.

        After completion, ``self.process_update_time`` holds the cumulative time
        spent inside process ``invoke()`` calls, and ``self.framework_time`` holds
        the time spent in framework operations (view, project, apply, realize).

        Args:
            interval: Time interval to simulate.
            force_complete: If True, forces all processes to reach the end time.
        """
        self.process_update_time = 0.0
        self.framework_time = 0.0
        self._per_process_time = {}
        run_start = _time.monotonic()

        # Observability (process_bigraph.events): a ``run`` span when spans
        # are on, ``run.start``/``run.end`` always (no-ops when no sink is
        # configured), heartbeat counters reset per run.
        em = self._events = _events.get_emitter()
        if em.detail_timing:
            self._profile_per_process = True
        self._run_ticks = 0     # per-Composite, so nested runs do not clobber the outer count
        self._event_heap = None  # (re)built lazily by the heap path
        self._use_heap = self._decide_scheduler()
        # Rate limit: emit this pair if it is the first run on this Composite or
        # ``heartbeat_s`` has elapsed since the last emitted pair. An error at
        # the end overrides the decision (see ``finally``), because a failure is
        # never the event to drop.
        emit_pair = (
            self._run_emitted_at is None
            or (run_start - self._run_emitted_at) >= em.heartbeat_s)
        span = em.start_span('run', interval=interval) if (
            em.enabled and em.detail_spans and emit_pair) else None
        if emit_pair:
            em.event('run.start', interval=interval,
                     n_processes=len(self.process_paths), n_steps=len(self.step_paths),
                     parallel=bool(getattr(self, '_parallel_processes', False)),
                     global_time=self.state.get('global_time'))
        status, error = 'ok', None

        # Set the current-Composite contextvar so nested Steps can
        # reach the parent Composite (e.g. for CompositeDivision to
        # read parent cell tree state without going through wires).
        # Reset on exit so we don't leak the reference into other
        # control flows on the same thread.
        _cc_token = current_composite_var.set(self)
        try:
            return self._orchestration_strategy().advance(interval, force_complete, run_start)
        except BaseException as exc:
            status, error = 'error', f'{type(exc).__name__}: {exc}'
            raise
        finally:
            current_composite_var.reset(_cc_token)
            if em.enabled:
                total = _time.monotonic() - run_start
                # An error always reports, even when the rate limit had
                # suppressed this run's ``run.start``.
                report = emit_pair or status == 'error'
                if not report:
                    self._runs_folded += 1
                    self._folded_total += total
                    self._folded_process_time += self.process_update_time
                    self._folded_ticks += self._run_ticks
                else:
                    runs = self._runs_folded + 1
                    agg_total = self._folded_total + total
                    agg_process = self._folded_process_time + self.process_update_time
                    payload = {
                        'status': status, 'error': error,
                        'runs': runs,
                        'total': round(agg_total, 6),
                        'process_time': round(agg_process, 6),
                        'framework_time': round(agg_total - agg_process, 6),
                        'ticks': self._folded_ticks + self._run_ticks,
                        'global_time': self.state.get('global_time'),
                    }
                    if not emit_pair:
                        # The pair is unbalanced: this end has no matching
                        # start, because the error overrode the rate limit.
                        payload['start_suppressed'] = True
                    if self._per_process_time:
                        top = sorted(self._per_process_time.items(), key=lambda kv: kv[1], reverse=True)[:5]
                        payload['top5'] = [
                            ['/'.join(str(p) for p in k) if isinstance(k, tuple) else str(k), round(v, 6)]
                            for k, v in top]
                    em.event('run.end', level='error' if status == 'error' else 'info', **payload)
                    self._run_emitted_at = _time.monotonic()
                    self._runs_folded = 0
                    self._folded_total = 0.0
                    self._folded_process_time = 0.0
                    self._folded_ticks = 0
                if span is not None:
                    span.end(status, error)

    def _orchestration_strategy(self):
        """Resolve (and cache) this Composite's orchestration strategy from the
        registry. Defaults to ``temporal`` — the event-scheduling loop in
        :meth:`advance_tick` — so a Composite that declares no ``orchestration``
        runs exactly as before."""
        strat = getattr(self, "_orchestration", None)
        if strat is None:
            from process_bigraph.orchestration import get_orchestration
            name = self.config.get("orchestration") or "temporal"
            strat = self._orchestration = get_orchestration(name)(self)
        return strat

    def run_step_network(self) -> None:
        """Drain the ready-step DAG to completion: ``run_steps`` self-cascades
        through ``cycle_step_state``/``trigger_steps``, so this runs every
        currently-ready step in dependency order. The step-DAG primitive shared
        by the temporal and workflow orchestration strategies."""
        if self.to_run:
            self.run_steps(self.to_run)
            self.to_run = []

    def _decide_scheduler(self) -> bool:
        """Decide whether this run() uses the event-heap tick loop.

        Called once per run(). The heap path is only safe/beneficial for the
        serial, non-runtime-batched loop; parallel_processes and tick_lifecycle
        (sharded/Ray) composites keep the scan path. In 'auto' mode the heap is
        used only when more than one distinct process interval is present (a
        single-rate composite gains nothing and pays heap bookkeeping)."""
        if self._scheduler_mode == 'scan':
            return False
        if self._parallel_processes:
            return False
        managed, groups = self._partition_processes_by_runtime()
        if managed or groups:
            return False
        if self._scheduler_mode == 'heap':
            return True
        # 'auto': use the heap only for genuinely multi-rate composites.
        seen = set()
        for path in self.process_paths:
            process = get_path(self.state, path)
            seen.add(process.get('interval'))
            if len(seen) > 1:
                return True
        return False

    def advance_tick(self, end_time: float, force_complete: bool):
        """Execute ONE temporal tick toward ``end_time`` — the body of the
        event-scheduling loop. Returns ``(halted, force_complete)``: ``halted``
        is True when an opt-in structural halt fired and the run must stop now;
        ``force_complete`` is returned because the tick may clear it. The
        ``temporal`` strategy drives this in a loop while ``Composite`` owns the
        tick mechanics (front, invoke, apply), keeping strategies thin."""
        # Event-heap scheduler (O(P log P) vs the O(P) per-tick scan below).
        # Decided once per run() in _decide_scheduler.
        if self._use_heap:
            return self._advance_tick_heap(end_time, force_complete)
        full_step = math.inf
        self._run_ticks = getattr(self, '_run_ticks', 0) + 1
        self._em.heartbeat(global_time=self.state['global_time'])

        # Partition processes: runtime-batched (tick_lifecycle) vs per-process.
        managed_paths, runtime_groups = self._partition_processes_by_runtime()

        if self._parallel_processes and len(self.process_paths) > 1:
            full_step = self._run_processes_layer_parallel(
                end_time, full_step, force_complete,
                skip_paths=managed_paths)
        else:
            for path in self.process_paths:
                if path in managed_paths:
                    continue
                process = get_path(self.state, path)
                full_step = self.run_process(
                    path, process, end_time, full_step, force_complete)

        for rt, group in runtime_groups:
            full_step = self._run_tick_lifecycle(
                rt, group, end_time, full_step, force_complete)

        if full_step == math.inf:
            # No process ran — jump to the next scheduled process time
            next_event = end_time
            for path in self.front.keys():
                if self.front[path]['time'] < next_event:
                    next_event = self.front[path]['time']
            self.state['global_time'] = next_event

        elif self.state['global_time'] + full_step <= end_time:
            # At least one process ran — advance time and apply its update
            self.state['global_time'] += full_step
            updates = []
            paths = []

            for path, advance in self.front.items():
                if advance['time'] <= self.state['global_time'] and advance['update']:
                    updates.append(advance['update'])
                    advance['update'] = {}
                    paths.append(path)

            fw_start = _time.monotonic()
            self._flush_protocol_runtimes()
            update_paths = self.apply_updates(updates)
            update_paths.append(('global_time',))  # updated global time can trigger steps
            self.expire_process_paths(update_paths)
            self.steps_run = set()  # Reset for new timestep
            # Opt-in halt after structural change (EcoliSim parity). On halt the
            # run stops immediately, skipping the post-loop bookkeeping — the
            # driving loop returns without finalizing framework_time.
            if (getattr(self, '_halt_after_structural', False)
                    and getattr(self, '_last_apply_structural', False)):
                self.framework_time += _time.monotonic() - fw_start
                return True, force_complete
            self.trigger_steps(update_paths)
            self.framework_time += _time.monotonic() - fw_start

        else:
            # All remaining process events are beyond end_time
            self.state['global_time'] = end_time

        if force_complete and self.state['global_time'] == end_time:
            force_complete = False

        return False, force_complete

    def _advance_tick_heap(self, end_time: float, force_complete: bool):
        """Event-min-heap equivalent of ``advance_tick``.

        Same semantics, but the O(P) per-tick scans (discover due processes,
        compute the not-due ``full_step`` floor, find the next event, and
        collect applicable updates) become heap pops. Entries are
        ``(time, seq, path)``; a popped entry is stale (skipped) when it no
        longer matches ``self.front[path]['time']`` (lazy deletion). The heap
        is rebuilt whenever structure changes (``self._event_heap = None``)."""
        full_step = math.inf
        self._run_ticks = getattr(self, '_run_ticks', 0) + 1
        self._em.heartbeat(global_time=self.state['global_time'])
        gt = self.state['global_time']

        h = self._event_heap
        if h is None:
            # Mirror run_process's lazy front init: a newly added process path
            # (e.g. a division daughter) may be in process_paths but not yet in
            # front. empty_front schedules it at the current time (due now),
            # matching stock behavior.
            for p in self.process_paths:
                if p not in self.front:
                    self.front[p] = empty_front(self.state['global_time'])
            h = self._event_heap = [
                (self.front[p]['time'], i, p)
                for i, p in enumerate(self.process_paths)]
            heapq.heapify(h)
            self._heap_seq = len(h)

        # Discover due processes (front time <= gt) via heap pops.
        due = []
        while h and h[0][0] <= gt:
            t, _s, p = heapq.heappop(h)
            fp = self.front.get(p)
            if fp is None or fp['time'] != t:
                continue  # stale entry
            due.append(p)
        # Not-due floor on full_step = (min remaining event time) - gt.
        if h:
            delay = h[0][0] - gt
            if delay < full_step:
                full_step = delay
        # Run due processes (run_process folds their futures into full_step,
        # incl. the future>end_time guard), then re-push their new times.
        for p in due:
            process = get_path(self.state, p)
            full_step = self.run_process(p, process, end_time, full_step, force_complete)
            fp = self.front[p]
            if fp['time'] > gt:
                # Advanced normally — reschedule at its next event time.
                heapq.heappush(h, (fp['time'], self._heap_seq, p))
                self._heap_seq += 1
            elif not force_complete and fp['time'] + process['interval'] > end_time:
                # Horizon overrun: front['time'] did not advance and the next
                # step falls past this run's end. It cannot fire again this run,
                # so DROP it from the heap instead of re-popping it every
                # remaining tick (this is what kills the O(P x tail-ticks)
                # re-examination). The heap is rebuilt at the next run() from
                # ``front``, so the process returns deferred exactly as before.
                pass
            else:
                # Did not advance but not a horizon overrun (rare catch-up) —
                # keep it schedulable so it can fire again.
                heapq.heappush(h, (fp['time'], self._heap_seq, p))
                self._heap_seq += 1

        if full_step == math.inf:
            next_event = end_time
            if h and h[0][0] < next_event:
                next_event = h[0][0]
            self.state['global_time'] = next_event

        elif self.state['global_time'] + full_step <= end_time:
            self.state['global_time'] += full_step
            new_gt = self.state['global_time']
            updates = []
            update_paths_local = []
            # Applicable updates: front time <= new_gt. Pop them, collect any
            # pending delta, and re-push (they stay scheduled for their next run).
            apply_batch = []
            while h and h[0][0] <= new_gt:
                t, _s, p = heapq.heappop(h)
                fp = self.front.get(p)
                if fp is None or fp['time'] != t:
                    continue
                apply_batch.append((p, fp))
            for p, fp in apply_batch:
                if fp['update']:
                    updates.append(fp['update'])
                    fp['update'] = {}
                    update_paths_local.append(p)
                heapq.heappush(h, (fp['time'], self._heap_seq, p))
                self._heap_seq += 1

            fw_start = _time.monotonic()
            self._flush_protocol_runtimes()
            update_paths = self.apply_updates(updates)
            update_paths.append(('global_time',))
            self.expire_process_paths(update_paths)
            self.steps_run = set()
            if (getattr(self, '_halt_after_structural', False)
                    and getattr(self, '_last_apply_structural', False)):
                self._event_heap = None  # structure changed — rebuild next run
                self.framework_time += _time.monotonic() - fw_start
                return True, force_complete
            self.trigger_steps(update_paths)
            # A structural apply can add/remove process paths; drop the heap so
            # it rebuilds from the new front on the next tick.
            if getattr(self, '_last_apply_structural', False):
                self._event_heap = None
            self.framework_time += _time.monotonic() - fw_start

        else:
            self.state['global_time'] = end_time

        if force_complete and self.state['global_time'] == end_time:
            force_complete = False

        return False, force_complete

    def timing_summary(self) -> TimingSummary:
        """Return a ``TimingSummary`` describing the most recent ``run()`` call.

        The summary holds the aggregate process/framework split that has been
        available as ``self.process_update_time`` / ``self.framework_time``
        since v1.4, plus per-process attribution keyed by path. Each path's
        time is the cumulative ``invoke()`` duration across every tick in
        the run.

        Processes dispatched through a runtime's ``tick_lifecycle`` (e.g.
        sharded Ray runtimes) are reported under a single synthetic key
        ``("<batched>", "<RuntimeClassName>")`` — the framework hands the
        whole batch to the runtime in one call and has no visibility into
        per-process invoke timing inside the batch.

        Example::

            sim = Composite(doc, core=core)
            sim.run(10.0)
            print(sim.timing_summary().format())
        """
        return TimingSummary(
            total=self._last_run_total_time,
            process_time=self.process_update_time,
            framework_time=self.framework_time,
            per_process=dict(self._per_process_time),
        )

    def _raise_unfilled(self, unfilled_pairs) -> None:
        """Raise a contract-aware :class:`~process_bigraph.holes.UnfilledHoleError`
        for the open ``(path, site)`` pairs.

        Names each hole's required contract (typed face + conditions) and the
        registered processes that would fill it, in place of the opaque
        ``KeyError: 'data'`` an unfilled address site would otherwise raise deep
        in realization. The error subclasses ``ValueError``, so existing
        ``except ValueError`` callers keep catching it, and its message keeps the
        "not ground — required site(s) left unfilled" lineage.
        """
        from process_bigraph.holes import build_unfilled_hole_error
        ordered = sorted(unfilled_pairs, key=lambda pair: pair[0])
        raise build_unfilled_hole_error(self.core, ordered)

    def _require_ground_input(
            self,
            initial_schema: Dict[str, Any],
            initial_state: Dict[str, Any],
    ) -> None:
        """Reject unfilled template holes in the raw document, before realizing.

        The post-realize :meth:`_require_ground_document` check sees only the
        sites realization *kept*, which is too late for two cases:

        - **A — an open site silently swallowed.** When ``schema`` declares a
          store's type, ``realize`` takes the type from ``schema`` and drops
          the ``site`` in ``state``; the realized schema no longer contains a
          hole, so the post-check passes and the composite runs on the type's
          default value with no error — a template that was never filled runs
          as if it had been.
        - **B — an open ``address`` site.** A process/step node whose
          ``address`` is still a site cannot be realized at all: ``realize``
          fails inside ``realize_link`` with an opaque ``KeyError: 'data'``
          before the groundness check can report the real problem.

        Checking the document *as given* — the ``state`` as the caller wrote
        it, where sites still live — catches both and names the offending
        site, exactly as the baseline (state-only) case already does. The
        post-realize check stays as a backstop.

        Checked over **sites** (a ``_default``-carrying site is optional and
        does not block), consistent with :meth:`_require_ground_document`; see
        :func:`process_bigraph.templates.required_open_sites`.
        """
        try:
            from bigraph_schema.assembly import interfaces
            # A site is a state-level hole: inspect the document as written,
            # so a declared `schema` type cannot hide a `state` site.
            accessed = self.core.access(initial_state)
            # Keep one (path, site) per unique path; collect_sites/interfaces may
            # address a site more than once.
            unfilled = {}
            for path, site in interfaces(accessed)[0]._places:
                if getattr(site, '_default', None) is None:
                    unfilled.setdefault(tuple(path), site)
        except Exception:
            # If the raw document cannot be inspected for any reason, do not
            # mask that behind this check — fall through to realization and
            # the post-realize backstop, preserving prior behaviour.
            return

        if unfilled:
            self._raise_unfilled(list(unfilled.items()))

    def _require_ground_document(self) -> None:
        """Reject a document that still has unfilled template holes.

        A composite is runnable only once every required site is filled: an
        open site is a hole where a process or a value should be, and nothing
        downstream — wiring, scheduling, emitters — can be built over it.
        Checking here turns what would be a confusing failure deep in the run
        into a clear one at construction.

        This runs *after* realization as a backstop; the primary check is
        :meth:`_require_ground_input`, which inspects the raw document before
        realization can swallow or crash on an open site.

        Deliberately checked over **sites**, not ``is_ground``: any composite
        containing a process has unwired ports by construction, so
        ``is_ground`` is never true for a real composite and would reject
        everything. A site carrying a ``_default`` is optional — it can supply
        its own filler — so it does not block.
        """
        from bigraph_schema.assembly import collect_sites

        # ``collect_sites`` addresses each site twice (bare key and path);
        # collapse to one (path, site) per unique path.
        unfilled = {}
        for path, site in collect_sites(self.schema).values():
            if getattr(site, '_default', None) is None:
                unfilled.setdefault(tuple(path), site)

        if unfilled:
            self._raise_unfilled(list(unfilled.items()))

    def _require_advancing_interval(
            self,
            path: Union[str, Tuple[str, ...]],
            process_interval: Any,
    ) -> None:
        """Reject a process step that would not advance simulation time.

        The scheduler takes the smallest process interval as the step it
        advances ``global_time`` by. A non-positive interval therefore makes
        that step zero or negative, ``global_time`` never reaches
        ``end_time``, and ``run`` spins forever — a hang with no diagnostic.

        A ``Process`` must advance time, so this is always an error: fail
        loudly, naming the process and the offending value. Note an *omitted*
        interval is not affected — it takes the ``process`` schema default
        (1.0); only an explicit non-positive value (or a
        ``calculate_timestep`` that returns one) lands here.
        """
        readable = '/'.join(path) if isinstance(path, (tuple, list)) else path

        if process_interval is None:
            detail = 'None'
        elif not isinstance(process_interval, (int, float)) or isinstance(
                process_interval, bool):
            detail = f'{process_interval!r} (not a number)'
        elif process_interval != process_interval:      # NaN
            detail = 'NaN'
        elif process_interval > 0:
            return
        else:
            detail = repr(process_interval)

        raise ValueError(
            f"process {readable!r} has a non-advancing interval: {detail}. "
            f"A Process must advance time — the scheduler steps by the "
            f"smallest process interval, so a non-positive one would leave "
            f"global_time unchanged and run() would never terminate. Give "
            f"the process a positive 'interval' (omit it to take the "
            f"default of 1.0), or return a positive value from "
            f"calculate_timestep().")

    def run_process(
            self,
            path: Union[str, Tuple[str, ...]],
            process: Dict[str, Any],
            end_time: float,
            full_step: float,
            force_complete: bool
    ) -> float:
        """
        Run a process at a given path and determine its next scheduled time.

        This updates the `self.front` to store when the process is due next,
        and captures its update as a deferred computation.

        Read-at-start contract: when the process is due
        (``process_time <= global_time``), its input state is sliced **now**
        via ``_cached_view(path)`` and ``process_update`` is called immediately,
        but the resulting ``Defer`` is stashed in ``self.front[path]['update']``
        and only applied once ``global_time`` reaches ``future`` (= due time +
        interval). So inputs are read at the **start** of the interval and the
        delta lands at the **end**. With unequal intervals this differs from the
        read-at-event-time ``t*`` rule of Supplement 1 §3.8.2; it is the §3.8.6
        stash model. See :meth:`run` and the concepts doc for the full contract.

        Note: the ``'future'`` branch below pops a per-process state stash that
        §3.8.6 uses to keep a long interval chunking-invariant across successive
        ``run`` calls. Nothing currently writes that key, so a process whose next
        interval overruns the current ``run`` window is simply deferred and
        re-reads its inputs on the next ``run`` call (see the chunking caveat on
        :meth:`run`).

        Args:
            path: The path to the process in the state/schema tree.
            process: The dictionary representing the process (must contain 'interval').
            end_time: The simulation time to run up to.
            full_step: The current smallest time step among all processes.
            force_complete: If True, forces the process to reach `end_time` exactly.

        Returns:
            The updated `full_step`, i.e., the shortest remaining time across all processes.
        """
        # Initialize the front buffer for this process if missing
        if path not in self.front:
            self.front[path] = empty_front(self.state['global_time'])

        process_time = self.front[path]['time']

        if process_time <= self.state['global_time']:
            # Read-at-start stash (§3.8.6, issue #240). A process whose next
            # interval overruns this run() window still reads its inputs *now*,
            # at the start of the interval, and stashes them under 'future'; the
            # overrun branch below defers the firing without advancing
            # front['time'], and the next run() resumes from the stash instead
            # of re-reading at the boundary. Reading once at the start (rather
            # than skipping the slice and re-reading next run) is what makes a
            # run chunking-invariant: run(T) == any sum of run(dt) == T. The
            # stash also bounds the cost to one input slice per overrun — not
            # one per tick — because every later tick and run resumes through
            # this same slot rather than re-slicing.
            if 'future' in self.front[path]:
                future_front = self.front[path].pop('future')
                process_interval = future_front['interval']
                state = future_front['state']
            else:
                # Otherwise, slice the current state for the process
                state = self._cached_view(path)
                state_interval = process['interval']
                process_interval = process['instance'].calculate_timestep(state_interval, state)
                process['interval'] = process_interval

            self._require_advancing_interval(path, process_interval)

            # Determine the target time for the next update
            future = (
                min(process_time + process_interval, end_time)
                if force_complete
                else process_time + process_interval
            )

            # Apply rounding if global time precision is set
            if self.global_time_precision:
                future = round(future, self.global_time_precision)

            # Compute how long this process would advance
            interval = future - self.state['global_time']
            if interval < full_step:
                full_step = interval

            # Only proceed if the next step occurs within the target range
            if future <= end_time:
                # state came from _cached_view (or future_front whose source
                # is also _cached_view) — _view_resolved only emits port-key
                # entries, so the dict has no schema keys to strip.
                update = self.process_update(
                    path, process, state, process_interval,
                    already_clean=True)

                # Store the update to apply when simulation reaches `future` time
                self.front[path]['time'] = future
                self.front[path]['update'] = update
                # Fired within the window — no pending stash to carry forward.
                self.front[path].pop('future', None)
            else:
                # Overrun: the interval reaches past this run() window. Keep the
                # inputs read at the start of the interval — a snapshot, because
                # self.state keeps mutating before the next run() — together with
                # the chosen interval under 'future', and leave front['time']
                # unadvanced so the next run() resumes here and fires with THESE
                # inputs rather than re-reading at the boundary (issue #240).
                self.front[path]['future'] = {
                    'state': copy.deepcopy(state),
                    'interval': process_interval,
                }

        else:
            # This process is scheduled in the future — ensure we don't skip ahead
            process_delay = process_time - self.state['global_time']
            if process_delay < full_step:
                full_step = process_delay

        return full_step

    def _run_processes_layer_parallel(
            self,
            end_time: float,
            full_step: float,
            force_complete: bool,
            skip_paths: set = None,
    ) -> float:
        """Parallel analog of the per-tick `for path in self.process_paths`
        loop. Splits run_process into a schedule pass (sequential, cheap)
        and an invoke pass (parallelized over the same ThreadPoolExecutor
        used by parallel_steps).

        Semantics are identical to the serial loop: same schedule decisions,
        same Defers stored at the same self.front[path] slots. Only the
        order in which `instance.invoke()` calls happen changes.

        Safe when:
          - `instance.update()` releases the GIL on its hot path (network
            I/O, Ray actor calls, numpy/scipy/C extensions).
          - Processes don't share mutable state across each other.

        Not safe when processes share mutable state or hold global locks.
        Like `parallel_steps`, this is opt-in for that reason.

        ``skip_paths`` (set of paths) is consulted in the schedule pass
        and any matching process is skipped — used by ``run()`` to exclude
        runtime-managed processes (those handled via ``tick_lifecycle``).
        """
        skip_paths = skip_paths or set()
        # ---- schedule pass: decide which processes are due now ---------- #
        due = []  # (path, process_dict, state, future_time, process_interval)
        for path in self.process_paths:
            if path in skip_paths:
                continue
            process = get_path(self.state, path)
            if path not in self.front:
                self.front[path] = empty_front(self.state['global_time'])
            process_time = self.front[path]['time']

            if process_time <= self.state['global_time']:
                if 'future' in self.front[path]:
                    future_front = self.front[path].pop('future')
                    process_interval = future_front['interval']
                    state = future_front['state']
                else:
                    state = self._cached_view(path)
                    state_interval = process['interval']
                    process_interval = process['instance'].calculate_timestep(
                        state_interval, state)
                    process['interval'] = process_interval

                self._require_advancing_interval(path, process_interval)

                future = (
                    min(process_time + process_interval, end_time)
                    if force_complete
                    else process_time + process_interval
                )
                if self.global_time_precision:
                    future = round(future, self.global_time_precision)

                interval = future - self.state['global_time']
                if interval < full_step:
                    full_step = interval

                if future <= end_time:
                    due.append((path, process, state, future, process_interval))
            else:
                process_delay = process_time - self.state['global_time']
                if process_delay < full_step:
                    full_step = process_delay

        if not due:
            return full_step

        # ---- invoke pass: parallel via the shared step executor --------- #
        # process_update calls instance.invoke(state, interval); that's the
        # only blocking part. Note: process_update accumulates into
        # self.process_update_time — there's a benign race on that counter
        # under contention, but it's only a metric (not correctness).
        def _invoke(item):
            path, process, state, _future, process_interval = item
            return path, self.process_update(
                path, process, state, process_interval, already_clean=True)

        if len(due) > 1:
            pool = self._get_step_executor(len(due))
            # Carry the observability span context (a ContextVar) into the
            # worker threads: each call runs in its own copy of this thread's
            # context, so events emitted from a worker carry the run's ids.
            snapshot = contextvars.copy_context()
            results = list(pool.map(lambda item: snapshot.copy().run(_invoke, item), due))
        else:
            results = [_invoke(due[0])]

        # ---- bookkeep pass: store Defers + update self.front time slots - #
        future_by_path = {p: fut for (p, _, _, fut, _) in due}
        for path, defer in results:
            self.front[path]['time'] = future_by_path[path]
            self.front[path]['update'] = defer

        return full_step

    def process_update(
            self,
            path: Union[str, Tuple[str, ...]],
            process: Dict[str, Any],
            states: Dict[str, Any],
            interval: float,
            ports_key: str = 'outputs',
            already_clean: bool = False,
    ) -> Defer:
        """
        Start generating a process's update and wrap it in a deferred transformation.

        This is similar to invoking a process directly, but it delays transformation
        into absolute state terms until `.get()` is called on the returned `Defer` object.

        Args:
            path: The path to the process in the state/schema tree.
            process: The dictionary representing the process instance (must include 'instance').
            states: The current state values at the process’s ports.
            interval: The time interval to simulate.
            ports_key: Which port ('inputs' or 'outputs') to use when projecting the update.
            already_clean: Set True when ``states`` was already passed through
                ``strip_schema_keys`` by the caller (e.g. ``run_steps``)
                so we skip the redundant strip.

        Returns:
            A `Defer` object that, when resolved, transforms the update to absolute paths.
        """
        # Strip schema-specific metadata from the state (once, unless caller did)
        clean_state = states if already_clean else strip_schema_keys(states)

        # Invoke the process and retrieve a wrapped SyncUpdate object.
        # On failure, record WHICH process/step, at what global_time, with a
        # summary of the state it was handed (process_bigraph.events), then
        # re-raise the ORIGINAL exception unchanged -- callers may classify
        # control-flow exceptions by type, so the type must propagate as is.
        t0 = _time.monotonic()
        try:
            update = process['instance'].invoke(clean_state, interval)
        except BaseException as exc:
            self._em.exception(
                exc,
                path='/'.join(str(p) for p in path) if isinstance(path, (list, tuple)) else str(path),
                cls=type(process['instance']).__name__,
                address=process.get('address'),
                is_step=(interval == -1.0),
                interval=interval,
                global_time=self.state.get('global_time') if isinstance(self.state, dict) else None,
                state_summary=_events.summarize_state(clean_state))
            raise
        dt = _time.monotonic() - t0
        self.process_update_time += dt
        # Opt-in runtime contract enforcement (design-by-contract Layer 3), gated by
        # the VIVARIUM_WORKBENCH_CONTRACTS env var — off by default, so this is one
        # cached comparison on the hot path. Checks requires against the input view
        # and ensures against the value just returned.
        mode = getattr(self, '_contract_mode', None)
        if mode is None:
            from process_bigraph.contract_runtime import contract_mode
            mode = self._contract_mode = contract_mode()
        if mode != 'off':
            enforcer = getattr(self, '_contract_enforcer', None)
            if enforcer is None:
                from process_bigraph.contract_runtime import ContractEnforcer
                enforcer = self._contract_enforcer = ContractEnforcer(mode)
            from process_bigraph.contract_runtime import enforce_process_contracts
            enforce_process_contracts(self, process, path, clean_state, update, enforcer)
        # Per-process attribution is opt-in (a dict write on the hot path);
        # the aggregate ``process_update_time`` above is always collected.
        # Same benign race as ``process_update_time`` under parallel dispatch —
        # metric data only.
        if self._profile_per_process:
            key = tuple(path) if isinstance(path, (list, tuple)) else (path,)
            self._per_process_time[key] = self._per_process_time.get(key, 0.0) + dt
        if self._em.detail_invoke:
            # Resolve SyncUpdate / Defer to plain dict for the trace; the
            # invoke return is opaque (SyncUpdate wraps a dict). We only need
            # a snapshot for the trace, so pull .get() if available.
            try:
                resolved = update.get() if hasattr(update, 'get') else update
            except Exception:
                resolved = '<unresolvable>'
            self._em.invoke(path, process['instance'], clean_state, interval, resolved)

        # Return a deferred object that will project the update when requested.
        # The projector is the module-level ``_project_process_update`` (not a
        # per-call closure) — ``args`` carries ``(self, ports_key, path)``.
        return Defer(update, _project_process_update, (self, ports_key, path))

    def finalize(self) -> Dict[Tuple[str, ...], Any]:
        """Ask every edge that has results for its completion-time output.

        An emitter accumulates per tick but its ``results`` — a durable
        handle to what it gathered — is meaningful **once, at the end**.
        Writing it from ``update`` would fire every downstream consumer on
        every tick, so emitters produce it here instead, through the same
        ``results`` port a flush step depends on.

        Each handle is written to wherever the edge's ``outputs['results']``
        wire points, and the steps watching that store are triggered. Returns
        ``{edge_path: handle}``.

        Additive: an edge with no ``finalize`` is skipped, and
        ``gather_emitter_results`` keeps working untouched.
        """
        handles: Dict[Tuple[str, ...], Any] = {}
        update_paths: List[Tuple[str, ...]] = []

        for path, step in self.step_paths.items():
            instance = step.get('instance') if isinstance(step, dict) else None

            # Prefer `results()` — the handle contract itself. `finalize` is a
            # name durable emitters already used for "flush buffers and close"
            # (the vivarium lineage: `BufferedEmitter.finalize(*, success)`
            # returns None and may only be called once). Calling that here
            # silently produced no handle *and* consumed the buffer close, so
            # a composite with a zarr/parquet sink finalized to nothing.
            produce_handle = getattr(instance, 'results', None)
            if callable(produce_handle):
                handles[path] = produce_handle(path=path)
            else:
                produce = getattr(instance, 'finalize', None)
                if not callable(produce):
                    continue
                try:
                    update = produce(path=path) or {}
                except TypeError:
                    update = produce() or {}
                if not update:
                    continue
                handles[path] = update.get('results')

            handle = handles[path]

            wire = (step.get('outputs') or {}).get('results')
            if not wire:
                continue

            target = tuple(path[:-1]) + tuple(wire)
            self.state = set_path(self.state, list(target), handle)
            update_paths.append(target)

        # NOTE: this deliberately does not re-run the step network. Steps are
        # scheduled as a per-tick DAG — ``determine_steps`` runs *every*
        # remaining step once a cycle starts, and by the end of a run
        # ``steps_remaining`` is empty — so there is no way to fire a
        # consumer exactly once at completion from here. A step wired to
        # ``results`` therefore reads the handle on the *next* run, or the
        # caller resolves it directly from the returned mapping. Making
        # completion-time consumers fire once needs a scheduler change; see
        # the design note in ``docs``.
        return handles

    def apply_updates(self, updates: List["Defer"]) -> List[Union[str, Tuple[str, ...]]]:
        """
        Apply a series of deferred updates and record the resulting bridge outputs.

        For each update in the list, the deferred `.get()` method is called, which
        may return a single update or a list of updates. Each is then applied to the
        composite's state, and corresponding bridge outputs are captured.

        Args:
            updates: A list of `Defer` objects representing delayed update functions.

        Returns:
            A list of update paths (used to determine which processes to refresh).
        """
        update_paths = []
        had_structural_changes = False
        had_structural_sentinels = False  # _add/_remove/_divide detected

        # Phase 1: Resolve all deferred updates and collect them.
        # Path discovery + structural detection happen during reconcile
        # (Phase 2) via a ReconcileSummary sink — no separate walk pass.
        resolved_updates = []
        for defer in updates:
            series = defer.get()
            if series is None:
                continue
            if not isinstance(series, list):
                series = [series]

            for update_schema, update_state in series:
                # read_bridge fast-paths to None when no bridge outputs
                # are configured (vEcoli's case) — no walk happens.
                bridge_update = self.read_bridge(update_state)
                if bridge_update:
                    self.bridge_updates.append(bridge_update)

                # CONDUITS: data destined for ``bridge.conduits`` ports
                # is emitted via the bridge above but stripped from the
                # local update_state so it never lands in self.state.
                # Used by cell-as-Composite divide where the daughter
                # _add/_remove sentinels must reach the outer.agents
                # map but must NOT instantiate nested daughter cell-
                # Composites inside the mother's local state (which
                # would cascade re-divide).
                if self._conduit_paths and isinstance(update_state, dict):
                    update_state = _strip_paths(update_state,
                                                self._conduit_paths)
                    if not update_state:
                        continue  # entirely conduit — no local apply

                resolved_updates.append((update_schema, update_state))

        # Phase 2: Reconcile all updates into a single combined update,
        # then apply once. This ensures atomic application of related
        # changes (e.g. unique molecule adds across linked types).
        if resolved_updates:
            # Combined-schema cache: most layers combine the same set of
            # update schemas every tick. Key by the tuple of input schema
            # ids; verify with a witness check (id may be reused after
            # GC, so we keep references to the originals alive).
            schema_ids = tuple(id(us) for us, _ in resolved_updates)
            cache = getattr(self, '_combined_schema_cache', None)
            if cache is None:
                cache = {}
                self._combined_schema_cache = cache
            entry = cache.get(schema_ids)
            combined_schema = None
            if entry is not None:
                witnesses, cached_schema = entry
                if all(w is r[0] for w, r in zip(witnesses, resolved_updates)):
                    combined_schema = cached_schema

            if combined_schema is None:
                # Cache miss — resolve once, then store with witnesses
                combined_schema = resolved_updates[0][0]
                for update_schema, _ in resolved_updates[1:]:
                    combined_schema = self.core.resolve(combined_schema, update_schema)
                cache[schema_ids] = (
                    tuple(us for us, _ in resolved_updates),
                    combined_schema,
                )

            # Reconcile all update states using the combined schema.
            # Install a summary sink so reconcile populates leaf paths
            # and the structural-sentinel flag during its existing walk
            # — eliminates the redundant per-defer _walk_update pass.
            summary = ReconcileSummary(paths=[])
            prev_sink = install_reconcile_sink(summary)
            try:
                all_states = [state for _, state in resolved_updates]
                combined_update = self.core.reconcile(combined_schema, all_states)
            finally:
                uninstall_reconcile_sink(prev_sink)
            update_paths = summary.paths
            self._em.count(leaf_paths_touched=len(update_paths))
            if summary.has_structural:
                had_structural_sentinels = True
                self._em.count(structural_changes=1)
                self._em.event(
                    'structure.changed', n_paths=len(update_paths),
                    sample_paths=['/'.join(str(p) for p in path) for path in update_paths[:8]],
                    global_time=self.state.get('global_time'))

            if combined_update:
                # NOTE: previously this path also forced
                # ``had_structural_sentinels = True`` whenever an
                # update touched a process subtree, because the older
                # code applied with the stripped ``combined_schema``
                # and would clobber link state. With ``promote``
                # supplying typed nodes (Array, Map, ProcessLink, ...)
                # at each apply path, value-only updates into a
                # process's path apply correctly without a full
                # realize. Only true sentinels (_add/_remove/_divide,
                # detected by the reconcile sink above) flip the
                # structural flag.
                pass

                # Apply needs the live state schema so dispatch sees
                # the underlying types (Array, Map, ProcessLink, etc.)
                # at each path. ``combined_schema`` alone reflects the
                # update's wire shape (often dict-of-int-keys for
                # array-cell projections) and loses the typed
                # information present in ``self.schema``. Without
                # promoting, an update of shape ``{i: {j: delta}}``
                # would land at apply with a dict schema but an
                # ndarray state — bypassing the Array-aware overload.
                # ``promote`` walks only the paths combined_schema
                # touches (vs ``resolve`` which walks all of
                # self.schema each tick); structural sentinels still
                # use the full resolve so divide/add/remove see the
                # mother's existing schema.
                if had_structural_sentinels:
                    apply_schema = self.core.resolve(
                        self.schema, combined_schema)
                else:
                    apply_schema = self.core.promote(
                        self.schema, combined_schema)
                # Collect structural events (NodeAdded/NodeRemoved/
                # Divided) emitted by sentinel handlers during apply.
                # On structural ticks, used to update process_paths/
                # step_paths indexes incrementally instead of re-scanning
                # the full state via find_instance_paths.
                structural_events = [] if had_structural_sentinels else None
                self.state, merges = self.core.apply(
                    apply_schema,
                    self.state,
                    combined_update,
                    update_has_structural=had_structural_sentinels,
                    events=structural_events)
                # For structural sentinels, apply mutates the
                # access-normalized form of ``apply_schema`` in place
                # (e.g. ``_divide`` pops the mother key and inserts
                # daughter keys in a dict subschema). ``apply_schema``
                # itself is the un-normalized input — it does NOT see
                # those mutations. Pull the cached normalized form
                # via ``access`` (cache hit since ``core.apply`` just
                # populated it) so ``self.schema`` reflects the post-
                # divide structure for downstream consumers.
                if had_structural_sentinels:
                    self.schema = self.core.access(apply_schema)

                if merges:
                    had_structural_changes = True
                    self.schema = self.core.resolve_merges(
                        self.schema,
                        merges)
                    # Track exactly which paths gained new schema info so
                    # we can realize only those subtrees instead of the
                    # whole tree (full realize was the dominant per-tick
                    # framework cost on tests with port_merges every tick,
                    # e.g. brownian_particles' 2000 ticks each triggering
                    # a full-state walk).
                    if not hasattr(self, '_merge_paths_pending'):
                        self._merge_paths_pending = []
                    for entry in merges:
                        # merges are (path, subschema, link_path); we
                        # only need the path prefix.
                        if entry and entry[0] is not None:
                            self._merge_paths_pending.append(tuple(entry[0]))

        # Schema merges (from process outputs introducing new fields)
        # require realize to fill defaults but do NOT add/remove
        # processes — no need to rebuild the step network.
        # Only actual structural sentinels (_add/_remove/_divide)
        # require find_instance_paths + build_step_network.
        if had_structural_changes:
            merge_paths = getattr(self, '_merge_paths_pending', None)
            if merge_paths:
                # Realize only the affected subtrees. Each merge path is
                # already covered by the incremental walk; deduplicate
                # under shortest-prefix containment so we don't visit
                # ancestor and descendant separately.
                unique = []
                for p in sorted(set(merge_paths), key=len):
                    if any(p[:len(u)] == u for u in unique):
                        continue
                    unique.append(p)
                self._realize_merge_subtrees(unique)
                self._merge_paths_pending = []
            else:
                # Fallback: no path info available — full realize.
                self.schema, self.state, _ = self.core.realize(
                    self.schema, self.state)
            self._build_view_project_cache()

        if had_structural_sentinels:
            # Real structural change: processes may have been
            # added/removed/replaced. Realize the affected subtrees
            # only (instantiating new daughter processes) instead of
            # re-walking the entire schema — full realize scales O(N)
            # per division and so O(N²) over a sim with N divisions.
            _prev_step_path_set = (set(self.step_paths.keys())
                                   if hasattr(self, 'step_paths') else set())
            if structural_events:
                self._realize_structural_subtrees(structural_events)
                self._apply_structural_events(structural_events)
            else:
                # Fallback: had_structural_sentinels was set but no
                # events emitted (e.g. _update_touches_process_path
                # detected an in-process update with no _add/_remove/
                # _divide sentinel). Full realize + rescan is correct
                # here — we don't know which subtrees changed.
                self.schema, self.state, _ = self.core.realize(
                    self.schema, self.state)
                self.find_instance_paths(self.state)
            self._build_view_project_cache()
            # Phase 4: re-audit the new wiring (both structural write paths), so
            # a ``raise``-mode shift aborts before the mis-wired steps run below.
            self._recheck_wires_after_structural()
            if hasattr(self, 'expire_layer_walk_cache'):
                self.expire_layer_walk_cache()

            # Fire the steps of any newly-added subtree ONCE, in dependency
            # order, like genesis. Without this a structurally ``_add``-ed
            # agent's internal steps never run: the update that added it
            # reports only the COARSE container path (e.g. ``('agents',)``),
            # which matches none of the new steps' fine-grained input
            # triggers (``('agents','new','src')``), and the genesis
            # ``run_step_network`` that unconditionally runs every step at
            # t=0 does not re-run for a mid-run addition. We seed
            # ``trigger_steps`` with the added subtree's own store paths so
            # exactly the new steps (and their intra-subtree downstream)
            # fire; already-run sibling agents are untouched because their
            # paths are not in the seed.
            if structural_events:
                new_step_paths = (set(self.step_paths.keys())
                                  - _prev_step_path_set)
                if new_step_paths:
                    self._fire_added_subtree_steps(structural_events)

        # Expose structural-change flag so the run loop can skip the
        # redundant expire_process_paths walk on value-only ticks.
        self._last_apply_structural = had_structural_sentinels
        return update_paths

    def expire_process_paths(self, update_paths: List[Union[str, Tuple[str, ...]]]) -> None:
        """
        Invalidate and refresh process paths if affected by recent updates.

        Now a no-op: ``apply_updates`` already maintains ``process_paths``,
        ``step_paths``, and the view-project cache via either
        ``_apply_structural_events`` (incremental, when structural
        sentinels emit events) or its fallback ``find_instance_paths``
        + ``_build_view_project_cache`` (when the sentinel was detected
        but no events surfaced). On value-only ticks no structural
        change occurred, so there is nothing to re-discover. Repeating
        the work here was the dominant framework cost on
        particle/division-heavy tests — ``find_instance_paths`` is a
        full-state walk that scaled with population, turning each
        division into O(N) work and the simulation into O(N²) overall.

        Args:
            update_paths: A list of hierarchical paths that were
                modified. Retained for caller compatibility; unused.
        """
        return


    # ====================
    # Update Integration
    # ====================
    # This section handles how updates from processes and steps are applied to
    # the global state, how downstream effects are triggered, and how bridge
    # outputs are collected.

    def update(self, state: Dict[str, Any], interval: float) -> List[Dict[str, Any]]:
        """
        Project input state, run the simulation interval, and return bridge updates.

        This is the main entry point for executing a time step of the composite.
        It performs:
        - Input projection using the bridge schema
        - Merging projected input into state
        - Executing processes for the given time interval
        - Returning updates for the bridge output

        Args:
            state: Input state to project into the composite.
            interval: Time interval to simulate.

        Returns:
            A list of updates generated for the bridge outputs.
        """
        project_schema, project_state = self.core.project_ports(
            self.interface()['inputs'],
            self.bridge.get('inputs', {}),
            [],
            state)
        # Absorb the projected input into our own state. Three cases:
        #   1) Empty input: nothing to do — skip entirely.
        #   2) Value-only input (no embedded Process/Step instances):
        #      schema-aware combine of values is sufficient. Skip
        #      find_instance_paths + _build_view_project_cache — the
        #      structural layout (process/step paths) cannot have
        #      changed.
        #   3) Structural input (carries new Process/Step instances):
        #      fall back to full merge() so process/step paths and
        #      view/project caches are rebuilt.
        # Without this split, every Composite-as-Process tick paid a
        # full re-walk of the inner cell (5000+ paths in vEcoli) plus
        # precompile_link for all 56 inner processes — for a typical
        # leaf-value bridge input that's pure overhead.
        if project_state:
            if state_has_instance(project_state):
                self.merge({}, project_state)
            else:
                self.schema, self.state = self.core.combine(
                    self.schema, self.state, {}, project_state)

        self.bridge_updates = []

        self.run(interval)

        # A composite used as a node completes when its update returns, so
        # this is where its completion-time outputs are produced: ask the
        # emitters for their `results` handles and let them cross the bridge
        # with everything else. That is what makes the outer network a
        # higher-order DAG — the whole simulation is one node, and a flush
        # step downstream of it depends on `results` as an ordinary edge.
        if self.finalize():
            # finalize writes straight into state, so it bypasses the
            # apply_updates path that normally records bridge output — read
            # the bridge once more so the handles reach the outer network.
            completion = self.read_bridge()
            if completion:
                self.bridge_updates.append(completion)

        return self.bridge_updates
