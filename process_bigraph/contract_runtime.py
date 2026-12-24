"""Opt-in runtime enforcement of edge contracts (design-by-contract Layer 3).

Gated by the ``VIVARIUM_WORKBENCH_CONTRACTS`` environment variable:

- ``off`` (default) — no checking, no cost beyond one mode comparison on the hot path.
- ``observe`` — collect violations onto the composite's enforcer (for a run record),
  never raise.
- ``enforce`` — raise :class:`ContractViolation` on the first violation (fail loud).

No mode mutates state. ``requires`` (``pre``) are checked against each edge's input
view before it runs; ``ensures`` (``post``) against the value the edge returns. A
condition that cannot be evaluated on the available data (an absent path, a ``.old``/
``.new`` reference this seam does not supply) is skipped — never a false violation.
This turns a leaf ``ensures`` axiom into a checked fact on real data.
"""
from __future__ import annotations

import os

from bigraph_schema.contract import resolve_contract

ENV_VAR = 'VIVARIUM_WORKBENCH_CONTRACTS'
_VALID_MODES = ('off', 'observe', 'enforce')


def contract_mode():
    """The enforcement mode from the environment — ``off`` for anything unrecognized."""
    mode = os.environ.get(ENV_VAR, 'off').strip().lower()
    return mode if mode in _VALID_MODES else 'off'


class ContractViolation(Exception):
    """A contract condition evaluated to false on real data at runtime."""

    def __init__(self, edge, kind, expr, values, global_time=None):
        self.edge = edge
        self.kind = kind          # 'requires' | 'ensures'
        self.expr = expr
        self.values = values
        self.global_time = global_time
        super().__init__(
            f'{kind} violated at {edge}: {expr!r} (values={values}, t={global_time})')


class ContractEnforcer:
    """Holds the mode and the collected violations for a composite's run."""

    def __init__(self, mode='off'):
        self.mode = mode if mode in _VALID_MODES else 'off'
        self.violations = []
        self.checked = 0
        self.skipped = []

    def record(self, violation):
        """Raise (enforce) or collect (observe) a violation; off does neither."""
        if self.mode == 'enforce':
            raise violation
        if self.mode == 'observe':
            self.violations.append(violation)


def _flatten(prefix, value, env):
    """Flatten a port→value view into ``{path_tuple: scalar_or_sequence}`` so the
    evaluator can resolve ``inputs.x`` / ``outputs.y.sub``."""
    if isinstance(value, dict):
        for key, sub in value.items():
            _flatten(prefix + (key,), sub, env)
    else:
        env[prefix] = value


def _resolve_update(update):
    """The plain dict an edge returned — a SyncUpdate's ``.get()`` returns its stored
    dict (idempotent, no side effects). ``None`` when it cannot be resolved."""
    if isinstance(update, dict):
        return update
    getter = getattr(update, 'get', None)
    if getter is None:
        return None
    try:
        return getter()
    except Exception:  # noqa: BLE001 - an unresolvable update is simply not checked
        return None


def enforce_process_contracts(composite, process, path, clean_state, update, enforcer):
    """Check one edge's requires (against its input view ``clean_state``) and ensures
    (against the value it returned, ``update``), recording violations on ``enforcer``.
    A no-op when the enforcer is off or the edge has no resolvable contract."""
    if enforcer is None or enforcer.mode == 'off':
        return
    instance = process.get('instance') if isinstance(process, dict) else None
    if instance is None:
        return
    contract = resolve_contract(instance)
    if contract is None:
        return
    try:
        from bigraph_schema.contract_expr import EvalError, evaluate, _flatten_values
    except ImportError as exc:  # pragma: no cover - exercised by the release gap
        raise ImportError(
            f'{ENV_VAR}={enforcer.mode} requires bigraph_schema.contract_expr.evaluate; '
            'upgrade bigraph-schema to a version that provides it.') from exc

    edge = tuple(path) if isinstance(path, (list, tuple)) else (path,)
    global_time = composite.state.get('global_time') if isinstance(composite.state, dict) else None

    def _check(kind, conditions, env):
        for cond in conditions:
            expr = cond.get('expr', '')
            try:
                result = evaluate(expr, env, tol=cond.get('tol', 0.0))
            except EvalError as error:
                enforcer.skipped.append({"edge": list(edge), "kind": kind, "expr": expr,
                                         "time": global_time, "reason": str(error)})
                continue  # visible unknown, not a pass
            enforcer.checked += 1
            ok = all(bool(v) for v in _flatten_values(result))
            if not ok:
                enforcer.record(ContractViolation(edge, kind, expr, dict(env), global_time))

    pre = contract.conditions(kind='pre')
    if pre:
        in_env: dict = {}
        _flatten(('inputs',), clean_state if isinstance(clean_state, dict) else {}, in_env)
        _check('requires', pre, in_env)

    post = contract.conditions(kind='post')
    if post:
        resolved = _resolve_update(update)
        if isinstance(resolved, dict):
            out_env: dict = {}
            _flatten(('outputs',), resolved, out_env)
            _check('ensures', post, out_env)
