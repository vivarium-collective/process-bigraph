# Debugging a composite

Three opt-in tools help when a simulation runs but gives the wrong answer, or
runs slowly. All are off by default and cost nothing when off.

| Question | Tool | How to turn it on |
| --- | --- | --- |
| Is a process returning a malformed update? | `check_updates` | Composite config `check_updates: raise` or `record` |
| Does the wiring change what an update means? | `check_wires` | Composite config `check_wires: raise` or `record` |
| Which process is slow? | `timing_summary()` | `PROCESS_BIGRAPH_PROFILE_PROCESSES=1`, or `composite._profile_per_process = True` |

## Checking process updates (`check_updates`)

Every update a Process or Step returns is checked before it is applied to
the state. Three problems are reported:

- **`undeclared_port`**: the update writes a port that is not in `outputs()`.
  Without the check the value is silently dropped, so a misspelled port name
  looks like a process that never changes anything.
- **`non_finite`**: a NaN or infinite number appears anywhere in the update,
  including inside numpy arrays. Without the check NaN spreads through every
  downstream store with no error.
- **`type_mismatch`**: the value is the wrong kind of thing for the port (for
  example a string sent to a `float` port, or `2.5` sent to an `integer`
  port). Without the check the failure surfaces later as an unrelated
  exception that does not name the responsible process, or the store quietly
  ends up holding the wrong type.

  An update is a change rather than a new state, so this check accepts what
  `apply` accepts: any Python or numpy number (`2`, `np.float32`, `np.int64`)
  for a float port, any integer type for an integer port, a numpy array for a
  list port, sparse `[(index, delta), ...]` updates for an array port, and
  partial dicts for struct-like ports. Bounded types such as `range[0,1]` and
  `nonnegative` are not bounds-checked here, since a negative change to a
  non-negative store is normal.

```python
sim = Composite({'state': doc, 'check_updates': 'raise'}, core=core)
sim.run(10.0)
# UpdateViolation: Decay at 'decay' returned a bad update:
#   [undeclared_port] wrote to port 'conc', which is not declared in outputs()
#   (declared: concentration); the value would be dropped
```

`raise` stops at the first bad update. `record` keeps running and collects
every problem in `sim.update_violations` (capped at 10,000 entries; extra ones
are counted in `sim.update_violations_dropped`), and emits an
`update.violation` event when an event sink is configured:

```python
sim = Composite({'state': doc, 'check_updates': 'record'}, core=core)
sim.run(10.0)
for v in sim.update_violations:
    print(v['global_time'], '/'.join(map(str, v['path'])), v['violations'])
```

To turn checking on for every composite built from one core, set
`core.check_updates = 'record'` (or `'raise'`).

Structural updates such as `{'_add': ...}` or `{'_remove': ...}` are not
type-checked, because they are instructions to the type rather than values of
it; they are still scanned for NaN and infinity. In `record` mode a
type-mismatched value is still applied afterwards, so it may also raise from
`apply`; the violation is recorded first, so `sim.update_violations` names the
process responsible.

## Checking the wiring (`check_wires`)

A plain port is summed into its store and an `overwrite[...]` port replaces it
(see [port merge semantics](concepts/port-merge-contracts.md)). A store has one
type, shared by every port wired to it, so a single `overwrite[...]` port, even
one that only reads the store, makes the store replace *every* update. A process
that returns a change through a plain `float` port then has that change written
over the store, and nothing raises:

```python
# 'growth' returns +1.0 through a 'float' port wired to 'mass', which starts at 100.
# 'monitor' only reads 'mass', but declares it as 'overwrite[float]'.
sim = Composite({'state': doc}, core=core)
sim.run(3.0)
sim.state['mass']      # 1.0, not 103.0
```

With `check_wires` on, the wiring is checked once while the composite is built,
before anything runs:

```python
Composite({'state': doc, 'check_wires': 'raise'}, core=core)
# WireSemanticsError: wiring changes what these updates mean:
#   Growth at 'growth': output 'amount' declares updates that are added, but
#   store 'mass' replaces its value with each update (declared by 'monitor'
#   input 'level')
```

To fix it, declare the reading port with the plain type, or, if the output really
is the current value and not a change, declare the output as `overwrite[...]`.

`record` builds the composite anyway, lists the problems in `sim.wire_shifts`, and
emits a `wire.shift` event for each when an event sink is configured. To turn the
check on for every composite built from one core, set `core.check_wires`.

Processes added later by a structural update are not checked automatically. Call
`process_bigraph.wire_check.find_wire_shifts(sim)` to check a composite at any
time.

## Finding slow processes (`timing_summary`)

`Composite.timing_summary()` splits the last `run()` into time spent inside
process `invoke()` calls versus framework overhead. Per-process times are
collected when per-process profiling is on:

```python
sim._profile_per_process = True      # or PROCESS_BIGRAPH_PROFILE_PROCESSES=1
sim.run(10.0)
print(sim.timing_summary().format())
```
