# Port merge semantics and the Process output contract

A `Process.update()` returns a dict of outputs that the engine **merges into the shared
stores**. How a value is merged is **type-directed**, and getting it wrong does not raise —
it returns a plausible-looking wrong number. This page defines the merge model and the
**contract policy** every Process must follow for its output ports.

## The merge model: additive by default, overwrite on request

When two writes land on the same store (across steps, or across processes in one step), the
engine combines them according to the port's **type**:

- A **plain numeric** leaf — `float`, `integer`, `map[float]`, `array[(n),float]`, … —
  merges **additively**: the writes are **summed**. This is correct for a **flux / delta** —
  a *rate of change* or a *contribution* that is meant to accumulate, e.g. operator-split
  arms each emitting their own `Δspecies` that sum under reconcile.
- An **`overwrite[...]`** leaf merges **last-write-wins**: the newest write **replaces** the
  store. This is correct for **absolute state** — a *current value* that already reflects the
  whole history, e.g. a species concentration, a biomass, a scalar observable, the current
  simulation time.

**The default is additive.** An absolute output wired through a plain (additive) port is
therefore *accumulated*, not *replaced*.

## The pitfall: absolute state through an additive port diverges ∝ steps

A continuous-state output that should be *replaced* each step is instead *summed* each step,
so the error grows with the number of steps — the opposite of a discretization error, and it
is **silent** (no exception, just a wrong number).

Minimal worked example — a stateful decay Process whose exact final value after a 24 h
horizon is `10·e^(-0.1·24) = 0.9072`, regardless of how the horizon is split:

```python
class Decay(Process):
    config_schema = {'rate': 'float', 'x0': 'float', 'port': 'string'}
    def __init__(self, config, core):
        super().__init__(config, core); self._x = float(self.config['x0'])
    def outputs(self):
        return {'x': self.config['port']}          # 'float' vs 'overwrite[float]'
    def update(self, state, interval):
        self._x *= math.exp(-self.config['rate'] * interval)
        return {'x': self._x}                       # an ABSOLUTE value
```

| output port type | 1 step | 6 steps | 24 steps | 96 steps |
|---|---|---|---|---|
| `float` / `map[float]` (additive) | 10.91 | 28.49 | 96.46 | 369.19 |
| `overwrite[float]` / `overwrite[map[float]]` | **0.9072** | **0.9072** | **0.9072** | **0.9072** |

The additive column is `≈ exact × step_count` — each step **adds** the whole absolute value.
The `overwrite` column is exact at every step count. `overwrite[map[float]]` and
`overwrite[array[(n),float]]` behave identically to the scalar: the wrapper applies to the
leaf values.

This bites hardest when **reusing a continuous solver** (an ODE / SBML / RoadRunner engine)
inside a multi-step `Composite`: the engine is exact standalone, but if its *state* outputs
are not `overwrite`, stepping it one interval at a time accumulates into a large, plausible,
wrong trajectory.

## The contract policy (required for every Process)

Merge semantics are not an implementation detail — they are part of the Process's **public
contract**. Every Process MUST, in its structured contract (`bigraph_schema.contract.ProcessContract`):

1. **Classify each output port** as **ABSOLUTE** (current value → `overwrite[...]`) or
   **FLUX/DELTA** (a contribution meant to sum → plain additive type), and
2. **State why** in the port's contract description, especially where the choice is
   mode-dependent.

Rules of thumb:

- A quantity you could read off the system *right now* (a concentration, a count, a biomass,
  a position, the current time, a derived scalar observable) is **absolute → `overwrite[...]`**.
- A quantity that only makes sense as a *per-step contribution summed with others* (an
  operator-split arm's `Δspecies`, an additive source term) is a **flux → plain additive type**.
- When a port's semantics depend on config (e.g. a solver that emits absolute state in
  single-process mode but additive deltas in a coupled operator-split mode), the contract
  must say so **per mode**.

### Contract example (mode-dependent, from a reused ODE engine)

```python
contract = _contract(
    # ...
    ports={
        "species": "post-step floating-species state (ABSOLUTE → overwrite[...]; "
                   "an ADDITIVE delta in coupled_species / operator-split mode)",
        "rates":   "current reaction rates (ABSOLUTE → overwrite)",
        "time":    "current simulation time (ABSOLUTE → overwrite)",
    },
)

def outputs(self):
    coupled = self.config.get('coupled_species')
    return {
        'species': 'map[float]' if coupled else 'overwrite[map[float]]',  # flux vs absolute
        'rates':   'overwrite[map[float]]',
        'time':    'overwrite[float]',
    }
```

### Author & reviewer checklist

- [ ] Every output port is classified absolute vs flux in the contract.
- [ ] Every **absolute** output port type is wrapped in `overwrite[...]`.
- [ ] Plain additive output types are only used for quantities meant to **sum**.
- [ ] Mode-dependent merge semantics are documented per mode.
- [ ] A continuous-solver Process has `overwrite` on all of its **state** outputs, verified
      by stepping the same horizon at ≥2 step counts and checking the result is invariant
      (see the table above).

A Process whose contract does not classify its outputs' merge semantics is **incomplete**:
the silent-accumulation failure above is exactly what the classification exists to prevent.
