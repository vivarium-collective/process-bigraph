# Coupling guarantee surface — design

**Status:** built. Pairs with the coupling-contract design in bigraph-schema
(`bigraph-schema/docs/superpowers/specs/2026-12-27-coupling-contract-design.md`),
which covers the detection kernel and Phases 1–3 (update-mode and units axes).
See also `docs/concepts/port-merge-contracts.md` for the underlying merge rules.

## Intent and the why

The coupling axis so far is *negative*: `find_wire_shifts` reports the stores
whose updates a wiring would silently apply differently (the #319 hazard), and
`audit_composite` folds those shifts into `CompositeContract.obligations`. A
composite's contract therefore says which stores *mis*-couple, but says nothing
positive — there is no place a consumer can read "this store's coupling is
resolved and safe." Trust and MCP surfaces want that positive fact: a guarantee
to assert, not just an obligation to discharge.

This adds the **positive per-store guarantee**: the complement of the shift
obligations.

## Goals

- Report, per shared store, that its coupling is resolved: it has at least one
  producer and no wired output shifts how its updates apply.
- Carry the store's resolved update-mode and units (dimension), so a consumer
  reads *how* it couples, not merely *that* it does.
- Surface it on `CompositeContract`, as plain serializable data a trust/MCP
  reporter can consume.

## Non-goals / anti-goals

- **No trust-lattice propagation.** Each fact is tagged `trust='structural'`
  (the type is the evidence) as the hook a future lattice reads, but computing
  how a composite's trust floor moves is the separate Rust-for-proof program.
- **No MCP/workbench wiring.** Those consumers live in other repos; this slice
  only provides the field and keeps it serializable.
- **No new detection.** The guarantee is the exact complement of the existing
  shift detection — it introduces no second notion of "safe."

## Approaches considered

1. **A `coupling` field on `CompositeContract` (chosen).** The guarantee is a
   *derived* contract fact, so it belongs beside `requires`/`ensures`/
   `obligations`. Self-contained in process-bigraph; no bigraph-schema change,
   so no release.
2. Ride it on bigraph-schema's `WiringReport.stores` (per-store outcomes).
   Rejected for this slice: `WiringReport` is the raw audit, not the derived
   contract, and it would force a bigraph-schema change + release for a fact
   that is purely the complement of a process-bigraph detector.

## How it is built

- `process_bigraph.wire_check.ResolvedCoupling` — a frozen dataclass:
  `store`, `update_mode`, `dimension`, `producers: int`, `trust='structural'`.
- `find_resolved_couplings(composite) -> List[ResolvedCoupling]` — mirrors
  `find_wire_shifts`'s walk over wired outputs. Groups producers by store; a
  store that yields *any* `iter_shifts` leaf (or cannot be read) is excluded;
  every remaining store with ≥1 producer is emitted with its `coupling_of`
  update-mode and units. Returns `[]` when the coupling kernel is absent (an
  older bigraph-schema), the same release-gap fallback the detector uses.
- `CompositeContract.coupling: tuple` — populated by
  `derive_composite_contract` from `find_resolved_couplings`.

## Soundness

Resolved ⟺ the store has a producer **and** no detected shift lies on its
root-to-leaf line. The exclusion is driven by `find_wire_shifts`'s own output,
keyed at the **nested-leaf granularity** it uses (`store + inner`): a producer
store is withheld if any hazard path is a prefix of it or it is a prefix of any
hazard path. This is the subtle part. `find_wire_shifts` records a hazard at the
nested leaf (`('y','a')`), not at the wired root (`('y',)`). A naive complement
that excluded only the wired root would let a composite where one producer writes
a whole container that shifts at `('y','a')` and a second writes that leaf
directly report `('y','a')` as *both* an obligation and a guarantee — the two
surfaces colliding on one path. Keying the exclusion at the hazard's own
granularity (a prefix match either way) makes the surfaces genuinely disjoint:
the guarantee can never claim a store that in fact mis-couples, nor a container
of one. Over-exclusion is safe — an unreadable store is withheld, not asserted.

(This was the one defect a fresh adversarial review found and it is fixed here;
`tests/test_coupling_guarantee.py::test_mixed_granularity_shift_is_not_also_guaranteed`
pins the container-vs-leaf case.)

## What's left to the builder

Nothing structural. The MCP/trust consumers that read `CompositeContract.coupling`
are future work in their own repos.
