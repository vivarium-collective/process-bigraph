# Native process-bigraph runtime -- ABI preview v1

The process-bigraph is the model; the native execution plan is a compiled,
platform-specific realization. Python is a frontend, not a required scheduler.
This directory implements a Linux C ABI and a C++ execution host. It is an
opt-in preview of a stable interface, not a claim of production ABI stability.

## ABI

A library exports one symbol, `viva_get_module_v1`, returning a table with
`abi_version=1` and `struct_size`. The table provides create, advance, read, bind,
close. The state is opaque and allocated/freed by the provider (never by the
host). Errors are explicit status codes and caller-owned strings; exceptions
must not cross C. A successful advance moves exactly from the begin tick to the
end tick. Integer ticks are interpreted by the plan's physical time base.

A read yields a borrowed immutable CPU buffer: dtype (i64/f64), rank (0 =
scalar), shape, byte length, generation. Contiguous row-major only in this
pilot. The producer owns memory through the next advance/close. Bind must
consume or copy synchronously; it must not retain borrowed views. Host validates
shape, size, dtype and generation on wires. Large simulator-internal state
should stay resident. Only selected observable ports cross module boundaries.

## Executable subset and semantics

The plan is compiled from checked native store and edge faces by viva-compiler.
The initial target is a fixed common barrier, one writer per absolute store,
processes followed by acyclic Steps. At each barrier previous views are bound
before processes advance; current views feed steps in topological order. The
compiler currently rejects processes with inputs (initial snapshot semantics
not yet defined), external stores and mixed timesteps. Each Step runs once per
barrier, not on arbitrary triggers. Numeric clocks are integer native ticks.
Scalar observations stream to CSV. The host is not a second model language.

The Python target and the native target must have the same observable face,
but the solver may retain internal native state. The manifest/receipt pins
binary, config, assets, native realization and host; runs are marked completed
or failed. Only trusted installed libraries and prepared configs are supported.
This is not a security sandbox.

## Stabilization roadmap

1. Make binary ABI conformance a CI matrix (C, Rust, C++, platforms; older
   modules against newer hosts); ABI evolution is append-only per version;
   use a new entry-point version for incompatible changes.
2. Promote typed model-port metadata and native handler manifest (units, shape,
   update semantics, owner, capabilities, event behavior) to the shared core.
3. Define begin/checkpoint/restore/commit/rollback and cancellation. Require
   restart parity and deterministic seed semantics. Handle unrecoverable native
   failures through worker isolation.
4. Add multi-rate DEVS scheduling, graph rewrites at safe barriers, reductions,
   delayed feedback, multithreaded execution, explicit communication adapters.
5. Support borrowed reference-counted host/device buffers and ownership transfer
   with fence semantics; no obligatory array-to-list conversion; native emitters.
6. Integrate registry/package installation, distributed backends and workbench
   run plans without introducing framework-specific simulator callbacks.

No need to port all simulators: implement a thin adapter for each, preserving
existing Process/Step providers as fallbacks under the same composition contract.

## Feedback extension (preview)

Previous-barrier process input wires require explicit, typed generation-zero
store snapshots. All prior outputs are copied into a frozen barrier snapshot
before any bind (including binds that mutate producer-visible memory).
Processes advance after every prior input is bound; current Step edges follow
the verified acyclic order. Optional final binary snapshots have declared
shape and dtype; the execution receipt records their hashes and byte lengths.
No Python callback occurs inside the C++ host. The Python ABI bridge preserves
the same borrowed-buffer rules for use by Composite or reference tests.
External/unwritten inputs, multiple writers, mixed clocks, dynamic topology,
arbitrary reducers and native checkpoint/restart remain unsupported.

## Binary initialization and copy policy

A reusable compiler template binds required generation-zero ports to immutable,
content-addressed little-endian i64/f64 assets. The Python launcher validates
size, exact SHA-256 and finite float values; the host validates size, type,
shape and float values. Like provider configurations, assets are trusted and
must not be concurrently modified between validation and launch. The plan
contains paths and digests rather than nested JSON numeric lists.

`transfer freeze` preserves the old policy. `transfer borrow-safe` only
copies previous outputs of producers that themselves receive a prior-phase
bind; all such values are frozen before *any* bind. A distinct producer that
receives no previous-phase bind can be borrowed until synchronous bind
returns. This assumes isolated module instances (no cross-instance mutation);
consumer copying remains legal and is not counted as eliminated. ABI v1 and
its lifetime rules are unchanged. Receipts report host frozen bytes, previous
borrowed bytes, and the volume of prior/current bound input; these are not
GPU/DMA or end-to-end zero-copy claims.
