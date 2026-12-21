# Control Flow

This guide covers the control‑flow primitives in TileLang and how they lower to
efficient GPU code. You will use these to structure loops, handle boundaries,
and express pipelined compute.

## Overview

- Conditionals: `if` / `elif` / `else`, ternary (`x if c else y`)
- Loops: `T.serial`, `T.unroll`, `T.Parallel`, `T.Pipelined`
- While loops: `while` with a TIR condition
- Flow control: Python `break` / `continue`
- Safety: automatic OOB guards via the LegalizeSafeMemoryAccess pass

The examples assume `import tilelang.language as T`.

## Conditionals

Standard Python `if`/`elif`/`else` is supported inside `@T.prim_func` kernels.
Conditions should be TIR expressions (e.g., `i < N`). Python plain booleans are
treated as compile‑time constants and will be folded.

```python
for i in T.serial(N):
    if i < N:  # TIR condition
        C[i] = A[i] + B[i]
    else:
        pass

# Ternary
x = A[i] if i < N else 0
```

Short‑circuit boolean ops are supported. For multi‑dimensional bounds, use
`T.any_of` / `T.all_of` for clarity:

```python
if T.all_of(i < M, j < N):
    C[i, j] = A[i, j] + B[i, j]
```

Boundary handling note
- The LegalizeSafeMemoryAccess pass automatically inserts guards when an access
  may be out‑of‑bounds, and elides them when proven safe. You can often omit
  explicit `if` checks for simple edge handling, but keep them when you need
  custom logic or clarity.

## Loops

### Serial

`T.serial` creates a plain for‑loop. Common forms:

```python
for i in T.serial(N):
    ...  # 0..N-1

for i in T.serial(0, N, 2):
    ...  # 0, 2, 4, ...
```

### Unroll

`T.unroll` requests loop unrolling for small trip counts.

```python
for k in T.unroll(K_TILE):
    acc += a[k] * b[k]
```

Advanced: TileLang forwards unroll hints to TIR; factor/explicit knobs are
available for expert tuning.

### Parallel (elementwise)

`T.Parallel(ext0, ext1, ...)` builds nested loops that map well to elementwise
operations. The body receives all indices in one `for` header:

```python
for i, j in T.Parallel(M, N):
    C[i, j] = A[i, j] + B[i, j]
```

Optional hints:
- `coalesced_width=` controls memory coalescing width (used for vectorization checks).
- `loop_layout=` accepts a `T.Fragment` to annotate the layout of the entire
  nested parallel loop. The annotation is attached to the outermost loop only
  and must have `InputDim == number of nested parallel extents`.

#### Lane-private values on Ascend PTO

With `import tilelang.ascend.language as T`, a local written by a
`T.Parallel` loop inside `T.SimdVF` holds one value per lane. Each active
lane keeps its most recent assignment across chunks and subsequent loops
in the same VF. For example, the following code retains the last positive
input for each lane. The UB input `a` needs 128 readable elements because
the last vector load reads a full chunk. The UB output `b` needs 64 elements.

```python
with T.SimdVF(lanes=64):
    x = T.alloc_var("float32", init=2.0)
    for i in T.Parallel(100):
        if a[i] > 0:
            x = a[i]
    for j in T.Parallel(64):
        b[j] = x
```

Lane 0 sees `a[0]` and `a[64]`. If both are nonpositive, it keeps 2.
Lane 40 sees only `a[40]`. Each loop uses its own lane layout, so a
change of layout does not transpose the saved values.

- A promoted `T.alloc_var` starts at zero once per VF. An explicit `init`
  runs wherever the declaration executes. Use `init=0` inside the loop to
  reset active lanes on each chunk.
- A single-slot `T.alloc_local((1,), dtype)` has no default value. Assign
  `tmp[0]` on every lane that will read it. Only index zero is supported.
- Declare writable state inside the VF. A local allocated outside the VF
  is read-only throughout the VF, including between loops. Read lane-private
  values inside a parallel loop, including when computing a condition.
- Use `old = tmp[0]` or `old = x` to save the value before an update. This
  binding keeps its value even with `tl.force_let_inline=True`. A later
  direct read sees the updated value.
- Outside the parallel loops, a VF can initialize a local from a UB value
  of the same type and branch on an integer condition. Runtime scalar
  floating-point arithmetic, comparisons, classification predicates such
  as `T.isnan` and `T.isfinite`, and conversions involving floating-point
  types are unsupported there. This includes conditions and loop bounds.
  Compute such predicates outside the VF and pass in an integer flag.
- To initialize or update a lane-private local, assign a floating-point
  `T.if_then_else` directly to it. For example, use
  `x = T.alloc_var("float32", init=T.if_then_else(flag[0] > 0, a[0], 1.0))`
  when a subsequent `T.Parallel` writes `x`. Each branch broadcasts only
  its selected value. The arms may contain constants, saved values, UB
  loads or nested choices. Saving an arm before the call is supported.
  Saving the entire result in a scalar binding or a local that stays
  scalar requires an unsupported floating-point scalar selection. The
  same restriction applies to a runtime scalar floating-point `T.Select`.
  A statement `if` also needs a lane-private destination when the
  floating-point value is read after the branches merge.
- A bit reinterpretation keeps the original encoding. For example,
  `T.reinterpret("float32", a[1] + a[2])` with an int32 input broadcasts
  the integer sum before reinterpreting the vector. The same approach
  preserves the sign of BF16 zero in either arm of a conditional initializer.
  To check signed zeros or NaN payloads, compare the output as integers
  of the same width.
- For FP8, `T.Select` between two vectors preserves the selected bytes.
  Folded FP8 literals use an FP32 broadcast followed by a vector cast.
  Runtime FP8 scalar broadcasts and implicit zero initialization of a
  lane-private FP8 `T.alloc_var` remain unsupported.
- Exporting a value overwritten on every iteration of a runtime loop can
  require backend support tracked in [PTOAS #1862](https://github.com/hw-native-sys/PTOAS/issues/1862).

### Pipelined (software pipelining)

`T.Pipelined(iters, num_stages=...)` overlaps producer/consumer stages (e.g.,
Global→Shared copies with compute). This is the backbone of GEMM/attention
pipelines.

```python
for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
    T.copy(A[by * BM, ko * BK], A_s)  # stage: copy A tile
    T.copy(B[ko * BK, bx * BN], B_s)  # stage: copy B tile
    T.gemm(A_s, B_s, C_f)  # stage: compute
```

For manual `stage` / `order` annotations and the rule that scalar `Bind`
statements do not consume annotation slots, see
[Software Pipeline Annotations](software_pipeline.md).

### Persistent (advanced)

`T.Persistent(domain, wave_size, index, group_size=...)` exposes persistent
thread‑block style looping. It is an advanced construct that TileLang lowers in
later passes and is typically used by specialized templates.

## While Loops

`while` is supported when the condition is a TIR expression. Avoid infinite
loops; TileLang will error if it detects a constant‑true condition.

```python
i = 0
while i < N:
    ...
    if done:
        break
    i += 1
```

## Break and Continue

Use Python `break`/`continue` to exit or skip within `T.serial`/`T.unroll`/
`T.Parallel`/`while` loops. Keep the body clean after a `break`/`continue` for
readability; the compiler will ignore the dead path.

## Putting It Together: Residual Tile Handling

Below is a typical edge pattern for a 2D kernel. With LegalizeSafeMemoryAccess,
the explicit guard can be omitted when you don’t need a custom edge path.

```python
for i, j in T.Parallel(M, N):
    gi = by * BM + i
    gj = bx * BN + j
    if T.all_of(gi < M, gj < N):  # optional in many cases
        C[gi, gj] = A[gi, gj] + B[gi, gj]
```

## Debugging Conditions

Use `T.print` to inspect values under predicates. For buffers, TileLang prints
from a single thread to avoid duplicate outputs.

```python
if i == 0:
    T.print(C, msg="C tile:")
```
