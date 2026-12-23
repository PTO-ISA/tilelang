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

The loop length counts logical iterations. With 64 lanes and an unconditional
`x = a[i]`, `T.Parallel(80)` updates the first 16 lanes twice and the
remaining 48 once. The next loop reads `a[64:80]` followed by `a[16:64]`.
With `T.Parallel(128)`, every lane is updated twice and the next loop
reads `a[64:128]`.

- A promoted `T.alloc_var` starts at zero once per VF. An explicit `init`
  runs wherever the declaration executes. Use `init=0` inside the loop to
  reset active lanes on each chunk.
- A single-slot `T.alloc_local((1,), dtype)` has no default value. Assign
  `tmp[0]` on every lane that will read it. Only index zero is supported.
- Declare writable state inside the VF. A local allocated outside the VF
  is read-only throughout the VF, including through views, between loops
  and in a VF with no parallel loops.
- Declare a shared name before the loops that use it. A name declared
  inside a loop goes out of scope when the loop ends. A buffer saved in
  an enclosing Python list can still be used in the same VF. It cannot
  escape to another VF.
- An `if` enclosing a parallel loop needs a condition shared by all lanes.
  Test lane-private values inside the loop, even if the test uses a saved
  binding.
- Use `old = tmp[0]` or `old = x` to save the value before an update. This
  binding keeps its value even with `tl.force_let_inline=True`. A later
  direct read sees the updated value.
- A VF-owned local that no parallel loop writes stays scalar. Serial code
  can update it between loops. An integer slot can also provide the row
  of a contiguous UB load. In the example below, all lanes read the same
  row number, which changes once between the two loops.

  ```python
  with T.SimdVF(lanes=128):
      row = T.alloc_var("int32", init=0)
      for i in T.Parallel(128):
          y[i] = x[row, i]
      row += 1
      for j in T.Parallel(128):
          y[128 + j] = x[row, j]
  ```

- Writing a VF-owned local in any automatic loop, even `T.Parallel(1)`,
  makes it lane-private throughout that VF. It cannot serve as a scalar
  address or loop bound.
- Between loops, supported floating-point arithmetic, comparisons,
  `T.Select` and numeric casts use one-lane VMI instructions. A saved
  one-lane result can initialize a private slot via a grouped broadcast.
  It cannot be assigned to a scalar slot or used as a scalar address.
  For an integer address, store the result to UB and reload the same type.
  Classification calls such as `T.isnan` and `T.isfinite` are unsupported.
- A floating-point comparison produces a one-lane mask. It can guard a
  private update or a parallel loop. Inactive lanes retain their values.
  A scalar slot cannot be updated under this mask. With an integer guard,
  reading a scalar floating-point slot after conditional writes can require
  a scalar float select, including on the next serial iteration. Assign
  unconditionally before reading or use a lane-private destination.
- Use a scalar Boolean condition with `T.if_then_else` for lazy evaluation.
  In `x = T.alloc_var("float32", init=T.if_then_else(flag[0] > 0, a[0], 1.0))`,
  where `flag` holds integers and a parallel loop writes `x`, each branch
  broadcasts only its selected value. A previously bound arm keeps the
  value read at its binding. Saving the whole choice with `T.bind` gives a
  one-lane result. Use `T.Select` with a mask only when both arms are safe
  to evaluate.
- A bit reinterpretation keeps the original encoding. For example,
  `T.reinterpret("float32", a[1] + a[2])` with an int32 input broadcasts
  the integer sum before reinterpreting the vector. The same approach
  preserves the sign of BF16 zero in either arm of a conditional initializer
  and the original bits through consecutive FP16 and BF16 views.
  To check signed zeros or NaN payloads, compare the output as integers
  of the same width.
- For FP8, `T.Select` between two vectors preserves the selected bytes.
  Folded FP8 literals use an FP32 broadcast followed by a vector cast.
  Runtime FP8 scalar broadcasts and implicit zero initialization of a
  lane-private FP8 `T.alloc_var` remain unsupported.
- A serial loop that runs zero times preserves the incoming value. If it
  runs, the next read sees the last effective write. Reading a value that
  the loop overwrites unconditionally, including the 128-iteration case
  above, requires PTODSL support for [PTOAS #1862](https://github.com/hw-native-sys/PTOAS/issues/1862)
  as implemented in [PTOAS !648](https://gitcode.com/cann/pto-as/merge_requests/648).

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
