# Sang v2 limits and runtime semantics

This note records the exact resource limits and the intentionally conservative
semantic rules for the current v2 implementation. They are implementation
limits, not language stability promises.

## Input limits

The parser applies these limits to each source file, including imports.

- 1 MiB of UTF-8 input bytes
- 16,384 non-trivia tokens in total
- 1,024 non-trivia tokens per top-level declaration
- 256 levels of expression nesting.

Whitespace and comments are trivia and do not count toward the token limit.
They still count toward the byte limit. Both token budgets reserve space for
semicolons the formatter inserts. Split a large function into helpers when
it reaches the declaration limit.

Replacement expressions passed to `v2 patch` are smaller inputs with their own
limits:

- at most 64 KiB;
- at most 1024 non-trivia tokens;
- the same 256-level expression-nesting budget;
- exactly one expression, with no trailing tokens.

The replacement byte limit is checked first. After lexing, the non-trivia token
count is checked before the parser constructs parse events. In particular, a
large flat replacement such as a 30,000-term sum is rejected immediately rather
than building parser events or starting candidate CST construction.

## Expression depth semantics

The nesting limit is a parser recursion budget. It is not a guarantee about the
shape of the resulting AST, and it is not a measurement of native stack bytes.

The outermost expression does not consume a nesting level. Each recursive
descent into a nested expression or unary operand consumes one level. The
boundary examples are normative:

- 256 nested parentheses around a literal are accepted;
- 257 nested parentheses around a literal are rejected;
- 256 unary minus operators before a literal are accepted;
- 257 unary minus operators before a literal are rejected;
- mixed parenthesis/unary nesting consumes the sum of those constructs on the
  deepest active parse chain, so 128 `(-` parentheses/unary pairs are at the
  limit and 129 pairs are over it.

Call arguments, index operands, `if` conditions and branch expressions, binary
right-hand sides, and other recursive-descent positions also consume active
parser depth. Parsing is bounded at the first construct over the budget and
fails with `expression nesting exceeds 256 levels`. Precedence-climbing parses
flat binary operator chains iteratively at the outer level, so a long
same-precedence chain does not consume one additional active nesting level per
term. It is still bounded by the token limit. This means the exact limit is
operational parser recursion depth rather than a compositional AST-depth measure.

## Recursion budget

Generated functions carry a hidden integer fuel value. Execution starts with
`CALL_STACK_BUDGET_BYTES`, currently 2 MiB (`2 * 1024 * 1024`).

In the Cranelift backend, the JIT computes an estimated frame cost as:

```text
256 + 8 * (MIR value count + MIR local count + maximum outgoing call argument count + 1)
```

The maximum outgoing call argument count includes the hidden fuel argument. The
C backend uses an analogous estimate computed from typed HIR expression and
statement structure rather than MIR. In both backends, every function prologue
compares the remaining fuel with this estimated cost. If insufficient fuel
remains, execution prints `sang runtime error: maximum call depth exceeded` and
exits with status 1. Otherwise the estimated cost is subtracted and the
remainder is passed to direct callees.

This is an estimated frame budget, not a guarantee or precise measurement of
actual machine stack consumption. Compiler prologues, ABI-mandated spills,
register allocation, inlining, host stack size, and future code-generation
changes are outside the estimate. The budget is a conservative recursion guard
intended to turn unbounded logical recursion into a diagnostic before a native
stack overflow.

## Arithmetic runtime checks and wrapping

Signed division and signed remainder use checked lowering:

- a zero right operand is a runtime `division by zero` diagnostic;
- `i64::MIN` divided by `-1` is a runtime `integer division overflow`
  diagnostic;
- `i64::MIN` remainder `-1` is also rejected as `integer division overflow`.

The last rule is deliberate even though the mathematical remainder is zero:
the backing hardware division operation can trap for the overflowing quotient,
so v2 rejects the operand pair before executing it. Addition, subtraction,
multiplication, and negation wrap in signed 64-bit two's-complement arithmetic.
The C backend implements those operations through unsigned arithmetic before
converting back to `int64_t`, so the rule does not depend on undefined signed
overflow in C.

## Loops and mutable scalars

`for i in start..end` evaluates `start` and `end` once, in that order, before
entering the loop. The range is signed and half-open: the body runs while
`i < end`. If the initial comparison is false, the body runs zero times. The
increment cannot wrap for a valid half-open `i64` iteration because the greatest
executed value is `end - 1` and `end <= i64::MAX`.

The loop variable is immutable inside the body. Mutable scalar bindings declared
with `mut` can be reassigned. Assignment is a statement; there is no assignment
expression. Expressions may also be evaluated as statements and discarded when
separated by a semicolon or newline. An `if` remains an expression, so an `if`
whose branches only perform assignments has the internal unit type; it is valid
in discarded statement position but cannot be bound, returned, or used as an
operand. `while` tests its condition before every trip. `break` exits the innermost
loop. `continue` starts its next iteration, advancing the index in a `for` loop.
Neither statement can cross a `handle` boundary or appear in a handler arm.

## Active scopes and shadowing

Function parameters, `let`/`mut` bindings, and loop variables occupy lexically
nested scopes. A scope is active only while its block is being analyzed. Lookup
searches active scopes from innermost to outermost, but binding a name is
rejected if that name exists in any active scope. Consequently:

- a binding cannot duplicate another binding in the same block;
- a binding in a nested block cannot shadow a binding from an enclosing block;
- a binding cannot shadow a function parameter or loop variable;
- sibling or other non-overlapping scopes may reuse the same name after the
  earlier scope has ended.

The builtin names `buffer`, `len`, and `arg` cannot be redeclared as functions
or bindings. These rules are stricter than conventional shadowing and are part
of the current implementation surface.

## Buffer ownership, slices, and cleanup

`buffer(length, fill)` creates a buffer owner and must directly
initialize a `let` or `mut` binding. Negative lengths and allocation-size
overflow are runtime `invalid buffer size` diagnostics. Allocation failure is a
runtime `buffer allocation failed` diagnostic. Storage is zero-initialized and
then filled when `fill` is nonzero.

A mutable owner can grow through `push`, which may reallocate storage.
`pop` and `clear` shrink the logical length. Capacity never grants access
to removed elements. A bounds proof must remain valid at the access, including
after any intervening length changes. Unproven accesses keep runtime checks.

The owner restrictions are deliberate:

- an owned buffer cannot be copied or moved into another binding;
- an owned buffer binding cannot be replaced by reassignment;
- buffers cannot be returned or produced by `if` branches;
- indexed writes require the owning binding to be declared `mut`;
- read-only slice parameters use the `[i64]` type and cannot be written;
- slices cannot be returned.

Passing an owner to a `[i64]` parameter borrows the whole allocation only for
that call. Since buffers cannot escape through returns, owners, views, and
cleanup form a tree. Generated code emits one free at the end of the owning
lexical scope on normal execution. Runtime errors terminate the process, so
cleanup after a fatal error is intentionally left to the operating system.

Before the Cranelift backend compiles a function, MIR validation checks the
ownership discipline across the control-flow graph. The verified properties are
that every owning SSA definition dominates its uses and every dynamic use is
reached only after the corresponding allocation. Reads, writes, length queries,
and call borrows require a live owner; a free requires a live owner rather than
a borrowed slice or an already freed or moved owner; and all allocations have
been freed or transferred exactly once on every normal return path. Joins and
loop backedges must merge compatible ownership states. Runtime-error exits are
exempt from cleanup because they
terminate the process, but operations before such an exit are still checked.
Slices are non-owning views; the analysis does not prove index bounds,
allocation success, or integer-runtime behavior, which remain dynamic checks.

The verifier analyzes the MIR consumed by `v2 run`, `v2 check`, and `v2 build`.
Both backends lower that same MIR through one Cranelift lowering, so the
instruction-level ownership proof applies unchanged to native builds. Source
analysis constructs and validates MIR before either backend is invoked.

Indexes are signed. Negative indexes and indexes greater than or equal to the
buffer length are runtime `index out of bounds` diagnostics. `len` works for
owners and read-only slices. There is currently no sub-slice operation and no
way to slice arbitrary start/end positions.

## Runtime program input

`arg(index)` reads a signed decimal integer from process arguments. Index 0 is
the first argument after the executable name. In JIT mode, arguments after the
`--` separator in `sangc v2 run FILE -- ARGS...` occupy the same positions.
Argument strings may contain one leading `+` or `-` followed by at least one
ASCII digit; no whitespace or other characters are accepted. Values outside the
`i64` range are invalid. Errors are:

- `invalid argument index` for a negative index;
- `missing integer argument N` when position `N` is absent;
- `invalid integer argument N` for malformed or out-of-range text.

## Native builds and output paths

`v2 build FILE -o OUTPUT` lowers MIR to Cranelift IR and emits an ELF or COFF
object. Sang links it in process with the embedded freestanding runtime.
Building a Sang program requires no external compiler or linker.

An output name ending in `.exe` selects a standalone Windows x64 console PE.
Other names select a standalone x86-64 Linux ELF. Use `--target windows-x86_64`
or `--target linux-x86_64` to override the filename.

Before compiling, the CLI resolves the source and output paths and rejects an
output that would overwrite the source. It does not make the output write
crash-atomic and does not protect unrelated existing output files. A missing
output directory or link failure is reported as a build error.
