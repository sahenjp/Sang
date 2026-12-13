# Sang v2 limits and runtime semantics

This note records the exact resource limits and the intentionally conservative
semantic rules for the current v2 implementation. They are implementation
limits, not language stability promises.

## Input limits

Whole-program parsing accepts at most:

- 1 MiB of UTF-8 input bytes;
- 1024 non-trivia tokens;
- 256 levels of expression nesting.

Whitespace and comments are trivia and do not count toward the token limit.
They still count toward the byte limit.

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

Call arguments, `if` conditions and branch expressions, binary right-hand
sides, and other recursive-descent positions also consume active parser depth.
Parsing is bounded at the first construct over the budget and fails with
`expression nesting exceeds 256 levels`. Precedence-climbing parses flat binary
operator chains iteratively at the outer level, so a long same-precedence chain
does not consume one additional active nesting level per term. It is still
bounded by the token limit. This means the exact limit is operational parser
recursion depth rather than a compositional AST-depth measure.

## JIT recursion budget

Generated functions carry a hidden integer fuel value. `main` starts with
`CALL_STACK_BUDGET_BYTES`, currently 2 MiB (`2 * 1024 * 1024`) in
`src/v2/jit.rs`.

For each function, the JIT computes an estimated frame cost as:

```text
256 + 8 * (MIR value count + maximum outgoing call argument count + 1)
```

The maximum outgoing call argument count includes the hidden fuel argument.
Every function prologue compares the remaining fuel with this estimated cost.
If insufficient fuel remains, execution prints
`sang runtime error: maximum call depth exceeded` and exits with status 1.
Otherwise the estimated cost is subtracted and the remainder is passed to
direct callees.

This is an estimated frame budget, not a guarantee or precise measurement of
actual machine stack consumption. Cranelift prologues, ABI-mandated spills,
register allocation, host stack size, and future code-generation changes are
outside the estimate. The budget is a conservative recursion guard intended to
turn unbounded logical recursion into a diagnostic before a native stack
overflow.

## Division and remainder runtime checks

Signed division and signed remainder use the same checked lowering:

- a zero right operand is a runtime `division by zero` diagnostic;
- `i64::MIN` divided by `-1` is a runtime `integer division overflow`
  diagnostic;
- `i64::MIN` remainder `-1` is also rejected as `integer division overflow`.

The last rule is deliberate even though the mathematical remainder is zero:
the backing hardware division operation can trap for the overflowing quotient,
so v2 rejects the operand pair before executing it. Addition, subtraction,
multiplication, and negation wrap in signed 64-bit two's-complement arithmetic.

## Active scopes and shadowing

Function parameters and `let` bindings occupy lexically nested scopes. A scope
is active only while its block is being analyzed. Lookup searches active scopes
from innermost to outermost, but binding a name is rejected if that name exists
in any active scope. Consequently:

- a `let` cannot duplicate another `let` in the same block;
- a `let` in a nested block cannot shadow a binding from an enclosing block;
- a `let` cannot shadow a function parameter;
- sibling or other non-overlapping scopes may reuse the same name after the
  earlier scope has ended.

Bindings are immutable. These rules are stricter than conventional shadowing
and are part of the current Phase 1 implementation surface.
