"""Safe structured Sang v2 code generator.

Only validated integer literals and known intent identifiers are accepted.
Untrusted user text is never interpolated into generated Sang v2 source code.
"""

from __future__ import annotations

from dataclasses import dataclass

try:
    from .features import I64_SAFE_MAX, I64_SAFE_MIN
except ImportError:  # pragma: no cover - direct script/unittest discovery fallback
    from features import I64_SAFE_MAX, I64_SAFE_MIN


class CodegenValidationError(ValueError):
    """Raised when intent arguments violate arity, type, or domain safety limits."""


@dataclass(frozen=True)
class IntentSpec:
    """Declarative specification for a supported semantic intent."""

    name: str
    min_args: int
    max_args: int
    order_sensitive: bool
    description: str


SUPPORTED_INTENTS: dict[str, IntentSpec] = {
    "add": IntentSpec("add", 2, 16, False, "Sum of two or more integers"),
    "sub": IntentSpec("sub", 2, 2, True, "Difference a - b"),
    "mul": IntentSpec("mul", 2, 16, False, "Product of two or more integers"),
    "div": IntentSpec("div", 2, 2, True, "Integer quotient a / b"),
    "mod": IntentSpec("mod", 2, 2, True, "Integer remainder a % b"),
    "pow": IntentSpec("pow", 2, 2, True, "Integer power base ** exp (0 <= exp <= 62)"),
    "min": IntentSpec("min", 2, 16, False, "Minimum of two or more integers"),
    "max": IntentSpec("max", 2, 16, False, "Maximum of two or more integers"),
    "abs": IntentSpec("abs", 1, 1, False, "Absolute value |n|"),
    "is_even": IntentSpec("is_even", 1, 1, False, "1 if n is even else 0"),
    "is_odd": IntentSpec("is_odd", 1, 1, False, "1 if n is odd else 0"),
    "factorial": IntentSpec("factorial", 1, 1, False, "Factorial n! (0 <= n <= 20)"),
    "fib": IntentSpec("fib", 1, 1, False, "n-th Fibonacci number (0 <= n <= 92)"),
    "gcd": IntentSpec("gcd", 2, 2, False, "Greatest common divisor gcd(|a|, |b|)"),
    "is_prime": IntentSpec("is_prime", 1, 1, False, "1 if n is prime else 0"),
    "range_sum": IntentSpec("range_sum", 2, 2, True, "Inclusive sum from start to end"),
    "range_even_sum": IntentSpec("range_even_sum", 2, 2, True, "Inclusive sum of even numbers in [start, end]"),
    "range_odd_sum": IntentSpec("range_odd_sum", 2, 2, True, "Inclusive sum of odd numbers in [start, end]"),
}

ORDER_SENSITIVE_INTENTS: frozenset[str] = frozenset(
    name for name, spec in SUPPORTED_INTENTS.items() if spec.order_sensitive
)

MAX_RANGE_WIDTH = 10_000_000
MAX_PRIME_CHECK = 1_000_000_000_000


def _validate_int(val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CodegenValidationError(f"Expected integer argument, got {type(val).__name__}")
    if val < I64_SAFE_MIN or val > I64_SAFE_MAX:
        raise CodegenValidationError(
            f"Integer {val} is outside safe Sang v2 i64 bounds [{I64_SAFE_MIN}, {I64_SAFE_MAX}]"
        )
    return val


def validate_intent_args(intent: str, args: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Validate intent name, argument count, and domain safety constraints."""
    spec = SUPPORTED_INTENTS.get(intent)
    if spec is None:
        raise CodegenValidationError(f"Unsupported intent: {intent!r}")

    validated = tuple(_validate_int(x) for x in args)
    if not (spec.min_args <= len(validated) <= spec.max_args):
        if spec.min_args == spec.max_args:
            expected = f"exactly {spec.min_args}"
        else:
            expected = f"between {spec.min_args} and {spec.max_args}"
        raise CodegenValidationError(
            f"Intent '{intent}' requires {expected} integer argument(s), got {len(validated)}"
        )

    if intent in ("div", "mod"):
        if validated[1] == 0:
            raise CodegenValidationError(f"Intent '{intent}' cannot divide by zero")
    elif intent == "pow":
        exp = validated[1]
        if exp < 0 or exp > 62:
            raise CodegenValidationError(f"Exponent {exp} must be between 0 and 62 for i64 power")
    elif intent == "factorial":
        n = validated[0]
        if n < 0 or n > 20:
            raise CodegenValidationError(f"Factorial input {n} must be between 0 and 20 for i64")
    elif intent == "fib":
        n = validated[0]
        if n < 0 or n > 92:
            raise CodegenValidationError(f"Fibonacci index {n} must be between 0 and 92 for i64")
    elif intent == "is_prime":
        n = validated[0]
        if n > MAX_PRIME_CHECK:
            raise CodegenValidationError(f"Primality check input {n} exceeds limit {MAX_PRIME_CHECK}")
    elif intent in ("range_sum", "range_even_sum", "range_odd_sum"):
        start, end = validated
        if start > end:
            raise CodegenValidationError(f"Range start ({start}) must be <= end ({end})")
        if end >= I64_SAFE_MAX:
            raise CodegenValidationError(f"Range end ({end}) must be < {I64_SAFE_MAX} for half-open loop")
        if (end - start) > MAX_RANGE_WIDTH:
            raise CodegenValidationError(
                f"Range width ({end - start}) exceeds safety limit {MAX_RANGE_WIDTH}"
            )

    return validated


def _lit(n: int) -> str:
    return str(int(n))


def _fold_binary_call(fn_name: str, values: tuple[int, ...]) -> str:
    expr = _lit(values[0])
    for val in values[1:]:
        expr = f"{fn_name}({expr}, {_lit(val)})"
    return expr


def generate_sang_v2(intent: str, args: tuple[int, ...] | list[int]) -> str:
    """Generate canonical Sang v2 source code for a validated intent and integer arguments."""
    vals = validate_intent_args(intent, args)

    if intent == "add":
        if len(vals) == 2:
            return (
                "fn add(a, b i64) i64 {\n"
                "    a + b\n"
                "}\n\n"
                "fn main() i64 {\n"
                f"    add({_lit(vals[0])}, {_lit(vals[1])})\n"
                "}\n"
            )
        expr = _fold_binary_call("add", vals)
        return (
            "fn add(a, b i64) i64 {\n"
            "    a + b\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    {expr}\n"
            "}\n"
        )

    if intent == "sub":
        return (
            "fn sub(a, b i64) i64 {\n"
            "    a - b\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    sub({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    if intent == "mul":
        expr = _fold_binary_call("mul", vals)
        return (
            "fn mul(a, b i64) i64 {\n"
            "    a * b\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    {expr}\n"
            "}\n"
        )

    if intent == "div":
        return (
            "fn div_i64(a, b i64) i64 {\n"
            "    a / b\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    div_i64({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    if intent == "mod":
        return (
            "fn mod_i64(a, b i64) i64 {\n"
            "    a % b\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    mod_i64({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    if intent == "pow":
        return (
            "fn pow_i64(base, exp i64) i64 {\n"
            "    mut acc = 1;\n"
            "    mut i = 0;\n"
            "    while i < exp {\n"
            "        acc = acc * base;\n"
            "        i = i + 1;\n"
            "    }\n"
            "    acc\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    pow_i64({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    if intent == "min":
        expr = _fold_binary_call("min2", vals)
        return (
            "fn min2(a, b i64) i64 {\n"
            "    if a < b {\n"
            "        a\n"
            "    } else {\n"
            "        b\n"
            "    }\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    {expr}\n"
            "}\n"
        )

    if intent == "max":
        expr = _fold_binary_call("max2", vals)
        return (
            "fn max2(a, b i64) i64 {\n"
            "    if a > b {\n"
            "        a\n"
            "    } else {\n"
            "        b\n"
            "    }\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    {expr}\n"
            "}\n"
        )

    if intent == "abs":
        return (
            "fn abs_i64(n i64) i64 {\n"
            "    if n < 0 {\n"
            "        0 - n\n"
            "    } else {\n"
            "        n\n"
            "    }\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    abs_i64({_lit(vals[0])})\n"
            "}\n"
        )

    if intent == "is_even":
        return (
            "fn is_even(n i64) i64 {\n"
            "    if n % 2 == 0 {\n"
            "        1\n"
            "    } else {\n"
            "        0\n"
            "    }\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    is_even({_lit(vals[0])})\n"
            "}\n"
        )

    if intent == "is_odd":
        return (
            "fn is_odd(n i64) i64 {\n"
            "    if n % 2 != 0 {\n"
            "        1\n"
            "    } else {\n"
            "        0\n"
            "    }\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    is_odd({_lit(vals[0])})\n"
            "}\n"
        )

    if intent == "factorial":
        return (
            "fn factorial(n i64) i64 {\n"
            "    mut acc = 1;\n"
            "    for i in 1..(n + 1) {\n"
            "        acc = acc * i;\n"
            "    }\n"
            "    acc\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    factorial({_lit(vals[0])})\n"
            "}\n"
        )

    if intent == "fib":
        return (
            "fn fib(n i64) i64 {\n"
            "    mut a = 0;\n"
            "    mut b = 1;\n"
            "    mut i = 0;\n"
            "    while i < n {\n"
            "        let next = a + b;\n"
            "        a = b;\n"
            "        b = next;\n"
            "        i = i + 1;\n"
            "    }\n"
            "    a\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    fib({_lit(vals[0])})\n"
            "}\n"
        )

    if intent == "gcd":
        return (
            "fn abs_i64(n i64) i64 {\n"
            "    if n < 0 {\n"
            "        0 - n\n"
            "    } else {\n"
            "        n\n"
            "    }\n"
            "}\n\n"
            "fn gcd(a, b i64) i64 {\n"
            "    mut x = abs_i64(a);\n"
            "    mut y = abs_i64(b);\n"
            "    while y != 0 {\n"
            "        let r = x % y;\n"
            "        x = y;\n"
            "        y = r;\n"
            "    }\n"
            "    x\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    gcd({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    if intent == "is_prime":
        return (
            "fn is_prime(n i64) i64 {\n"
            "    if n < 2 {\n"
            "        0\n"
            "    } else {\n"
            "        mut d = 2;\n"
            "        mut prime = 1;\n"
            "        while d <= n / d {\n"
            "            if n % d == 0 {\n"
            "                prime = 0;\n"
            "            } else {\n"
            "                prime = prime;\n"
            "            };\n"
            "            d = d + 1;\n"
            "        }\n"
            "        prime\n"
            "    }\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    is_prime({_lit(vals[0])})\n"
            "}\n"
        )

    if intent == "range_sum":
        return (
            "fn range_sum(start, end i64) i64 {\n"
            "    mut acc = 0;\n"
            "    for i in start..(end + 1) {\n"
            "        acc = acc + i;\n"
            "    }\n"
            "    acc\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    range_sum({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    if intent == "range_even_sum":
        return (
            "fn range_even_sum(start, end i64) i64 {\n"
            "    mut acc = 0;\n"
            "    for i in start..(end + 1) {\n"
            "        acc = acc + if i % 2 == 0 {\n"
            "            i\n"
            "        } else {\n"
            "            0\n"
            "        };\n"
            "    }\n"
            "    acc\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    range_even_sum({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    if intent == "range_odd_sum":
        return (
            "fn range_odd_sum(start, end i64) i64 {\n"
            "    mut acc = 0;\n"
            "    for i in start..(end + 1) {\n"
            "        acc = acc + if i % 2 != 0 {\n"
            "            i\n"
            "        } else {\n"
            "            0\n"
            "        };\n"
            "    }\n"
            "    acc\n"
            "}\n\n"
            "fn main() i64 {\n"
            f"    range_odd_sum({_lit(vals[0])}, {_lit(vals[1])})\n"
            "}\n"
        )

    raise CodegenValidationError(f"Unhandled intent: {intent!r}")
