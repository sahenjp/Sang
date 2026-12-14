"""Pure-stdlib Japanese text normalization, number extraction, and feature extraction.

This module is intentionally free of third-party dependencies so offline
inference runs with Python's standard library alone and stays bit-for-bit
aligned with the Google Colab training script.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata

I64_SAFE_MAX = (1 << 63) - 1  # 9223372036854775807
I64_SAFE_MIN = -I64_SAFE_MAX  # -9223372036854775807 (avoids -i64::MIN overflow)

INTENT_SENTINEL = "§"
ORDER_A_SENTINEL = "«"
ORDER_B_SENTINEL = "»"

_MINUS_CHARS = str.maketrans({
    "\u2212": "-",  # MINUS SIGN
    "\u2010": "-",  # HYPHEN
    "\u2011": "-",  # NON-BREAKING HYPHEN
    "\u2013": "-",  # EN DASH
    "\u2014": "-",  # EM DASH
    "\u2015": "-",  # HORIZONTAL BAR
    "\uff0d": "-",  # FULLWIDTH HYPHEN-MINUS
    "\u301c": "~",  # WAVE DASH
    "\uff5e": "~",  # FULLWIDTH TILDE
    "\u00d7": "*",  # MULTIPLICATION SIGN
    "\u00f7": "/",  # DIVISION SIGN
})

_DECIMAL_RE = re.compile(r"(?<!\.)\d+\.\d+(?!\.)")

_KANJI_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_KANJI_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_KANJI_LARGE_UNITS = {"万": 10_000, "億": 100_000_000}
_KANJI_NUM_CHARS = set(_KANJI_DIGITS) | set(_KANJI_SMALL_UNITS) | set(_KANJI_LARGE_UNITS)

# Non-numeric Japanese idioms containing kanji digits that must NOT be parsed as numbers.
_KANJI_NON_NUMBER_PREFIXES = (
    "一番",
    "一緒",
    "一覧",
    "一般",
    "一切",
    "一定",
    "一方",
    "一部",
    "一瞬",
    "一致",
    "一連",
    "一時",
    "一括",
    "一意",
    "十分",
    "万が一",
    "二進",
    "八進",
    "十進",
    "十六進",
    "二重",
    "三重",
    "四重",
    "両方",
)

# Characters that may legitimately follow a standalone kanji number in Japanese math prompts.
_KANJI_VALID_FOLLOW = set(
    " \t\n、。,.!！?？+-*/%^~()[]{}（）「」"
    "からまでとをにではがより乗番目個回桁以下以上未満超倍割足引掛かやの"
)

# Characters that may legitimately precede a standalone kanji number.
_KANJI_VALID_PRECEDE = set(
    " \t\n、。,.!！?？+-*/%^~()[]{}（）「」"
    "からまでとをにではがより第のー−"
)

_ASCII_WORD_RE = re.compile(r"[a-z]{2,}")

# Sequential / multi-operation cues that strongly indicate compound prompts.
_MULTI_STEP_CONNECTORS = (
    "してから",
    "したあと",
    "した後",
    "した上で",
    "したうえで",
    "た結果に",
    "た結果を",
    "た値に",
    "た値を",
    "た数に",
    "た数を",
    "それから",
    "さらに",
    "そのあと",
    "その後",
    "かつ",
    "両方",
    "それぞれ",
    "同時に",
)

_OPERATION_GROUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("add", re.compile(r"(足し|足す|足せ|足して|加え|プラス|加算|\+|合計|総和|和を)")),
    ("sub", re.compile(r"(引き|引く|引け|引いて|減算|マイナス|差を|減らし)")),
    ("mul", re.compile(r"(掛け|掛ける|掛け算|かけ算|かけて|掛けて|乗算|積を|\*|倍)")),
    ("div", re.compile(r"(割り|割る|割っ|除算|商を|/)")),
    ("mod", re.compile(r"(余り|あまり|剰余|mod|%)")),
    ("pow", re.compile(r"(べき乗|冪乗|累乗|\^|\*\*|\d乗|二乗|三乗)")),
    ("min", re.compile(r"(最小|小さい方|もっとも小さ|最も小さ|一番小さ|min)")),
    ("max", re.compile(r"(最大(?!公約)|大きい方|もっとも大き|最も大き|一番大き|max)")),
    ("abs", re.compile(r"(絶対値|abs)")),
    ("even", re.compile(r"(偶数|even)")),
    ("odd", re.compile(r"(奇数|odd)")),
    ("fact", re.compile(r"(階乗|factorial|!)")),
    ("fib", re.compile(r"(フィボナッチ|fibonacci|fib)")),
    ("gcd", re.compile(r"(最大公約数|公約数|gcd)")),
    ("prime", re.compile(r"(素数|prime)")),
)

_INFIX_MUL_ONLY_RE = re.compile(r"\s*\*\s*")
_MULTIPLICATION_ADD_CONFLICT_RE = re.compile(r"(合計|総和|足し|足す|足せ|加え|プラス|加算|和を|の和|和は)")
_MULTIPLICATION_RANGE_CONFLICT_RE = re.compile(r"(から|まで|以上|以下|下限|上限|始点|終点|範囲|\.\.|~|〜)")


@dataclass(frozen=True)
class ExtractedNumber:
    """A single integer parsed from Japanese text along with its character span."""

    value: int
    start: int
    end: int
    raw: str


@dataclass(frozen=True)
class PreprocessedInput:
    """Normalized representation and extracted numbers for an input instruction."""

    raw_text: str
    normalized_text: str
    numbers: tuple[ExtractedNumber, ...]
    intent_template: str
    order_template: str | None
    has_decimal: bool
    has_out_of_range_int: bool


def normalize_text(text: str) -> str:
    """Apply NFKC normalization and unify math/range punctuation."""
    s = unicodedata.normalize("NFKC", text)
    s = s.translate(_MINUS_CHARS)
    # Collapse whitespace runs into single spaces.
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_kanji_int(token: str) -> int | None:
    """Parse a positive Japanese kanji numeral (e.g. '百', '二十五', '千二百')."""
    if not token:
        return None
    if all(ch in _KANJI_DIGITS for ch in token):
        val = 0
        for ch in token:
            val = val * 10 + _KANJI_DIGITS[ch]
        return val

    total = 0
    section = 0
    num = 0
    for ch in token:
        if ch in _KANJI_DIGITS:
            num = _KANJI_DIGITS[ch]
        elif ch in _KANJI_SMALL_UNITS:
            unit = _KANJI_SMALL_UNITS[ch]
            if num == 0:
                num = 1
            section += num * unit
            num = 0
        elif ch in _KANJI_LARGE_UNITS:
            unit = _KANJI_LARGE_UNITS[ch]
            section += num
            if section == 0:
                section = 1
            total += section * unit
            section = 0
            num = 0
        else:
            return None
    return total + section + num


def _prev_non_space(text: str, idx: int) -> str:
    j = idx - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    return text[j] if j >= 0 else ""


def _is_unary_minus(text: str, minus_idx: int) -> bool:
    """Return True when '-' at minus_idx acts as a unary sign rather than binary subtraction."""
    prev = _prev_non_space(text, minus_idx)
    if not prev:
        return True
    if prev.isdigit() or prev == ")" or prev in _KANJI_NUM_CHARS:
        return False
    return True


def _match_negative_word_prefix(text: str, num_start: int) -> tuple[bool, int]:
    """Check whether 'マイナス' or '負の' directly precedes a number as a unary sign."""
    prefix = text[:num_start]
    stripped = prefix.rstrip()
    for word in ("マイナス", "負の"):
        if stripped.endswith(word):
            word_start = len(stripped) - len(word)
            prev = _prev_non_space(text, word_start)
            # Only treat 'マイナス' as unary sign if NOT directly following another number.
            if not prev or (not prev.isdigit() and prev != ")" and prev not in _KANJI_NUM_CHARS):
                return True, word_start
    return False, num_start


def extract_numbers(text: str) -> tuple[tuple[ExtractedNumber, ...], bool, bool]:
    """Extract signed integers from normalized Japanese text.

    Returns (numbers, has_decimal, has_out_of_range_int).
    """
    has_decimal = bool(_DECIMAL_RE.search(text))
    has_out_of_range = False
    found: list[ExtractedNumber] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]

        # 1. Arabic integer (with optional unary sign or preceding 'マイナス'/'負の')
        if ch.isdigit():
            j = i
            while j < n and text[j].isdigit():
                j += 1
            # Skip digits that are part of a decimal literal (already flagged).
            if j < n and text[j] == "." and j + 1 < n and text[j + 1].isdigit():
                k = j + 1
                while k < n and text[k].isdigit():
                    k += 1
                i = k
                continue

            span_start = i
            neg = False
            # Check immediate unary '-' or '+'
            if i > 0 and text[i - 1] in "+-" and _is_unary_minus(text, i - 1):
                neg = text[i - 1] == "-"
                span_start = i - 1
            else:
                word_neg, word_start = _match_negative_word_prefix(text, i)
                if word_neg:
                    neg = True
                    span_start = word_start

            raw_digits = text[i:j]
            val = int(raw_digits)
            if neg:
                val = -val
            if val < I64_SAFE_MIN or val > I64_SAFE_MAX:
                has_out_of_range = True
            else:
                found.append(ExtractedNumber(val, span_start, j, text[span_start:j]))
            i = j
            continue

        # 2. Standalone Japanese kanji numeral (excluding common non-numeric idioms)
        if ch in _KANJI_NUM_CHARS:
            # Skip known non-numeric idioms starting at i.
            skip_idiom = 0
            for idiom in _KANJI_NON_NUMBER_PREFIXES:
                if text.startswith(idiom, i):
                    skip_idiom = len(idiom)
                    break
            if skip_idiom:
                i += skip_idiom
                continue

            j = i
            while j < n and text[j] in _KANJI_NUM_CHARS:
                j += 1
            token = text[i:j]

            prev_char = text[i - 1] if i > 0 else ""
            next_char = text[j] if j < n else ""
            # Also block idioms ending inside the match (e.g. '一番' when prev is empty)
            valid_left = (not prev_char) or (prev_char in _KANJI_VALID_PRECEDE) or prev_char.isdigit()
            valid_right = (not next_char) or (next_char in _KANJI_VALID_FOLLOW)
            # Avoid parsing bare '万'/'億' alone as numbers.
            if valid_left and valid_right and token not in ("万", "億"):
                parsed = _parse_kanji_int(token)
                if parsed is not None:
                    span_start = i
                    neg = False
                    if i > 0 and text[i - 1] == "-" and _is_unary_minus(text, i - 1):
                        neg = True
                        span_start = i - 1
                    else:
                        word_neg, word_start = _match_negative_word_prefix(text, i)
                        if word_neg:
                            neg = True
                            span_start = word_start
                    val = -parsed if neg else parsed
                    if val < I64_SAFE_MIN or val > I64_SAFE_MAX:
                        has_out_of_range = True
                    else:
                        found.append(ExtractedNumber(val, span_start, j, text[span_start:j]))
            i = j
            continue

        i += 1

    return tuple(found), has_decimal, has_out_of_range


def _replace_spans(text: str, numbers: tuple[ExtractedNumber, ...], replacements: list[str]) -> str:
    parts: list[str] = []
    cursor = 0
    for num, rep in zip(numbers, replacements):
        if num.start < cursor:
            continue
        parts.append(text[cursor:num.start])
        parts.append(rep)
        cursor = num.end
    parts.append(text[cursor:])
    return "".join(parts)


def preprocess_input(raw_text: str) -> PreprocessedInput:
    """Normalize Japanese instruction, extract integers, and build placeholder templates."""
    norm = normalize_text(raw_text)
    numbers, has_decimal, has_out_of_range = extract_numbers(norm)

    intent_tpl = _replace_spans(norm, numbers, [INTENT_SENTINEL] * len(numbers)).lower()
    order_tpl: str | None = None
    if len(numbers) == 2:
        order_tpl = _replace_spans(norm, numbers, [ORDER_A_SENTINEL, ORDER_B_SENTINEL]).lower()

    return PreprocessedInput(
        raw_text=raw_text,
        normalized_text=norm,
        numbers=numbers,
        intent_template=intent_tpl,
        order_template=order_tpl,
        has_decimal=has_decimal,
        has_out_of_range_int=has_out_of_range,
    )


def has_infix_multiplication(prep: PreprocessedInput) -> bool:
    """Return True when adjacent extracted integers are joined only by a multiplication sign."""
    for left, right in zip(prep.numbers, prep.numbers[1:]):
        between = prep.normalized_text[left.end : right.start]
        if _INFIX_MUL_ONLY_RE.fullmatch(between):
            return True
    return False


def has_contradictory_multiplication_cue(prep: PreprocessedInput) -> bool:
    """Detect additive/range wording that contradicts an explicit infix multiplication expression."""
    if not has_infix_multiplication(prep):
        return False
    lower = prep.normalized_text.lower()
    return bool(
        _MULTIPLICATION_ADD_CONFLICT_RE.search(lower)
        or _MULTIPLICATION_RANGE_CONFLICT_RE.search(lower)
    )


def has_compound_multi_op_cue(norm_text: str) -> bool:
    """Detect explicit multi-step / compound requests combining distinct operations."""
    lower = norm_text.lower()
    has_connector = any(conn in lower for conn in _MULTI_STEP_CONNECTORS)
    if not has_connector:
        return False
    matched_groups: set[str] = set()
    for name, pat in _OPERATION_GROUP_PATTERNS:
        if pat.search(lower):
            matched_groups.add(name)
    # Two or more distinct operation families combined with a sequence/conjunction cue.
    # Exception: range_even_sum / range_odd_sum naturally mention '偶数'/'奇数' + '合計'.
    if matched_groups <= {"add", "even"} or matched_groups <= {"add", "odd"}:
        return False
    # Exception: mod naturally mentions '割っ' + '余り' (but NOT '商' + '余り', which asks for two outputs).
    if matched_groups <= {"div", "mod"} and "商" not in lower:
        return False
    # Exception: sub with unary minus word can match 'sub' alone.
    return len(matched_groups) >= 2


def extract_intent_features(prep: PreprocessedInput) -> dict[str, float]:
    """Extract sublinear TF character n-gram, ASCII token, and arity features."""
    counts: dict[str, int] = {}

    # 1. Arity bucket feature (strong structural signal without memorizing numbers)
    num_count = len(prep.numbers)
    arity_bucket = str(num_count) if num_count <= 2 else "3+"
    counts[f"ARITY={arity_bucket}"] = 2

    # 2. Boundary-wrapped character 1..4-grams over the placeholder-normalized template
    padded = f"^{prep.intent_template}$"
    length = len(padded)
    for n in (1, 2, 3, 4):
        if length < n:
            continue
        for i in range(length - n + 1):
            gram = padded[i : i + n]
            if gram.isspace():
                continue
            key = f"c{n}:{gram}"
            counts[key] = counts.get(key, 0) + 1

    # 3. ASCII keyword tokens (e.g. gcd, fib, mod, pow, sort, http, json)
    for word in _ASCII_WORD_RE.findall(prep.intent_template):
        key = f"w:{word}"
        counts[key] = counts.get(key, 0) + 1

    # Sublinear TF scaling
    return {k: 1.0 + math.log(v) for k, v in counts.items()}


def extract_order_features(order_template: str) -> dict[str, float]:
    """Extract positional slot-aware char n-grams for binary argument order prediction."""
    counts: dict[str, int] = {}
    padded = f"^{order_template}$"
    length = len(padded)

    for n in (2, 3, 4, 5):
        if length < n:
            continue
        for i in range(length - n + 1):
            gram = padded[i : i + n]
            # Emphasize n-grams anchored on slot sentinels « or »
            if ORDER_A_SENTINEL in gram or ORDER_B_SENTINEL in gram:
                key = f"s{n}:{gram}"
                counts[key] = counts.get(key, 0) + 2
            elif n <= 3 and not gram.isspace():
                key = f"o{n}:{gram}"
                counts[key] = counts.get(key, 0) + 1

    # Capture relative context immediately after « and »
    idx_a = order_template.find(ORDER_A_SENTINEL)
    idx_b = order_template.find(ORDER_B_SENTINEL)
    if idx_a != -1:
        after_a = order_template[idx_a + 1 : idx_a + 4].strip()
        before_a = order_template[max(0, idx_a - 3) : idx_a].strip()
        if after_a:
            counts[f"a+:{after_a}"] = counts.get(f"a+:{after_a}", 0) + 2
            counts[f"a+1:{after_a[0]}"] = counts.get(f"a+1:{after_a[0]}", 0) + 2
        if before_a:
            counts[f"a-:{before_a}"] = counts.get(f"a-:{before_a}", 0) + 2
    if idx_b != -1:
        after_b = order_template[idx_b + 1 : idx_b + 4].strip()
        before_b = order_template[max(0, idx_b - 3) : idx_b].strip()
        if after_b:
            counts[f"b+:{after_b}"] = counts.get(f"b+:{after_b}", 0) + 2
            counts[f"b+1:{after_b[0]}"] = counts.get(f"b+1:{after_b[0]}", 0) + 2
        if before_b:
            counts[f"b-:{before_b}"] = counts.get(f"b-:{before_b}", 0) + 2

    return {k: 1.0 + math.log(v) for k, v in counts.items()}
