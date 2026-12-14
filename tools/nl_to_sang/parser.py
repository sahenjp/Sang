"""Offline pure-stdlib learned Japanese -> Sang v2 semantic parser."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

try:
    from .codegen import (
        ORDER_SENSITIVE_INTENTS,
        SUPPORTED_INTENTS,
        CodegenValidationError,
        generate_sang_v2,
        validate_intent_args,
    )
    from .features import (
        PreprocessedInput,
        extract_intent_features,
        extract_order_features,
        has_compound_multi_op_cue,
        has_contradictory_multiplication_cue,
        has_infix_multiplication,
        preprocess_input,
    )
except ImportError:  # pragma: no cover - direct script/unittest discovery fallback
    from codegen import (
        ORDER_SENSITIVE_INTENTS,
        SUPPORTED_INTENTS,
        CodegenValidationError,
        generate_sang_v2,
        validate_intent_args,
    )
    from features import (
        PreprocessedInput,
        extract_intent_features,
        extract_order_features,
        has_compound_multi_op_cue,
        has_contradictory_multiplication_cue,
        has_infix_multiplication,
        preprocess_input,
    )

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "model_weights.json"
MAX_INPUT_CHARS = 1000


class ParseError(ValueError):
    """Base error raised when a Japanese instruction cannot be safely compiled."""

    category: str = "parse_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class UnsupportedInputError(ParseError):
    """Raised when the request is out-of-domain or uses unsupported operations/types."""

    category = "unsupported"


class AmbiguousInputError(ParseError):
    """Raised when intent or operand ordering is ambiguous or low-confidence."""

    category = "ambiguous"


class InvalidArgumentsError(ParseError):
    """Raised when extracted numeric slots violate arity or domain limits."""

    category = "invalid_arguments"


@dataclass(frozen=True)
class ParseResult:
    """Structured parse output and generated Sang v2 program."""

    intent: str
    args: tuple[int, ...]
    reversed_order: bool
    confidence: float
    margin: float
    order_probability: float | None
    top_predictions: tuple[tuple[str, float], ...]
    sang_code: str
    normalized_template: str


def _softmax(logits: list[float]) -> list[float]:
    max_z = max(logits)
    exps = [math.exp(z - max_z) for z in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


class SemanticParser:
    """Pure-stdlib offline Japanese semantic parser backed by trained sparse weights."""

    def __init__(self, weights: dict[str, Any]) -> None:
        if weights.get("format_version") != 1:
            raise ValueError(f"Unsupported model weights format_version: {weights.get('format_version')!r}")
        self.weights = weights
        self.classes: tuple[str, ...] = tuple(weights["classes"])
        self.num_classes = len(self.classes)

        thresholds = weights.get("thresholds", {})
        self.min_confidence: float = float(thresholds.get("min_confidence", 0.50))
        self.min_margin: float = float(thresholds.get("min_margin", 0.14))
        self.order_low: float = float(thresholds.get("order_low", 0.35))
        self.order_high: float = float(thresholds.get("order_high", 0.65))

        intent_head = weights["intent_head"]
        self.intent_bias: list[float] = [float(b) for b in intent_head["bias"]]
        self.intent_features: dict[str, tuple[float, tuple[tuple[int, float], ...]]] = {}
        for feat, entry in intent_head["features"].items():
            idf = float(entry[0])
            sparse_w = tuple((int(c), float(w)) for c, w in entry[1])
            self.intent_features[feat] = (idf, sparse_w)

        order_head = weights["order_head"]
        self.order_bias: float = float(order_head["bias"])
        self.order_features: dict[str, tuple[float, float]] = {}
        for feat, entry in order_head["features"].items():
            self.order_features[feat] = (float(entry[0]), float(entry[1]))

        self.trained_on: dict[str, Any] = dict(weights.get("trained_on", {}))

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_WEIGHTS_PATH) -> SemanticParser:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Trained model weights not found at {p}. "
                "Run tools/nl_to_sang/train_colab.py on Google Colab free CPU to generate them."
            )
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data)

    def predict_intent_probs(self, prep: PreprocessedInput) -> tuple[list[tuple[str, float]], int]:
        """Return sorted (intent, probability) pairs and matched vocabulary feature count."""
        raw_feats = extract_intent_features(prep)
        weighted: list[tuple[float, tuple[tuple[int, float], ...]]] = []
        norm_sq = 0.0
        for feat, tf in raw_feats.items():
            entry = self.intent_features.get(feat)
            if entry is None:
                continue
            idf, sparse_w = entry
            val = tf * idf
            norm_sq += val * val
            weighted.append((val, sparse_w))

        logits = list(self.intent_bias)
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for val, sparse_w in weighted:
                x = val * inv_norm
                for class_idx, w in sparse_w:
                    logits[class_idx] += x * w

        probs = _softmax(logits)
        ranked = sorted(zip(self.classes, probs), key=lambda kv: kv[1], reverse=True)
        return ranked, len(weighted)

    def predict_order_reversed_prob(self, order_template: str) -> tuple[float, int]:
        """Return P(arguments are reversed) for an order-sensitive binary prompt."""
        raw_feats = extract_order_features(order_template)
        weighted: list[tuple[float, float]] = []
        norm_sq = 0.0
        for feat, tf in raw_feats.items():
            entry = self.order_features.get(feat)
            if entry is None:
                continue
            idf, w = entry
            val = tf * idf
            norm_sq += val * val
            weighted.append((val, w))

        logit = self.order_bias
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for val, w in weighted:
                logit += (val * inv_norm) * w
        return _sigmoid(logit), len(weighted)

    def parse(self, text: str) -> ParseResult:
        """Parse a Japanese instruction into a validated intent, args, and Sang v2 code."""
        if not isinstance(text, str):
            raise InvalidArgumentsError("Input instruction must be a string")
        if not text.strip():
            raise AmbiguousInputError("Input instruction is empty")
        if len(text) > MAX_INPUT_CHARS:
            raise UnsupportedInputError(f"Input exceeds maximum length of {MAX_INPUT_CHARS} characters")

        prep = preprocess_input(text)

        if prep.has_decimal:
            raise UnsupportedInputError(
                "Decimal / floating-point numbers are not supported (Sang v2 main() returns i64)",
                details={"normalized": prep.normalized_text},
            )
        if prep.has_out_of_range_int:
            raise InvalidArgumentsError(
                "One or more integers exceed safe Sang v2 i64 bounds",
                details={"normalized": prep.normalized_text},
            )
        if has_compound_multi_op_cue(prep.normalized_text):
            raise UnsupportedInputError(
                "Compound or multi-step instructions combining multiple operations are not supported",
                details={"normalized": prep.normalized_text},
            )
        if has_contradictory_multiplication_cue(prep):
            raise AmbiguousInputError(
                "Contradictory instruction: explicit multiplication conflicts with additive or range cues",
                details={"normalized": prep.normalized_text},
            )

        ranked, matched_feats = self.predict_intent_probs(prep)
        top1_intent, top1_prob = ranked[0]
        top2_intent, top2_prob = ranked[1]
        margin = top1_prob - top2_prob
        top3 = tuple((label, round(prob, 4)) for label, prob in ranked[:3])

        if matched_feats <= 1:
            raise UnsupportedInputError(
                "Input does not contain recognizable supported Japanese math instructions",
                details={"top_predictions": top3},
            )

        if top1_intent == "unsupported":
            raise UnsupportedInputError(
                f"Unsupported or out-of-domain instruction (p_unsupported={top1_prob:.3f})",
                details={"top_predictions": top3},
            )

        if top1_intent.startswith("range_") and has_infix_multiplication(prep):
            raise AmbiguousInputError(
                f"Ambiguous instruction: explicit multiplication cannot be interpreted as '{top1_intent}'",
                details={"top_predictions": top3},
            )

        if top1_prob < self.min_confidence or margin < self.min_margin:
            raise AmbiguousInputError(
                f"Ambiguous instruction: top={top1_intent} ({top1_prob:.3f}), "
                f"second={top2_intent} ({top2_prob:.3f}), margin={margin:.3f}",
                details={"top_predictions": top3},
            )

        if top1_intent not in SUPPORTED_INTENTS:
            raise UnsupportedInputError(
                f"Predicted intent '{top1_intent}' is not supported",
                details={"top_predictions": top3},
            )

        extracted_vals = tuple(num.value for num in prep.numbers)
        spec = SUPPORTED_INTENTS[top1_intent]
        if not (spec.min_args <= len(extracted_vals) <= spec.max_args):
            raise InvalidArgumentsError(
                f"Intent '{top1_intent}' expects {spec.min_args}..{spec.max_args} integer(s), "
                f"but extracted {len(extracted_vals)} from input",
                details={"intent": top1_intent, "extracted": extracted_vals, "top_predictions": top3},
            )

        order_prob: float | None = None
        reversed_order = False
        ordered_vals = extracted_vals

        if top1_intent in ORDER_SENSITIVE_INTENTS and len(extracted_vals) == 2:
            assert prep.order_template is not None
            order_prob, order_matched = self.predict_order_reversed_prob(prep.order_template)
            if order_matched == 0 or (self.order_low <= order_prob <= self.order_high):
                raise AmbiguousInputError(
                    f"Ambiguous operand order for '{top1_intent}' (p_reversed={order_prob:.3f})",
                    details={
                        "intent": top1_intent,
                        "extracted": extracted_vals,
                        "order_probability": round(order_prob, 4),
                    },
                )
            if order_prob > self.order_high:
                reversed_order = True
                ordered_vals = (extracted_vals[1], extracted_vals[0])

        try:
            validated_args = validate_intent_args(top1_intent, ordered_vals)
            sang_code = generate_sang_v2(top1_intent, validated_args)
        except CodegenValidationError as exc:
            raise InvalidArgumentsError(
                str(exc),
                details={"intent": top1_intent, "args": ordered_vals},
            ) from exc

        return ParseResult(
            intent=top1_intent,
            args=validated_args,
            reversed_order=reversed_order,
            confidence=top1_prob,
            margin=margin,
            order_probability=order_prob,
            top_predictions=top3,
            sang_code=sang_code,
            normalized_template=prep.intent_template,
        )


_DEFAULT_PARSER: SemanticParser | None = None


def get_default_parser(weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> SemanticParser:
    """Load and cache the default offline parser."""
    global _DEFAULT_PARSER
    if Path(weights_path) == DEFAULT_WEIGHTS_PATH:
        if _DEFAULT_PARSER is None:
            _DEFAULT_PARSER = SemanticParser.from_file(DEFAULT_WEIGHTS_PATH)
        return _DEFAULT_PARSER
    return SemanticParser.from_file(weights_path)


def parse_instruction(text: str, *, weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> ParseResult:
    """Parse a Japanese instruction into a structured ParseResult containing Sang v2 code."""
    return get_default_parser(weights_path).parse(text)


def compile_to_sang(text: str, *, weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> str:
    """Compile a Japanese natural-language instruction directly to canonical Sang v2 code."""
    return parse_instruction(text, weights_path=weights_path).sang_code
