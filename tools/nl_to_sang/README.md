# `tools/nl_to_sang`: Japanese Natural Language to Sang v2 Semantic Parser

A compact, offline, pure-stdlib learned semantic parser that compiles Japanese natural-language math instructions into canonical Sang v2 (`.sg`) programs.

## Architecture

1. **Normalization & Slot Extraction (`features.py`)**
   - Applies Unicode NFKC normalization (handling full-width digits `０-９` and math symbols `×`, `÷`, `−`, `〜`), distinguishes unary minus (`-42`, `マイナス15`) from binary subtraction (`10 - 3`), parses standalone Japanese kanji numerals (`一から百まで`, `五の階乗`, `2の十乗`) while excluding non-numeric idioms (`一番大きい`), and flags decimal literals or out-of-range integers.
   - Replaces extracted integers with canonical placeholders (`§` for intent classification; positional `«`, `»` for binary argument-order classification) so the learned model generalizes to unseen numbers.
2. **Learned Dual-Head Classifier (`parser.py`, `model_weights.json`)**
   - **Intent Head**: L2-regularized multinomial logistic regression over L2-normalized sublinear TF-IDF character 1..4-grams, ASCII tokens, and arity features across 19 classes (18 supported intents + trained `unsupported` negative class).
   - **Order Head**: L2-regularized binary logistic regression over positional slot-anchored character n-grams (`«`, `»`) resolving order-sensitive Japanese phrasing (e.g. `3を10から引いて` vs `10から3を引いて`, `4で20を割って` vs `20を4で割って`, `50まで11から全部足して`).
   - Trained on Google Colab free CPU; exported as compact sparse JSON (`model_weights.json`) and executed offline using only the Python standard library.
3. **Safety, Rejection & Structured Codegen (`codegen.py`, `cli.py`)**
   - Rejects unsupported, out-of-domain, ambiguous, low-confidence, compound multi-step, decimal, wrong-arity, and domain-violating inputs (division/modulo by zero, negative or overflowing factorial/Fibonacci/power arguments, inverted ranges).
   - Never executes untrusted user input or interpolates raw text into generated `.sg` files; only validated `i64` integer literals are emitted into fixed canonical Sang v2 templates that pass `sangc v2 check --canonical`.

## Supported Intents (18)

| Intent | Arity | Order-sensitive | Example Japanese |
| --- | --- | --- | --- |
| `add` | 2..16 | No | `73と29を足して`, `11、22、33の合計` |
| `sub` | 2 | Yes | `10から3を引いて`, `3を10から引いて` |
| `mul` | 2..16 | No | `6と7を掛けて`, `3、5、7の積` |
| `div` | 2 | Yes | `20を4で割って`, `4で20を割った商` |
| `mod` | 2 | Yes | `17を5で割った余り`, `5で17を割った剰余` |
| `pow` | 2 | Yes | `2の10乗`, `指数が6で底が3の累乗` |
| `min` | 2..16 | No | `12と8の小さい方`, `5、2、9の最小値` |
| `max` | 2..16 | No | `12と8の大きい方`, `5、2、9の最大値` |
| `abs` | 1 | No | `-42の絶対値`, `マイナス15の絶対値` |
| `is_even` | 1 | No | `42は偶数か判定して` (`1` = true, `0` = false) |
| `is_odd` | 1 | No | `17は奇数ですか` (`1` = true, `0` = false) |
| `factorial` | 1 (`0..20`) | No | `6の階乗を計算して`, `五の階乗` |
| `fib` | 1 (`0..92`) | No | `10番目のフィボナッチ数` |
| `gcd` | 2 | No | `48と18の最大公約数` |
| `is_prime` | 1 | No | `97は素数か判定して` (`1` = true, `0` = false) |
| `range_sum` | 2 (`start <= end`) | Yes | `1から100までの合計`, `50まで11から総和` |
| `range_even_sum` | 2 (`start <= end`) | Yes | `1から20までの偶数の合計` |
| `range_odd_sum` | 2 (`start <= end`) | Yes | `1から20までの奇数の合計` |

## CLI Usage

```sh
# Emit canonical Sang v2 code to stdout
python3 -m tools.nl_to_sang "1から100までの合計"

# Write directly to a .sg file and print parse diagnostics to stderr
python3 -m tools.nl_to_sang "3を10から引いて" -o /tmp/out.sg --explain

# Structured JSON output
python3 -m tools.nl_to_sang --json "48と18の最大公約数"

# Read prompt from stdin
printf '6の階乗を計算して\n' | python3 -m tools.nl_to_sang --stdin
```

Unsupported or ambiguous prompts exit with status `2` and emit no `.sg` output.

## Reproducible Training (Google Colab Free CPU)

Training runs on a standard **free Google Colab CPU runtime** (no GPU/TPU required) and produces compact portable JSON weights:

- **Single-file script**: `tools/nl_to_sang/train_colab.py`
- **Standalone notebook**: `tools/nl_to_sang/train_colab.ipynb` (upload to Google Colab, select a standard CPU runtime, run all cells, and copy the downloaded `model_weights.json` to `tools/nl_to_sang/model_weights.json`).

## Testing & Held-Out Verification

```sh
# Run unit tests and end-to-end Sang v2 verification
python3 -m unittest discover -s tools/nl_to_sang

# Run the held-out paraphrase & negative rejection benchmark directly
python3 tools/nl_to_sang/eval_heldout.py
```

### Measured Benchmark Summary

Trained on a standard free Google Colab 2-vCPU runtime (`scipy_lbfgsb`, `seed=20261214`, `train_seconds=34.12`, portable `model_weights.json` size `504,020` bytes, 2,000 intent features / 34,114 non-zero weights, 1,200 order features):

- **Colab grouped validation (unseen template stems)**: intent `76.20%` (`506/664`), argument order `97.23%` (`281/289`)
- **Held-out positives (`eval_heldout.py`, 71 unseen paraphrases & numbers)**: `71/71` (`100%`) intent exact, `71/71` (`100%`) `sangc v2 check --canonical`, `71/71` (`100%`) `sangc v2 run` exact numeric output
- **Held-out negatives (`eval_heldout.py`, 32 out-of-domain, compound, ambiguous, contradictory-operator, domain-invalid, and injection prompts)**: `32/32` (`100%`) rejected cleanly with no `.sg` emitted

