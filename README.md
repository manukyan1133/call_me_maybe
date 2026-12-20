*This project has been created as part of the 42 curriculum by manmanuk.*

# call me maybe

## Description

A function-calling tool for a small language model (`Qwen/Qwen3-0.6B`).
Given a natural-language request such as "What is the sum of 2 and 3?", the
program does not answer it. It outputs the function to call and its typed
arguments:

```json
{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

Small models rarely produce valid JSON when merely prompted. This project
guarantees it with **constrained decoding**: at every step the logits of all
tokens that would break the structure or the schema are set to `-inf`, so the
model can only choose among valid continuations. The function is chosen by the
model, not by rules or keywords.

## Instructions

Requirements: Python 3.10+ and [uv](https://docs.astral.sh/uv/).
The first run downloads the model (about 1.2 GB).

```bash
make install        # uv sync
make run            # uv run python -m src
```

Options (defaults shown):

```bash
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

Other targets: `make debug`, `make clean`, `make lint`, `make lint-strict`.

## Algorithm explanation

1. **Vocabulary.** `vocab.json` stores tokens in the GPT-2 byte-level format
   (a space is written `Ġ`). Each entry is converted back to real text, giving
   a table `token id -> text`. Tokens that are only half of a multi-byte
   character are excluded, so they can never be generated. The model returns
   more logits (151,936) than `vocab.json` has entries (151,643); ids without
   text are never allowed.
2. **Prompt.** A chat prompt lists the functions (name, parameters, description)
   and the request.
3. **Generation loop.** The output is built left to right:
   `{"name": "<function>", "parameters": {"<arg>": <value>, ...}}`.
   Fixed text (braces, keys, commas) is appended directly, because only one
   continuation is valid there and a model call would be wasted. At every
   *decision* the program asks the model for logits, sets the forbidden ones to
   `-inf`, and takes the best remaining token (greedy).
4. **Constraints.**
   - *Function name:* a token is allowed if the text so far plus the token is
     still the beginning of a real name followed by its closing quote. This
     also resolves names that are prefixes of other names.
   - *Number:* a small grammar (optional `-`, digits, no leading zeros, an
     optional fractional part for `number` but not `integer`). The model ends
     the number by choosing the next structural character (`,` or `}`), which is
     only allowed after a digit.
   - *String:* a JSON string state machine. Control characters and invalid
     escapes are rejected, and the string closes only with a token that ends in
     the closing quote.
   - *Boolean:* a choice between `true` and `false`.
5. **Safety caps.** A value that does not end after a fixed number of tokens
   (64 for names and strings, 20 for numbers) is closed cleanly, so the JSON
   stays valid.
6. **Result.** The text is parsed with `json.loads`, numbers become floats
   (`number`) or ints (`integer`), and the call is validated with pydantic.

## Design decisions

- **Fixed text is not generated.** It saves forward passes. The model still
  makes every real choice.
- **Single-character number tokens.** This vocabulary splits digits one by one,
  which makes the number grammar simple and exact.
- **Table precomputation.** The JSON-string validity of every token is computed
  once (about 0.7 s) instead of at every step.
- **pydantic for all classes**, as required, including states and the generator.
- **Errors become one clear message** (`ValueError`); a failing prompt is
  skipped with a warning and never stops the whole run.
- **Unsupported parameter types** (anything other than number, integer, string,
  boolean) are rejected when the definitions are loaded.

Known limits: a character that exists in the vocabulary only as several byte
pieces cannot be generated; `\uXXXX` escapes and scientific notation are not
generated; a token that merges the closing quote with other characters is
blocked, so the model must use the bare quote.

## Performance analysis

- **Reliability:** every output is valid JSON matching the schema by
  construction. Checked by [FILL IN: describe your final runs].
- **Accuracy:** function selection [FILL IN]/11 and arguments [FILL IN]/11 on
  the provided prompts, [FILL IN] on additional prompts.
- **Speed:** the SDK has no key-value cache, so each decision costs one full
  forward pass over the whole context (0.27 s for 300 tokens on Apple Silicon).
  Total for the 11 provided prompts: [FILL IN] s on a Mac, [FILL IN] s on
  [school machine].
- **Cost drivers:** prompt length (grows with the number of functions) and the
  number of generated tokens.

## Challenges faced

- Mapping vocabulary entries to real text (byte-level `Ġ` encoding).
- More logits than vocabulary entries.
- Names that are prefixes of other names, and values that never end.
- The model writing wrong regular expressions: [FILL IN what you changed in the
  prompt and why].

## Testing strategy

- Compared the decoded vocabulary with the real tokenizer (2,000 random tokens,
  0 differences).
- Ran every constraint with random scores for hundreds of runs on the real
  vocabulary; every result had to parse as valid JSON.
- Ran the provided prompts and extra prompts with different phrasings, and
  edge cases (empty prompt, very large numbers, quotes and backslashes).
- Fed broken inputs (missing file, invalid JSON, wrong structure, unsupported
  type, unwritable output path) and checked each gives one clear error.
- `flake8` and `mypy` (including `--strict`).

## Example usage

Input (`data/input/function_calling_tests.json`):

```json
[{"prompt": "What is the sum of 2 and 3?"}, {"prompt": "Greet shrek"}]
```

Output (`data/output/function_calls.json`):

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {
      "name": "shrek"
    }
  }
]
```

## Resources

- Qwen3 model card (Hugging Face).
- RFC 8259, the JSON specification.
- Hugging Face tokenizers documentation (byte-level BPE).
- pydantic and uv documentation.
- [Keep only what you really read.]

