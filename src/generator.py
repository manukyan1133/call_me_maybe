"""Turn one natural-language request into a function call."""

import json
from typing import Any, Dict, List, Union

from pydantic import BaseModel, ConfigDict

from .decoder import (ChoiceState, NumberState, StringState, TokenTable,
                      cut_at_quote, pick_token)
from .models import FunctionCall, FunctionDefinition
from .vocabulary import Vocabulary

State = Union[ChoiceState, NumberState, StringState]

SYSTEM = (
    "You are a precise function-calling assistant. Select the single best "
    "function for the user's request and extract only the values required "
    "by that function. Return the arguments in the function's declared "
    "parameter order.\n\n"
    "EXTRACTION RULES:\n"
    "1. Copy literal names, numbers, file paths, encodings, SQL text, and "
    "template text exactly. Remove only surrounding quotation marks used "
    "to quote a value in the request. Never add punctuation, spaces, or "
    "words that are not part of the value. Trim accidental leading and "
    "trailing whitespace.\n"
    "2. For a file path, capture the complete path and stop before the next "
    "instruction or punctuation outside the path. Preserve path separators "
    "and characters such as backslashes.\n"
    "3. For a database parameter, return the database identifier, not the "
    "generic word 'database'. For example, 'system database' means 'system'.\n"
    "4. For regex replacement, write a regex that matches exactly the "
    "requested target, not its complement. Common patterns: vowels "
    "'[aeiouAEIOU]', digits '[0-9]+' or '\\d+', and a whole word such as "
    "cat '\\bcat\\b'. Use word boundaries when the request names a "
    "whole word. Do not match all non-target characters.\n"
    "5. For template-formatting functions, preserve the template character "
    "for character, including braces, quotes, apostrophes, and punctuation. "
    "Do not add a final period unless it appears in the"
    "requested template.\n\n"
    "REFERENCE EXAMPLES (follow the extraction pattern):\n"
    "Request: Replace vowels in 'education' with '*'.\n"
    'Arguments: {"source_string":"education",'
    '"regex":"[aeiouAEIOU]","replacement":"*"}\n'
    "Request: Replace the whole word 'fox' with 'dog' in 'a fox ran'.\n"
    'Arguments: {"source_string":"a fox ran",'
    '"regex":"\\\\bfox\\\\b","replacement":"dog"}\n'
    "Request: Read /tmp/config.json with utf-8 encoding.\n"
    'Arguments: {"path":"/tmp/config.json","encoding":"utf-8"}\n'
    "Request: Run 'SELECT 1' on the system database.\n"
    'Arguments: {"query":"SELECT 1","database":"system"}\n'
    "Request: Format template: Say \"hello\" to {name}.\n"
    'Arguments: {"template":"Say \"hello\" to {name}"}\n\n'
    'Output JSON only, with this shape: '
    '{"name": "function_name", "parameters": {"argument": "value"}}.'
)


def path_in_request(request: str) -> str:
    """Return the only path written in the request, or an empty string."""
    paths = [word.strip("\'\"").rstrip(".,;:!?\'\"")
             for word in request.split() if "/" in word or "\\" in word]
    return paths[0] if len(paths) == 1 else ""


class Run(BaseModel):
    """Everything written so far for one prompt."""

    ids: List[int]
    text: str = ""


class Generator(BaseModel):
    """Runs constrained decoding with the language model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Any
    vocab: Vocabulary
    table: TokenTable
    functions: List[FunctionDefinition]
    max_name_tokens: int = 64
    max_string_tokens: int = 64
    max_number_tokens: int = 20

    def _encode(self, text: str) -> List[int]:
        """Turn text into token ids with the model's tokenizer."""
        ids: List[int] = self.model.encode(text)[0].tolist()
        return ids

    def build_prompt(self, request: str) -> str:
        """Write the chat prompt: function list plus the request."""
        lines: List[str] = []
        for function in self.functions:
            args = ", ".join(f"{name}: {spec.type}"
                             for name, spec in function.parameters.items())
            guidance = ""
            description = function.description.lower()
            name = function.name.lower()
            if "regex" in name or "regular expression" in description:
                guidance = (
                    " Use a pattern for the requested target itself; "
                    "for vowels use [aeiouAEIOU], for a whole word use "
                    r"\bword\b, and for digits use \d+."
                )
            elif "file" in name and "read" in name:
                guidance = (
                    " Extract the path without surrounding quotes or "
                    "adjacent whitespace/punctuation; preserve backslashes."
                )
            elif "sql" in name or "database" in description:
                guidance = (
                    " The database argument is the identifier only; omit "
                    "the generic word 'database'."
                )
            elif "template" in name:
                guidance = (
                    " Copy the template exactly; do not append punctuation."
                )
            lines.append(
                f"- {function.name}({args}): {function.description}{guidance}"
            )
        return (f"<|im_start|>system\n{SYSTEM}\n\nFunctions:\n"
                + "\n".join(lines) + "<|im_end|>\n"
                f"<|im_start|>user\n{request}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def _force(self, run: Run, piece: str) -> None:
        """Append fixed text that needs no decision from the model."""
        if piece:
            run.ids.extend(self._encode(piece))
            run.text += piece

    def _fill(self, run: Run, state: State, limit: int) -> str:
        """Let the model write one value under a constraint."""
        start = len(run.text)
        steps = 0
        while not state.done:
            if steps >= limit:  # runaway value: close it cleanly
                self._force(run, state.finish_text())
                break
            logits = self.model.get_logits_from_input_ids(run.ids)
            token = pick_token(logits, state.allowed(self.table))
            piece = self.vocab.texts[token]
            kept = piece
            if isinstance(state, StringState):
                kept = cut_at_quote(piece, state.state)
            state.advance(kept, self.table)
            if kept == piece:
                run.ids.append(token)
            else:
                run.ids.extend(self._encode(kept))
            run.text += kept
            steps += 1
        return run.text[start:]

    def _fill_parameter(self, run: Run, kind: str, last: bool) -> None:
        """Write one argument value and the text that follows it."""
        if kind in ("number", "integer"):
            number = NumberState(allow_fraction=kind == "number",
                                 stop="}" if last else ",")
            self._fill(run, number, self.max_number_tokens)
            self._force(run, "}" if last else " ")
            return
        if kind == "string":
            self._force(run, '"')
            self._fill(run, StringState(), self.max_string_tokens)
        else:
            self._fill(run, ChoiceState(targets=["true", "false"]), 8)
        self._force(run, "}}" if last else ", ")

    def generate(self, request: str) -> FunctionCall:
        """Return the function call that answers the request."""
        run = Run(ids=self._encode(self.build_prompt(request)))
        self._force(run, '{"name": "')
        targets = [function.name + '"' for function in self.functions]
        written = self._fill(run, ChoiceState(targets=targets),
                             self.max_name_tokens)
        function = next(f for f in self.functions if f.name == written[:-1])
        self._force(run, ', "parameters": {')
        items = list(function.parameters.items())
        for index, (name, spec) in enumerate(items):
            self._force(run, json.dumps(name) + ": ")
            self._fill_parameter(run, spec.type, index == len(items) - 1)
        if not items:
            self._force(run, "}}")
        return self._to_call(request, function, run.text)

    def _to_call(self, request: str, function: FunctionDefinition,
                 text: str) -> FunctionCall:
        """Parse the generated JSON and give each value its exact type."""
        try:
            data = json.loads(text)["parameters"]
        except (json.JSONDecodeError, KeyError):
            raise ValueError(f"internal error, bad JSON: {text}") from None
        values: Dict[str, Union[bool, int, float, str]] = {}
        for name, spec in function.parameters.items():
            if spec.type == "number":
                values[name] = float(data[name])
            elif spec.type == "integer":
                values[name] = int(data[name])
            elif "path" in name.lower():
                values[name] = path_in_request(request) or data[name]
            else:
                values[name] = data[name]
        return FunctionCall(prompt=request, name=function.name,
                            parameters=values)


def create_generator(model: Any,
                     functions: List[FunctionDefinition]) -> Generator:
    """Load the vocabulary and build everything the generator needs."""
    vocab = Vocabulary.from_file(model.get_path_to_vocab_file())
    probe: List[int] = model.encode("a")[0].tolist()
    size = len(model.get_logits_from_input_ids(probe))
    return Generator(model=model, vocab=vocab,
                     table=TokenTable.build(vocab, size),
                     functions=functions)
