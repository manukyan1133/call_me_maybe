"""Command line entry point: uv run python -m src [options]."""

import argparse
import sys
from typing import List, Optional

from .generator import create_generator
from .loader import load_functions, load_prompts
from .models import FunctionCall
from .writer import write_calls

DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calls.json"


def parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate prompts into function calls "
                    "with constrained decoding.")
    parser.add_argument("--functions_definition", default=DEFAULT_FUNCTIONS,
                        help="JSON file describing the available functions")
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help="JSON file with the prompts to process")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="where to write the function calls")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    """Load inputs, process every prompt, write the results."""
    functions = load_functions(args.functions_definition)
    prompts = load_prompts(args.input)
    try:
        from llm_sdk import Small_LLM_Model
        model = Small_LLM_Model()
        generator = create_generator(model, functions)
    except Exception as error:  # download, memory or setup problems
        print(f"Error: could not load the model: {error}", file=sys.stderr)
        return 1
    calls: List[FunctionCall] = []
    failed = 0
    for number, item in enumerate(prompts, start=1):
        try:
            call = generator.generate(item.prompt)
        except Exception as error:  # one bad prompt must not stop the run
            failed += 1
            print(f"Warning: prompt {number} skipped: {error}",
                  file=sys.stderr)
            continue
        calls.append(call)
        print(f"[{number}/{len(prompts)}] {call.name}")
    write_calls(calls, args.output)
    print(f"Wrote {len(calls)} function calls to {args.output}")
    return 1 if failed else 0


def main(argv: Optional[List[str]] = None) -> int:
    """Run the program and turn every error into a clear message."""
    args = parse_args(argv)
    try:
        return run(args)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
