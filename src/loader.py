"""Read and validate the input JSON files."""

import json
from typing import Any, List, Set, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .models import FunctionDefinition, PromptItem

T = TypeVar("T", bound=BaseModel)


def read_json(path: str) -> Any:
    """Read a JSON file and return its content."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise ValueError(f"file not found: '{path}'") from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"'{path}' is not valid JSON (line {error.lineno}, "
            f"column {error.colno}: {error.msg})") from None
    except UnicodeDecodeError:
        raise ValueError(f"'{path}' is not a UTF-8 text file") from None
    except OSError as error:
        raise ValueError(f"cannot read '{path}': {error.strerror}") from None


def parse_items(data: Any, model: Type[T], path: str) -> List[T]:
    """Check that data is a list of objects matching the model."""
    if not isinstance(data, list):
        raise ValueError(f"'{path}' must contain a JSON array")
    items: List[T] = []
    for index, raw in enumerate(data, start=1):
        try:
            items.append(model.model_validate(raw))
        except ValidationError as error:
            first = error.errors()[0]
            where = ".".join(str(part) for part in first["loc"]) or "value"
            raise ValueError(
                f"'{path}': item {index}: {where}: {first['msg']}") from None
    return items


def load_functions(path: str) -> List[FunctionDefinition]:
    """Load the function definitions the program may choose from."""
    functions = parse_items(read_json(path), FunctionDefinition, path)
    if not functions:
        raise ValueError(f"'{path}' does not define any function")
    seen: Set[str] = set()
    for function in functions:
        if function.name in seen:
            raise ValueError(
                f"'{path}': duplicate function name '{function.name}'")
        seen.add(function.name)
    return functions


def load_prompts(path: str) -> List[PromptItem]:
    """Load the natural-language prompts to process."""
    return parse_items(read_json(path), PromptItem, path)
