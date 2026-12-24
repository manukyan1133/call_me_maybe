"""Write the results file."""

import json
import os
from typing import List

from .models import FunctionCall


def write_calls(calls: List[FunctionCall], path: str) -> None:
    """Save the function calls as a JSON array, creating folders."""
    text = json.dumps([call.model_dump() for call in calls],
                      indent=2, ensure_ascii=False)
    try:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text + "\n")
    except OSError as error:
        raise ValueError(f"cannot write '{path}': {error.strerror}") from None
