"""Pydantic models shared by the whole project."""

from typing import Dict, Union

from pydantic import BaseModel, Field, field_validator

SUPPORTED_TYPES = ("number", "integer", "string", "boolean")


class ParameterSpec(BaseModel):
    """Type description of one function parameter."""

    type: str

    @field_validator("type")
    @classmethod
    def check_type(cls, value: str) -> str:
        """Reject parameter types the decoder cannot generate."""
        if value not in SUPPORTED_TYPES:
            raise ValueError(
                f"unsupported parameter type '{value}' "
                f"(supported: {', '.join(SUPPORTED_TYPES)})")
        return value


class ReturnSpec(BaseModel):
    """Return type of a function (informational only)."""

    type: str


class FunctionDefinition(BaseModel):
    """One callable function described in functions_definition.json."""

    name: str = Field(min_length=1)
    description: str
    parameters: Dict[str, ParameterSpec]
    returns: ReturnSpec


class PromptItem(BaseModel):
    """One natural-language request from the tests file."""

    prompt: str


class FunctionCall(BaseModel):
    """The result written to the output file for one prompt."""

    prompt: str
    name: str
    parameters: Dict[str, Union[bool, int, float, str]]
