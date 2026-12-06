#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   schema.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/26 13:10:41 by mny-aro-            #+#    #+#            #
#   Updated: 2026/12/06 16:51:21 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Function selection, argument extraction, and constrained JSON values."""

from __future__ import annotations

import json
import math
import os
from json import JSONDecodeError
from typing import Any

from pydantic import ValidationError

from .models import FunctionDef, LLMModel
from .json_prefix import (
    is_valid_boolean_prefix,
    is_valid_number_prefix,
    is_valid_string_prefix,
    scalar_before_separator,
)
from .prompts import arguments_prompt, chat_prompt
from .validator import is_valid_json
from .visualize import print_step, print_top_candidates

VERBOSE = os.environ.get("VERBOSE", "") == "1"


def reject_duplicates(
    pairs: list[tuple[str, Any]]
) -> dict[str, Any]:
    """Reject duplicate keys when parsing JSON objects."""
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key!r}")
        result[key] = value

    return result


def _ranked_tokens(logits: list[float], vocab: dict[int, str]) -> list[int]:
    """Return valid vocabulary IDs from highest logit to lowest."""
    ids = [token for token in vocab if 0 <= token < len(logits)]
    return sorted(ids, key=logits.__getitem__, reverse=True)


def validate_parameters(
    parameters: dict[str, Any],
    definition: dict[str, Any],
) -> None:
    """Validate parameter names and types against the function definition."""

    expected = definition.get("parameters", {})

    expected_keys = set(expected.keys())
    actual_keys = set(parameters.keys())

    if actual_keys != expected_keys:
        raise ValueError(
            f"Invalid parameters: expected {expected_keys}, "
            f"received {actual_keys}"
        )

    for name, parameter_info in expected.items():
        expected_type = parameter_info["type"]
        value = parameters[name]

        if expected_type in ("number", "float"):
            valid = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            )
        elif expected_type == "integer":
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif expected_type == "string":
            valid = isinstance(value, str)
        elif expected_type in ("boolean", "bool"):
            valid = isinstance(value, bool)
        else:
            raise ValueError(f"Unsupported type: {expected_type}")

        if not valid:
            raise ValueError(
                f"Invalid type for parameter {name!r}: "
                f"expected {expected_type}"
            )


def generate_parameter_value(
    model: LLMModel,
    vocab: dict[int, str],
    prompt: str,
    param_type: str,
    max_tokens: int = 128,
    assistant_prefix: str = "",
) -> str:
    """Generate one JSON scalar while masking tokens that violate its type."""
    if param_type == "integer":
        param_type = "number"

    if param_type == "bool":
        param_type = "boolean"

    validators = {
        "number": is_valid_number_prefix,
        "string": is_valid_string_prefix,
        "boolean": is_valid_boolean_prefix,
    }
    if param_type not in validators:
        raise ValueError(f"Unsupported parameter type: {param_type!r}")

    ids = model.encode(
        chat_prompt(
            "Fill the function arguments from the request.",
            prompt,
        ) + assistant_prefix
    ).tolist()[0]
    generated: list[int] = []

    for step in range(max_tokens):
        logits = model.get_logits_from_input_ids(ids)
        prefix = model.decode(generated)
        ranked = _ranked_tokens(logits, vocab)
        if param_type == "number" and generated and ranked:
            try:
                complete_number = json.loads(prefix)
            except JSONDecodeError:
                complete_number = None
            if (
                isinstance(complete_number, (int, float))
                and not isinstance(complete_number, bool)
            ):
                next_prefix = model.decode(generated + [ranked[0]])
                if (
                    next_prefix == prefix
                    or not is_valid_number_prefix(next_prefix)
                ):
                    break
        valid_set: set[int] = set()
        for token_id in vocab:
            candidate = model.decode(generated + [token_id])
            if candidate != prefix and (
                validators[param_type](candidate)
                or scalar_before_separator(candidate, param_type) is not None
            ):
                valid_set.add(token_id)

        if not valid_set:
            if param_type == "number":
                try:
                    value = json.loads(prefix)
                except JSONDecodeError:
                    value = None
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    break
            raise ValueError(f"No valid token for {param_type} value")

        masked_logits: list[float] = [
            logits[j]
            if j in valid_set
            else float('-inf')
            for j in range(len(logits))
        ]

        token = masked_logits.index(max(masked_logits))
        generated.append(token)
        ids.append(token)
        prefix = model.decode(generated)

        if VERBOSE:
            print_step(
                step, token, model.decode([token]),
                logits[token], len(valid_set)
            )
            print_top_candidates(logits, vocab, model, n=3)
        if scalar_before_separator(prefix, param_type) is not None:
            break
        if param_type == "string":
            try:
                if isinstance(json.loads(prefix), str):
                    break
            except JSONDecodeError:
                pass
        elif param_type == "boolean" and prefix in ("true", "false"):
            break
        elif param_type == "number":
            try:
                json.loads(prefix)
            except JSONDecodeError:
                continue
            greedy = _ranked_tokens(logits, vocab)
            if not greedy or not validators[param_type](
                model.decode(generated + [greedy[0]])
            ):
                break

    generated_text = model.decode(generated)
    result = (
        scalar_before_separator(generated_text, param_type)
        or generated_text
    )
    if not is_valid_json(result):
        raise ValueError(f"Generated invalid JSON value: {result!r}")
    try:
        value = json.loads(result)
    except JSONDecodeError as err:
        raise ValueError(
            f"Generated invalid JSON value: {result!r}"
        ) from err
    expected_type = {
        "number": (int, float),
        "string": (str,),
        "boolean": (bool,),
    }[param_type]
    if isinstance(value, bool) and param_type == "number":
        raise ValueError("Generated boolean where a number was required")
    if not isinstance(value, expected_type):
        raise ValueError(f"Generated value does not match {param_type}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Generated a non-finite number")
    return result


def generate_function_name(
    model: LLMModel,
    vocab: dict[int, str],
    prompt: str,
    function_names: list[str],
    max_tokens: int = 20,
) -> str:
    """Use model logits to select a valid function name token by token."""
    ids = model.encode(prompt).tolist()[0]
    generated: list[int] = []
    for step in range(max_tokens):
        logits = model.get_logits_from_input_ids(ids)
        prefix = model.decode(generated)
        valid_set: set[int] = set()
        for token_id in vocab:
            candidate = model.decode(generated + [token_id])
            if candidate != prefix and any(
                name.startswith(candidate) for name in function_names
            ):
                valid_set.add(token_id)

        if not valid_set:
            break

        masked_logits: list[float] = [
            logits[j] if j in valid_set else float('-inf')
            for j in range(len(logits))
        ]
        token = masked_logits.index(max(masked_logits))
        generated.append(token)
        ids.append(token)
        name = model.decode(generated)
        if VERBOSE:
            print_step(
                step, token, name, logits[token], len(valid_set)
            )
        if name in function_names:
            return name
    return model.decode(generated)


def load_functions(path: str) -> dict[str, dict[str, Any]]:
    """Load and validate function definitions from a JSON array."""
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file, object_pairs_hook=reject_duplicates)
        if not isinstance(data, list):
            raise ValueError("function definitions must be a JSON array")
    except (OSError, JSONDecodeError, ValueError) as err:
        print(f"Error loading functions: {err}")
        return {}

    functions: dict[str, dict[str, Any]] = {}
    for item in data:
        try:
            definition = FunctionDef.model_validate(item)
            if definition.name in functions:
                raise ValueError(
                    f"duplicate function name: {definition.name}"
                )
            functions[definition.name] = definition.model_dump()
        except (ValidationError, ValueError) as err:
            print(f"Skipping invalid function definition: {err}")
    return functions


def generate_function_call(
    model: LLMModel,
    vocab: dict[int, str],
    functions: dict[str, dict[str, Any]],
    user_request: str,
) -> dict[str, Any]:
    """Select a function with the LLM and build validated typed arguments."""
    if not functions:
        raise ValueError("No function definitions were provided")

    choices = "\n".join(
        f"- {name}: {definition['description']}"
        for name, definition in functions.items()
    )
    prompt = chat_prompt(
        "Choose the best matching function. Return only its exact name.",
        f"Available functions:\n{choices}\nRequest: {user_request}",
    )
    name = generate_function_name(model, vocab, prompt, list(functions))
    if name not in functions:
        raise ValueError(f"Model selected invalid function name: {name!r}")

    definition = functions[name]
    parameters: dict[str, Any] = {}
    parameter_types = {
        parameter_name: parameter_info["type"]
        for parameter_name, parameter_info in definition.get(
            "parameters", {}
        ).items()
    }
    value_prompt = arguments_prompt(
        name,
        definition["description"],
        user_request,
        parameter_types,
    )
    object_prefix = "{"
    for param_name, param_info in definition.get("parameters", {}).items():
        original_type = param_info["type"]
        if original_type == "bool":
            original_type = "boolean"
        gen_type = (
            "number"
            if original_type in ("integer", "float")
            else original_type
        )

        if parameters:
            object_prefix += ", "
        object_prefix += f"{json.dumps(param_name)}: "
        value = json.loads(
            generate_parameter_value(
                model,
                vocab,
                value_prompt,
                gen_type,
                assistant_prefix=object_prefix,
            )
        )
        if gen_type == "number" and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ValueError(f"Invalid number argument {param_name!r}")

        if original_type == "integer":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not value.is_integer()
                if isinstance(value, float)
                else isinstance(value, bool) or not isinstance(value, int)
            ):
                raise ValueError(f"Invalid integer argument {param_name!r}")
            value = int(value)
        elif original_type == "number":
            value = float(value)

        if original_type == "string" and not isinstance(value, str):
            raise ValueError(f"Invalid string argument {param_name!r}")
        if original_type == "boolean" and not isinstance(value, bool):
            raise ValueError(f"Invalid boolean argument {param_name!r}")
        parameters[param_name] = value
        object_prefix += json.dumps(value, ensure_ascii=False)
    validate_parameters(parameters, definition)
    return {"name": name, "parameters": parameters}
