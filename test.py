#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __init__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/20 19:45:33 by mny-aro-            #+#    #+#            #
#   Updated: 2026/11/24 21:26:48 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Call me maybe: function calling tool using constrained decoding."""
#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   json_prefix.py                                       :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/26 16:21:30 by mny-aro-            #+#    #+#            #
#   Updated: 2026/11/30 18:32:21 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Prefix validators for JSON scalar values used by constrained decoding."""

import json
import re

NUMBER_PREFIX = re.compile(
    r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?"
)


def is_valid_number_prefix(value: str) -> bool:

    """Return whether value is an incomplete or complete JSON number prefix."""

    value = value.lstrip(" \t\r\n")
    return bool(NUMBER_PREFIX.fullmatch(value)) or value in ("", "-")


def is_valid_string_prefix(value: str) -> bool:

    """Return whether value is an incomplete or complete JSON string."""

    value = value.lstrip(" \t\r\n")
    if not value:
        return True
    if value[0] != '"':
        return False
    escaped = False
    unicode_digits = 0
    for index, char in enumerate(value[1:], start=1):
        if unicode_digits:
            if char not in "0123456789abcdefABCDEF":
                return False
            unicode_digits -= 1
        elif escaped:
            if char not in '"\\/bfnrtu':
                return False
            if char == "u":
                unicode_digits = 4
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            return not value[index + 1:].strip(" \t\r\n")
        elif ord(char) < 32:
            return False
    return True


def is_valid_boolean_prefix(value: str) -> bool:

    """Return whether value can still become a JSON boolean."""

    value = value.lstrip(" \t\r\n")
    return any(literal.startswith(value) for literal in ("true", "false"))


def scalar_before_separator(value: str, param_type: str) -> str | None:

    """Return a complete typed JSON scalar followed by an object separator."""

    start = len(value) - len(value.lstrip())
    try:
        scalar, end = json.JSONDecoder().raw_decode(value, start)
    except json.JSONDecodeError:
        return None
    expected_type = {
        "number": (int, float),
        "string": (str,),
        "boolean": (bool,),
    }[param_type]
    if not isinstance(scalar, expected_type):
        return None
    if param_type == "number" and isinstance(scalar, bool):
        return None
    remainder = value[end:].lstrip(" \t\r\n")
    if not remainder or remainder[0] not in ",}":
        return None
    if remainder[1:].strip(" \t\r\n"):
        return None
    return value[:end]
#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/20 19:45:29 by mny-aro-            #+#    #+#            #
#   Updated: 2026/11/30 21:09:03 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""The architect that parse the arguments ,
   process the prompts, and write the output"""

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import InputPrompt, OutputResult
from .schema import generate_function_call, load_functions
from .vocab import load_vocab


def main() -> int:

    """Main entry point: parse args, process prompts, write output."""

    parser = argparse.ArgumentParser(
        description="Function calling tool using constrained decoding."
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="Path to functions definition JSON file.",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="Path to input prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
        help="Path to output JSON file.",
    )

    args = parser.parse_args()

    functions = load_functions(args.functions_definition)
    if not functions:
        print("Error: no valid function definitions were loaded")
        return 1

    try:
        with open(args.input, "r", encoding="utf-8") as input_file:
            raw_prompts = json.load(input_file)
    except (OSError, json.JSONDecodeError) as err:
        print(f"Error reading prompts from {args.input}: {err}")
        return 1

    if not isinstance(raw_prompts, list):
        print(
            f"Error reading prompts from {args.input}: "
            "expected a JSON array"
        )
        return 1

    prompts: list[InputPrompt] = []
    input_errors = 0
    for index, item in enumerate(raw_prompts):
        try:
            prompts.append(InputPrompt.model_validate(item))
        except ValidationError as err:
            print(f"Skipping invalid prompt at index {index}: {err}")
            input_errors += 1

    if not prompts:
        status = _write_results(args.output, [])
        return status or int(input_errors > 0)

    try:
        from llm_sdk.llm_sdk import Small_LLM_Model

        model = Small_LLM_Model(device="cpu")
        vocab = load_vocab(model)
    except Exception as err:
        print(f"Error loading Qwen model or vocabulary: {err}")
        return 1

    results: list[dict[str, Any]] = []
    failed_prompts = input_errors
    for prompt_data in prompts:
        try:
            call = generate_function_call(
                model, vocab, functions, prompt_data.prompt
            )
            result = OutputResult(
                prompt=prompt_data.prompt,
                name=call["name"],
                parameters=call["parameters"],
            )
            results.append(result.model_dump())
        except Exception as err:
            print(f"Error processing prompt {prompt_data.prompt!r}: {err}")
            failed_prompts += 1

    status = _write_results(args.output, results)
    if status:
        return status
    if failed_prompts:
        print(
            f"Wrote {len(results)} successful result(s); "
            f"{failed_prompts} prompt(s) failed."
        )
        return 1
    return 0


def _write_results(path: str, results: list[dict[str, Any]]) -> int:

    """Write all generated results as strict JSON."""

    output_path = Path(path)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(results, output_file, indent=2, allow_nan=False)
    except (OSError, ValueError) as err:
        print(f"Error writing output to {path}: {err}")
        return 1

    print(f"Output written to {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[!] Program interrupted by user.")
        raise SystemExit(130)
#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   models.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/22 20:05:17 by mny-aro-            #+#    #+#            #
#   Updated: 2026/12/01 08:26:48 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from typing import Any, Literal, Protocol
from pydantic import BaseModel, Field


class EncodedInput(Protocol):

    """Minimal tokenizer output interface used by the decoder."""

    def tolist(self) -> list[list[int]]:

        """Return the encoded token IDs as nested Python lists."""


class LLMModel(Protocol):

    """Public model operations required by constrained decoding."""

    def encode(self, text: str) -> EncodedInput:

        """Encode text into model input IDs."""

    def decode(self, ids: list[int]) -> str:

        """Decode token IDs into text."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:

        """Return next-token logits for the supplied token IDs."""


class VocabularyModel(LLMModel, Protocol):

    """Model operations required to load its vocabulary."""

    def get_path_to_vocab_file(self) -> str:

        """Return the path to the model's vocabulary file."""

 
class ParameterDef(BaseModel):

    """Definition of a single function parameter."""

    type: Literal["number", "string", "boolean", "integer", "bool"] = Field(
        description="Parameter type"
    )


class FunctionDef(BaseModel):

    """Definition of a callable function."""

    name: str
    description: str
    parameters: dict[str, ParameterDef] = Field(default_factory=dict)
    returns: dict[str, str] = Field(default_factory=dict)


class InputPrompt(BaseModel):

    """A single input prompt from the test file."""

    prompt: str


class OutputResult(BaseModel):

    """A single output function call result."""

    prompt: str
    name: str
    parameters: dict[str, Any]
#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   prompts.py                                           :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/26 16:22:30 by mny-aro-            #+#    #+#            #
#   Updated: 2026/11/30 18:57:24 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Prompt construction for function and argument selection."""


def chat_prompt(instruction: str, request: str) -> str:

    """Format a prompt for the supplied Qwen chat model."""

    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )


def arguments_prompt(
    function_name: str,
    description: str,
    user_request: str,
    parameters: dict[str, str],
) -> str:

    """Describe a function's complete input object and argument roles."""

    parameter_names = list(parameters)
    prompt = (
        f"Function {function_name}: {description}\n"
        "Arguments in order: "
        + ", ".join(
            f"{name} ({parameter_type})"
            for name, parameter_type in parameters.items()
        )
        + "\n"
        f"Request: {user_request}\n"
        "Return exactly these arguments as a JSON object, not the "
        "transformed result. Every value is a function input. For neutral "
        "argument names, map request values to arguments in order. Do not "
        "invent, normalize, or transform inputs."
    )
    roles: list[str] = []
    for name in parameter_names:
        lower_name = name.lower()
        if "regex" in lower_name or "pattern" in lower_name:
            roles.append(
                f"{name} is a Python regex matching the feature requested; "
                "write it without slash delimiters. It is a reusable "
                "pattern, not the actual matched text or feature name. "
                "When the feature is one character from a set, match every "
                "member of that set."
            )
        elif "replacement" in lower_name:
            roles.append(
                f"{name} is the literal inserted at each match; use the "
                "replacement specified by the request, not the match. "
                "When a symbol is named, return its glyph once rather than "
                "its English name. A symbol is one literal character."
            )
        elif "source" in lower_name:
            roles.append(
                f"{name} is the exact original text; copy it unchanged."
            )
        elif "name" in lower_name:
            roles.append(
                f"{name} is the person or entity named by the request; "
                "preserve its spelling and capitalization."
            )
    if roles:
        prompt += " Argument roles: " + " ".join(roles)
    if len(parameter_names) > 1:
        prompt += (
            " For neutral names, map request values to arguments in the "
            "listed order. Do not invent or transform inputs."
        )
    if any(param_type == "number" for param_type in parameters.values()):
        prompt += (
            " Generic example: for add(left, right) and 'add 7 and 9', "
            "left is 7 and right is 9. Return input numbers, not results."
        )
    if any(param_type == "string" for param_type in parameters.values()):
        if not roles:
            prompt += (
                " Generic example: for reverse(text) and 'reverse moss', "
                "text is \"moss\"."
            )
    return prompt
#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   schema.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/26 13:10:41 by mny-aro-            #+#    #+#            #
#   Updated: 2026/12/01 17:49:04 by mny-aro-           ###   ########.fr      #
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

VERBOSE = os.environ.get("VERBOSE", "") == "1"


def _ranked_tokens(logits: list[float], vocab: dict[int, str]) -> list[int]:

    """Return valid vocabulary IDs from the highest logit to the lowest."""

    ids = [token for token in vocab if 0 <= token < len(logits)]
    return sorted(ids, key=logits.__getitem__, reverse=True)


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
            print(f"Step {step + 1}: {model.decode([token])!r}")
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
        raise ValueError(f"Generated invalid JSON value: {result!r}") from err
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
            print(f"Name step {step + 1}: {name!r}")
        if name in function_names:
            return name
    return model.decode(generated)


def load_functions(path: str) -> dict[str, dict[str, Any]]:

    """Load and validate function definitions from a JSON array."""

    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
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
                raise ValueError(f"duplicate function name: {definition.name}")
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
            value = int(value)
        elif original_type == "number":
            value = float(value)

        if original_type == "string" and not isinstance(value, str):
            raise ValueError(f"Invalid string argument {param_name!r}")
        if original_type == "boolean" and not isinstance(value, bool):
            raise ValueError(f"Invalid boolean argument {param_name!r}")
        parameters[param_name] = value
        object_prefix += json.dumps(value, ensure_ascii=False)
    return {"name": name, "parameters": parameters}
#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   validator.py                                         :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/20 19:47:38 by mny-aro-            #+#    #+#            #
#   Updated: 2026/11/26 13:11:14 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import json


def is_valid_json(s: str) -> bool:
    """Return True if s is valid complete JSON, False otherwise."""
    try:
        json.loads(s)
        return True
    except json.JSONDecodeError:
        return False
#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   vocab.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/11/20 19:48:49 by mny-aro-            #+#    #+#            #
#   Updated: 2026/11/26 09:51:16 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from __future__ import annotations

import json
import os

from .models import VocabularyModel

VERBOSE = os.environ.get("VERBOSE", "") == "1"


def load_vocab(model: VocabularyModel) -> dict[int, str]:

    """Load vocab with DECODED strings (handles special chars correctly).

    Uses model.decode() for each token to get the actual string,
    not the raw vocab.json representation.
    """

    vocab_path = model.get_path_to_vocab_file()
    with open(vocab_path, "r", encoding="utf-8") as f:
        raw_vocab = json.load(f)

    decoded: dict[int, str] = {}
    total = len(raw_vocab)
    for i, (token_str, token_id) in enumerate(raw_vocab.items()):
        decoded[token_id] = model.decode([token_id])
        if VERBOSE and i % 10000 == 0:
            print(f"Decoding vocab: {i}/{total}")

    return decoded
