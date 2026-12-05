#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   visualize.py                                         :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mny-aro- <mny-aro-@student.42antananarivo.   +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/05 11:37:12 by mny-aro-            #+#    #+#            #
#   Updated: 2026/12/05 12:29:42 by mny-aro-           ###   ########.fr      #
#                                                                             #
# ########################################################################### #


"""Visualization helpers for constrained decoding generation."""

from typing import Protocol


class DecodableModel(Protocol):
    """Define the model decoding interface."""

    def decode(self, token_ids: list[int]) -> str:
        """Decode a list of token IDs into a string."""
        ...


GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
RED = "\033[31m"
BOLD = "\033[1m"
RESET = "\033[0m"


def print_step(
    step: int,
    token_id: int,
    decoded: str,
    logit: float,
    valid_count: int,
) -> None:
    """Print a generation step with colors and info."""
    print(
        f"  {BOLD}Step {step + 1}{RESET}: "
        f"{GREEN}{decoded!r}{RESET} "
        f"({YELLOW}logit: {logit:.2f}{RESET}, "
        f"{CYAN}{valid_count} valid tokens{RESET})"
    )


def print_top_candidates(
    logits: list[float],
    vocab: dict[int, str],
    model: DecodableModel,
    n: int = 3,
) -> None:
    """Print the top-N candidate tokens by logit."""
    ranked = sorted(
        range(len(logits)),
        key=lambda i: logits[i],
        reverse=True,
    )[:n]
    print(f"  {BOLD}Top {n} candidates:{RESET}")
    for rank, tid in enumerate(ranked, 1):
        if tid in vocab:
            decoded = model.decode([tid])
            print(
                f"    #{rank} {decoded!r} "
                f"({YELLOW}logit: {logits[tid]:.2f}{RESET})"
            )


def print_summary(
    prompt: str,
    function_name: str,
    num_tokens: int,
    duration: float,
) -> None:
    """Print a summary for a processed prompt."""
    print(
        f"\n{BOLD}{'='*60}{RESET}\n"
        f"{BOLD}Prompt:{RESET} {prompt}\n"
        f"{BOLD}Function:{RESET} {GREEN}{function_name}{RESET}\n"
        f"{BOLD}Tokens generated:{RESET} {num_tokens}\n"
        f"{BOLD}Duration:{RESET} {duration:.2f}s\n"
        f"{BOLD}{'='*60}{RESET}\n"
    )
