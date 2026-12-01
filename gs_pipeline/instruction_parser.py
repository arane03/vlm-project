"""Parsing for the constrained movement-instruction language."""

from __future__ import annotations

import re
from dataclasses import dataclass


class InstructionParseError(ValueError):
    """Raised when a prompt does not match the supported instruction grammar."""


@dataclass(frozen=True)
class MovementInstruction:
    """Structured form of ``Move <target> <relation> <reference>.``"""

    target: str
    relation: str
    reference: str


_RELATION_ALIASES = {
    "toward": "toward",
    "towards": "toward",
    "away from": "away_from",
    "next to": "next_to",
    "left of": "left_of",
    "right of": "right_of",
    "on top of": "on_top",
    "above": "above",
    "below": "below",
}

# Longer phrases must be attempted first so that a shorter phrase cannot consume
# part of a multiword relation.
_RELATION_PATTERN = "|".join(
    re.escape(value) for value in sorted(_RELATION_ALIASES, key=len, reverse=True)
)
_INSTRUCTION_PATTERN = re.compile(
    rf"^\s*move\s+(?P<target>.+?)\s+"
    rf"(?P<relation>{_RELATION_PATTERN})\s+"
    rf"(?P<reference>.+?)\s*[.]?\s*$",
    flags=re.IGNORECASE,
)
_LEADING_DETERMINER = re.compile(r"^(?:the|a|an)\s+", flags=re.IGNORECASE)


def _clean_object_phrase(value: str) -> str:
    value = " ".join(value.split())
    value = _LEADING_DETERMINER.sub("", value)
    if not value:
        raise InstructionParseError("object phrases must not be empty")
    return value


def parse_movement_instruction(prompt: str) -> MovementInstruction:
    """Parse one instruction from the project's deliberately narrow grammar.

    Supported prompts have the form ``Move <object 1> <relation> <object 2>.``
    The first object is always the target and the second is always the spatial
    reference. Articles are removed to produce cleaner downstream CLIP queries.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise InstructionParseError("instruction must be a non-empty string")

    match = _INSTRUCTION_PATTERN.fullmatch(prompt)
    if match is None:
        supported = ", ".join(_RELATION_ALIASES)
        raise InstructionParseError(
            "expected 'Move <object 1> <direction> <object 2>'; "
            f"supported directions: {supported}"
        )

    relation_text = " ".join(match.group("relation").lower().split())
    return MovementInstruction(
        target=_clean_object_phrase(match.group("target")),
        relation=_RELATION_ALIASES[relation_text],
        reference=_clean_object_phrase(match.group("reference")),
    )
