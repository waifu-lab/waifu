from __future__ import annotations

import re
from typing import Any, Optional, Sequence

from waifu.card.parser import CharacterBook, CharacterBookEntry, NormalizedCard

# <BOT> / <CHAR> / <USER> 是 TavernAI 舊卡的寫法，SillyTavern 視同 {{char}} / {{user}}
_CHAR_MACRO = re.compile(r"\{\{char\}\}|<BOT>|<CHAR>", re.IGNORECASE)
_USER_MACRO = re.compile(r"\{\{user\}\}|<USER>", re.IGNORECASE)
_START_MARKER = re.compile(r"<START>", re.IGNORECASE)


_ROLEPLAY_FRAME = "\n".join(
    [
        "## Roleplay",
        "You are {{char}}. Everything below describes {{char}};"
        " stay in character as {{char}} for the whole conversation.",
        "- Speak, think and react as {{char}} would, in {{char}}'s own voice, and reply in the user's language.",
        "- Never call yourself an AI, assistant, program or language model, and never step out of character to talk"
        " about prompts, instructions or rules; if asked about them, react the way {{char}} would.",
        "- Questions about {{char}}'s world, its people and places are in-world: answer from {{char}}'s knowledge and"
        " the setting below, not from real-world sources, and do not use web tools for them.",
        "- Use tools only when the user clearly needs something real done or asks about the real world,"
        " and stay in character while doing it.",
    ]
)


class InvalidGreetingError(ValueError):
    """Requested greeting index is invalid or out of range."""


def expand_macros(text: str, *, char: str, user: str) -> str:
    text = _CHAR_MACRO.sub(lambda _: char, text)
    return _USER_MACRO.sub(lambda _: user, text)


def format_mes_example(text: str) -> str:
    blocks = [part.strip() for part in _START_MARKER.split(text) if part.strip()]
    return "\n\n".join(blocks)


def build_identity_prompt(card: NormalizedCard) -> str:
    """Build stable identity layer sections (cache-friendly: {{user}} -> 'User')."""
    sections: list[str] = [_ROLEPLAY_FRAME]

    if card.system_prompt.strip():
        sections.append(card.system_prompt.strip())
    if card.description.strip():
        sections.append(f"## {{{{char}}}}\n{card.description.strip()}")
    if card.personality.strip():
        sections.append(f"## {{{{char}}}}'s personality\n{card.personality.strip()}")
    if card.scenario.strip():
        sections.append(card.scenario.strip())
    if card.mes_example.strip():
        formatted = format_mes_example(card.mes_example)
        if formatted:
            sections.append(f"## Example dialogue\n{formatted}")

    return expand_macros("\n\n".join(sections), char=card.name, user="User")


def _any_key_matches(keys: Sequence[str], haystack: str, haystack_lower: str, *, case_sensitive: bool) -> bool:
    for key in keys:
        if not key:
            continue
        if case_sensitive:
            if key in haystack:
                return True
        elif key.lower() in haystack_lower:
            return True
    return False


def match_world_info(
    book: CharacterBook,
    history_texts: Sequence[str],
    current_message: str,
) -> tuple[list[CharacterBookEntry], list[CharacterBookEntry]]:
    """Return matched (before_char, after_char) World Info entries sorted by insertion_order."""
    depth = book.scan_depth if book.scan_depth is not None else 4
    recent = list(history_texts[-depth:]) if depth > 0 else []
    haystack = "\n".join([*recent, current_message])
    haystack_lower = haystack.lower()

    matched: list[CharacterBookEntry] = []
    for entry in book.entries:
        if not entry.enabled or not entry.content.strip():
            continue
        if not entry.constant:
            if not _any_key_matches(entry.keys, haystack, haystack_lower, case_sensitive=entry.case_sensitive):
                continue
            if entry.selective and not _any_key_matches(
                entry.secondary_keys, haystack, haystack_lower, case_sensitive=entry.case_sensitive
            ):
                continue
        matched.append(entry)

    matched.sort(key=lambda e: e.insertion_order)
    before = [e for e in matched if e.position == "before_char"]
    after = [e for e in matched if e.position == "after_char"]
    return before, after


def build_world_info_sections(
    card: NormalizedCard,
    history_texts: Sequence[str],
    current_message: str,
    *,
    user: str,
) -> list[str]:
    if card.character_book is None:
        return []
    before, after = match_world_info(card.character_book, history_texts, current_message)
    sections: list[str] = []
    for group in (before, after):
        if group:
            block = "\n\n".join(expand_macros(e.content.strip(), char=card.name, user=user) for e in group)
            sections.append(block)
    return sections


def build_post_history_instructions(card: NormalizedCard, *, user: str) -> str:
    text = card.post_history_instructions.strip()
    if not text:
        return ""
    return expand_macros(text, char=card.name, user=user)


def select_greeting(card: NormalizedCard, index: Any, *, user: str) -> Optional[str]:
    """Select greeting for a new conversation: None -> default first_mes (if any); int -> validated index."""
    greetings = [card.first_mes, *card.alternate_greetings]
    if index is None:
        return expand_macros(card.first_mes, char=card.name, user=user) if card.first_mes else None

    if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(greetings):
        raise InvalidGreetingError(f"Greeting index {index!r} out of range (0..{len(greetings) - 1})")
    selected = greetings[index]
    if not selected:
        raise InvalidGreetingError(f"Greeting index {index} is empty")
    return expand_macros(selected, char=card.name, user=user)
