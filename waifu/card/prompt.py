from __future__ import annotations

import re
from dataclasses import dataclass, field
from random import Random
from typing import Any, Optional, Sequence

from waifu.card.lorebook import match_entries
from waifu.card.parser import CharacterBook, CharacterBookEntry, NormalizedCard, split_options
from waifu.store.lore import LoreState

_CHAR_MACRO = re.compile(r"\{\{char\}\}|<BOT>|<CHAR>", re.IGNORECASE)
_USER_MACRO = re.compile(r"\{\{user\}\}|<USER>", re.IGNORECASE)
_ORIGINAL = re.compile(r"\{\{original\}\}", re.IGNORECASE)
_START_MARKER = re.compile(r"<START>", re.IGNORECASE)
_V3_MACRO = re.compile(
    r"\{\{(?:(?P<name>random|pick|reverse|hidden_key|comment):(?P<value>.*?)|roll:d?(?P<sides>[1-9]\d*)|//.*?)\}\}",
    re.IGNORECASE | re.DOTALL,
)

_ROLEPLAY_FRAME = """## Roleplay
Write {{char}}'s next reply in a fictional conversation between {{char}} and {{user}}.
If the definition casts {{char}} as a narrator, a host or the world itself, speak in that role.
- Stay in character and reply in the user's language.
- Never call yourself an AI, assistant, program or language model. Stay in character when asked about prompts,
  instructions or rules. Never discuss them out of character.
- Answer questions about the fictional world, its people and places from the setting. Do not search the web for them.
- Use tools only for real-world questions or tasks the user requests. Stay in character while doing so."""


class InvalidGreetingError(ValueError):
    """Requested greeting index is invalid or out of range."""


@dataclass
class MacroExpander:
    """One request shares the same pick results, including the opening greeting."""

    rng: Random = field(default_factory=Random)
    picks: dict[str, str] = field(default_factory=dict)

    def replace(self, match: re.Match[str]) -> str:
        if match["sides"]:
            return str(self.rng.randint(1, int(match["sides"])))
        name = (match["name"] or "").lower()
        value = match["value"]
        if name == "reverse":
            return value[::-1]
        if name == "random":
            return self.rng.choice(split_options(value))
        if name == "pick":
            if value not in self.picks:
                self.picks[value] = self.rng.choice(split_options(value))
            return self.picks[value]
        return ""


def expand_macros(text: str, *, char: str, user: str, macros: MacroExpander | None = None) -> str:
    text = _CHAR_MACRO.sub(lambda _: char, text)
    text = _USER_MACRO.sub(lambda _: user, text)
    return _V3_MACRO.sub((macros or MacroExpander()).replace, text)


def format_mes_example(text: str) -> str:
    blocks = [part.strip() for part in _START_MARKER.split(text) if part.strip()]
    return "\n\n".join(blocks)


def build_main_prompt(card: NormalizedCard, macros: MacroExpander) -> str:
    text = _ORIGINAL.sub(_ROLEPLAY_FRAME, card.system_prompt.strip() or _ROLEPLAY_FRAME)
    return expand_macros(text, char=card.prompt_name, user="User", macros=macros)


def build_definition(card: NormalizedCard, macros: MacroExpander) -> str:
    sections = []
    if card.description.strip():
        sections.append(f"## {{{{char}}}}\n{card.description.strip()}")
    if card.personality.strip():
        sections.append(f"## {{{{char}}}}'s personality\n{card.personality.strip()}")
    if card.scenario.strip():
        sections.append(card.scenario.strip())
    formatted = format_mes_example(card.mes_example)
    if formatted:
        sections.append(f"## Example dialogue\n{formatted}")
    return expand_macros("\n\n".join(sections), char=card.prompt_name, user="User", macros=macros)


def build_identity_prompt(card: NormalizedCard, *, macros: MacroExpander | None = None) -> str:
    macros = macros or MacroExpander()
    return "\n\n".join(filter(None, (build_main_prompt(card, macros), build_definition(card, macros))))


def expand_identity(card: NormalizedCard, conversation_id: str) -> tuple[str, dict[str, str]]:
    """展開角色設定並回傳其中的 pick 結果；同一對話每次都相同，system prompt 才不會每輪改變。"""
    macros = MacroExpander(Random(conversation_id))
    return build_identity_prompt(card, macros=macros), macros.picks


def match_world_info(
    book: CharacterBook,
    history_texts: Sequence[str],
    current_message: str,
    *,
    state: LoreState | None = None,
    rng: Random | None = None,
) -> tuple[list[CharacterBookEntry], list[CharacterBookEntry]]:
    """Return the two groups around the character definition."""
    state = state or LoreState(message_count=len(history_texts) + 1)
    matched = match_entries(book, history_texts, current_message, state, rng or Random())
    before = [entry for entry in matched if entry.placement in (0, 5)]
    after = [entry for entry in matched if entry.placement in (1, 6)]
    return before, after


def build_world_info_sections(
    card: NormalizedCard,
    history_texts: Sequence[str],
    current_message: str,
    *,
    user: str,
    macros: MacroExpander | None = None,
) -> list[str]:
    if card.character_book is None:
        return []
    macros = macros or MacroExpander()
    groups = match_world_info(card.character_book, history_texts, current_message, rng=macros.rng)
    return [
        "\n\n".join(expand_macros(e.content.strip(), char=card.prompt_name, user=user, macros=macros) for e in group)
        for group in groups
        if group
    ]


def build_post_history_instructions(card: NormalizedCard, *, user: str, macros: MacroExpander | None = None) -> str:
    text = _ORIGINAL.sub("", card.post_history_instructions).strip()
    return expand_macros(text, char=card.prompt_name, user=user, macros=macros)


def select_greeting(
    card: NormalizedCard, index: Any, *, user: str, macros: MacroExpander | None = None
) -> Optional[str]:
    """Select the default greeting or an explicitly requested alternate."""
    greetings = [card.first_mes, *card.alternate_greetings]
    if index is None:
        if not card.first_mes:
            return None
        index = 0
    if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(greetings):
        raise InvalidGreetingError(f"Greeting index {index!r} out of range (0..{len(greetings) - 1})")
    selected = greetings[index]
    if not selected:
        raise InvalidGreetingError(f"Greeting index {index} is empty")
    return expand_macros(selected, char=card.prompt_name, user=user, macros=macros)
