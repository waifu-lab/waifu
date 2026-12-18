from __future__ import annotations

import re
from dataclasses import dataclass, field
from random import Random
from typing import Sequence

from waifu.card.parser import CharacterBook, CharacterBookEntry


@dataclass
class LoreState:
    message_count: int = 0
    assistant_count: int = 0
    greeting: int = 0
    # 每個條目記錄最後一則持續啟用、冷卻中的訊息序號（含）。
    effects: dict[str, tuple[int, int]] = field(default_factory=dict)


def _regex_matches(pattern: str, flags: str, text: str) -> bool:
    if len(flags) != len(set(flags)) or not re.fullmatch(r"(?:[^/\\]|\\[\s\S])+", pattern):
        return False
    options = 0
    for flag, option in (("i", re.I), ("m", re.M), ("s", re.S)):
        if flag in flags:
            options |= option
    try:
        regex = re.compile(pattern, options)
    except (re.error, OverflowError):
        return False
    return (regex.match(text) if "y" in flags else regex.search(text)) is not None


def _matches(key: str, text: str, entry: CharacterBookEntry) -> bool:
    if not key:
        return False
    regex = re.fullmatch(r"/([\w\W]+?)/([gimsuy]*)", key)
    if regex:
        return _regex_matches(regex.group(1), regex.group(2), text)
    if entry.extensions.match_whole_words:
        return re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", text, 0 if entry.sensitive else re.I) is not None
    return key in text if entry.sensitive else key.casefold() in text.casefold()


def _keys_match(entry: CharacterBookEntry, text: str) -> bool:
    decorators = entry.decorators
    if any(_matches(key, text, entry) for key in decorators.exclude_keys):
        return False
    if entry.constant or decorators.activate:
        return True
    if not any(_matches(key, text, entry) for key in (*entry.keys, *decorators.additional_keys)):
        return False
    if not entry.selective or not entry.secondary_keys:
        return True
    matches = (_matches(key, text, entry) for key in entry.secondary_keys)
    logic = entry.extensions.selective_logic
    if logic == 0:
        return any(matches)
    if logic == 1:
        return not all(matches)
    if logic == 2:
        return not any(matches)
    return all(matches)


def _eligible(entry: CharacterBookEntry, state: LoreState) -> bool:
    rules = entry.decorators
    return (
        state.message_count >= (entry.extensions.delay or 0)
        and state.assistant_count >= rules.activate_only_after
        and state.assistant_count % rules.activate_only_every == 0
        and (rules.is_greeting is None or rules.is_greeting == state.greeting)
    )


def _active(entry: CharacterBookEntry, key: str, text: str, state: LoreState, rng: Random) -> bool:
    count = state.message_count
    if key in state.effects:
        sticky_until, cooldown_until = state.effects[key]
        if count <= sticky_until:
            return True
        if count <= cooldown_until:
            return False
        del state.effects[key]

    if not _eligible(entry, state) or not _keys_match(entry, text):
        return False
    ext = entry.extensions
    if ext.use_probability and ext.probability < 100 and rng.random() * 100 >= ext.probability:
        return False
    if ext.sticky or ext.cooldown:
        sticky_until = count + (ext.sticky or 0)
        state.effects[key] = (sticky_until, sticky_until + (ext.cooldown or 0))
    return True


def match_entries(
    book: CharacterBook,
    history_texts: Sequence[str],
    current_message: str,
    state: LoreState,
    rng: Random,
) -> list[CharacterBookEntry]:
    """Scan each depth once. The current message is always part of the scan."""
    texts: dict[int, str] = {}
    matched = []
    for index, entry in enumerate(book.entries):
        if not entry.enabled or not entry.content.strip() or entry.decorators.dont_activate:
            continue
        if entry.placement not in (0, 1, 4, 5, 6):
            continue
        depth = book.scan_window(entry)
        if depth not in texts:
            recent = history_texts[-depth:] if depth > 0 else []
            texts[depth] = "\n".join([*recent, current_message])
        key = str(entry.id if entry.id is not None else index)
        if _active(entry, key, texts[depth], state, rng):
            matched.append(entry)
    return sorted(matched, key=lambda entry: entry.insertion_order)
