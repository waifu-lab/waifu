import base64
import json
from random import Random
from unittest.mock import Mock

import pytest
from conftest import make_request

from waifu.agent.context import ContextBuilder
from waifu.card import (
    ActiveCharacter,
    CardParser,
    CharacterBook,
    CharacterBookEntry,
    NormalizedCard,
    build_identity_prompt,
    build_post_history_instructions,
    expand_macros,
    export_png,
    select_greeting,
)
from waifu.card.lorebook import LoreState, match_entries
from waifu.card.parser import PNG_SIGNATURE, _pack_png_chunk
from waifu.card.prompt import MacroExpander
from waifu.config import ContextConfig
from waifu.gateway.session import Session
from waifu_types import (
    AssistantMessage,
    HookContext,
    SystemMessage,
    ToolCall,
    ToolCallFunction,
    ToolMessage,
    UserMessage,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("count", "depth", "window"), [(1, 2, 20), (2, 3, 20), (2, 2, 20), (2, 2, 2)])
async def test_depth_injection_precedes_the_entire_tool_call_group(count, depth, window):
    builder = ContextBuilder(
        ContextConfig(history_strategy="sliding", max_history_messages=window),
        char_repo=Mock(),
        rel_repo=Mock(),
        active_character=ActiveCharacter(),
        plan_store=Mock(),
        conversation_store=Mock(),
        paths=Mock(),
    )
    calls = [ToolCall(id=str(i), function=ToolCallFunction(name="lookup", arguments="{}")) for i in range(count)]
    previous = UserMessage(content=[{"type": "text", "text": "look up"}])
    assistant = AssistantMessage(tool_calls=calls)
    results = [ToolMessage(tool_call_id=call.id, content="result") for call in calls]
    history = [previous, assistant, *results]
    ctx = HookContext(request=make_request("next", conversation_id="chat"), session=Session("chat"), messages=history)
    note = SystemMessage(content="lore")
    cm = builder.build_context_manager(ctx, [(depth, note)])
    prefix = [] if window == 2 else [previous]
    assert await cm.prepare() == [*prefix, note, assistant, *results, cm.history[-1]]
    assert cm.history[:-1] == history


def _match(entry, text, *, history=(), state=None, rng=None):
    book = CharacterBook(scan_depth=1, entries=[entry])
    return bool(match_entries(book, history, text, state or LoreState(), rng or Random(0)))


def test_st_defaults_and_legacy_position():
    entry = CharacterBookEntry(
        position="before_char",
        case_sensitive=True,
        extensions={
            "position": None,
            "role": None,
            "case_sensitive": None,
            "match_whole_words": None,
            "useProbability": None,
            "selectiveLogic": None,
            "sticky": None,
            "vendor": None,
        },
    )
    ext = entry.extensions
    assert (entry.placement, entry.depth, entry.role, entry.sensitive) == (0, 4, "system", True)
    assert (ext.probability, ext.use_probability, ext.selective_logic) == (100, True, 0)
    assert (ext.sticky, ext.cooldown, ext.delay, ext.scan_depth) == (None, None, None, None)
    assert not ext.match_whole_words and not entry.use_regex
    assert entry.model_dump()["extensions"]["vendor"] is None
    assert CharacterBookEntry(extensions=None).placement == 1
    assert CharacterBookEntry(position="before_char", extensions={"position": 1}).placement == 1


@pytest.mark.parametrize(
    ("key", "text", "hit"),
    [
        (r"/^cat\d+$/gimu", "earlier\nCAT42", True),
        (r"/cat.*end/s", "cat\nend", True),
        (r"/cat/i", "SCATTER", True),
        (r"/cat/", "CAT", False),
        (r"/cat/y", "a cat", False),
        (r"/cat/y", "cat!", True),
        (r"/a\/b/", "a/b", True),
        (r"/a/b/", "a/b", False),
        (r"/[/", "/[/", False),
        (r"/cat/ii", "cat", False),
        (r"/cat/z", "/cat/z", True),
    ],
)
def test_regex_key(key, text, hit):
    entry = CharacterBookEntry(
        keys=[key], content="hit", extensions={"case_sensitive": True, "match_whole_words": True}
    )
    assert _match(entry, text) is hit


def test_case_word_boundaries_and_individual_depth():
    assert _match(CharacterBookEntry(content="hit", keys=["山"]), "高山流水")
    entry = CharacterBookEntry(content="hit", keys=["cat"], extensions={"match_whole_words": True})
    assert not _match(entry, "scattered")
    assert _match(entry, "CAT!")
    entry = CharacterBookEntry(content="hit", keys=["Moon"], extensions={"scan_depth": 2, "case_sensitive": True})
    assert _match(entry, "", history=["Moon", "sun"])
    assert not _match(entry, "moon")
    override = CharacterBookEntry(content="@@scan_depth 0\nhit", keys=["Moon"], extensions={"scan_depth": 2})
    assert not _match(override, "sun", history=["Moon"])
    assert _match(override, "moon")


@pytest.mark.parametrize(
    ("logic", "expected"),
    [(0, [False, True, True]), (1, [True, True, False]), (2, [True, False, False]), (3, [False, False, True])],
)
def test_selective_logic(logic, expected):
    entry = CharacterBookEntry(
        content="hit", keys=["a"], selective=True, secondary_keys=["b", "c"], extensions={"selectiveLogic": logic}
    )
    assert [_match(entry, text) for text in ("a", "ab", "abc")] == expected
    assert not _match(entry, "bc")


def test_decorators_and_fallbacks():
    prefix = (
        "@@unknown foo\n@@@additional_keys cat,dog\n@@additional_keys kitten\n@@@dont_activate\n"
        "@@exclude_keys bird\n@@instruct_start abc\n@@@depth 2\n@@role assistant\n"
    )
    entry = CharacterBookEntry(content=prefix + "line\n@@keep", keys=["lion"])
    assert entry.content == "line\n@@keep"
    assert (entry.placement, entry.depth, entry.role) == (4, 2, "assistant")
    assert all(_match(entry, key) for key in ("cat", "dog", "kitten", "lion"))
    assert not _match(entry, "cat bird")
    assert _match(CharacterBookEntry(content="@@activate\nhit"), "")
    assert not _match(CharacterBookEntry(content="@@dont_activate\nhit", constant=True), "")


def test_delay_and_assistant_gates_use_full_counts_even_with_short_history():
    entry = CharacterBookEntry(
        content="@@activate_only_after 4\n@@activate_only_every 2\n@@is_greeting 1\n@@activate\nhit",
        extensions={"delay": 9},
    )
    assert not _match(entry, "", state=LoreState(8, 4, 1))
    assert not _match(entry, "", state=LoreState(9, 2, 1))
    assert not _match(entry, "", state=LoreState(11, 5, 1))
    assert not _match(entry, "", state=LoreState(9, 4, 0))
    assert _match(entry, "", state=LoreState(9, 4, 1), history=["summary"])


@pytest.mark.parametrize("constant", [False, True])
def test_probability_is_rolled_only_after_matching(constant):
    rng = Mock(spec=Random)
    rng.random.side_effect = [0.5, 0.49]
    entry = CharacterBookEntry(content="hit", constant=constant, keys=["cat"], extensions={"probability": 50})
    if not constant:
        assert not _match(entry, "dog", rng=rng)
    assert not _match(entry, "cat", rng=rng)
    assert _match(entry, "cat", rng=rng)
    entry.extensions.use_probability = False
    assert _match(entry, "cat", rng=rng)
    entry.extensions.use_probability = True
    entry.extensions.probability = 100
    assert _match(entry, "cat", rng=rng)
    assert rng.random.call_count == 2


@pytest.mark.parametrize("entry_id", [None, 0, "river"])
def test_sticky_then_cooldown_in_message_units(entry_id):
    rng = Mock(spec=Random)
    rng.random.side_effect = [0.1, 0.3]
    entry = CharacterBookEntry(
        id=entry_id, content="hit", keys=["rain"], extensions={"sticky": 2, "cooldown": 2, "probability": 50}
    )
    state = LoreState(1)
    assert _match(entry, "rain", state=state, rng=rng)
    assert state.effects == {str(entry_id if entry_id is not None else 0): (3, 5)}
    for count in (2, 3):
        state.message_count = count
        assert _match(entry, "sun", state=state, rng=rng)
    for count in (4, 5):
        state.message_count = count
        assert not _match(entry, "rain", state=state, rng=rng)
    assert rng.random.call_count == 1
    state.message_count = 6
    assert _match(entry, "rain", state=state, rng=rng)
    assert rng.random.call_count == 2


def test_card_macros_and_prefer_character_prompt():
    rng = Mock(spec=Random)
    rng.choice.side_effect = ["blue", "red,green"]
    rng.randint.side_effect = [4, 8]
    macros = MacroExpander(rng)
    card = NormalizedCard(
        name="File",
        nickname="World",
        system_prompt="Host {{pick:red,blue}} {{char}}",
        first_mes="<bot> <char> {{pick:red,blue}} {{user}}",
        post_history_instructions="{{original}} {{char}}",
    )
    assert select_greeting(card, 0, user="A", macros=macros) == "World World blue A"
    assert build_identity_prompt(card, macros=macros) == "Host blue World"
    assert build_post_history_instructions(card, user="A", macros=macros) == "World"
    text = r"{{random:red\,green,blue}} {{roll:6}} {{roll:d8}} {{// A}}{{hidden_key:B}}{{comment: C}}{{reverse:abc}}"
    assert expand_macros(text, char="World", user="A", macros=macros) == "red,green 4 8 cba"
    rng.choice.assert_called_with(["red,green", "blue"])
    assert [call.args for call in rng.randint.call_args_list] == [(1, 6), (1, 8)]
    card.system_prompt = "Before {{original}} After"
    assert build_identity_prompt(card) == "Before " + build_identity_prompt(NormalizedCard(name="World")) + " After"


def test_ccv3_priority_and_export(tmp_dir):
    extensions = {
        "position": 4,
        "depth": 1,
        "role": 2,
        "useProbability": False,
        "probability": 70,
        "selectiveLogic": 3,
        "sticky": 3,
        "cooldown": 4,
        "delay": 5,
        "group": "animals",
        "exclude_recursion": True,
        "prevent_recursion": True,
        "delay_until_recursion": 2,
        "vendor": {"key": 5},
    }
    content = "@@unknown 1\r\n@@@scan_depth 3\r\n@@activate\r\ntext"
    data = {
        "name": "World",
        "nickname": "Sky",
        "extensions": {"depth_prompt": {"prompt": "{{char}}"}, "custom": 7},
        "character_book": {"entries": [{"content": content, "extensions": extensions, "use_regex": True}]},
    }
    v3 = {"spec": "chara_card_v3", "spec_version": "3.0", "data": data}
    base = export_png(NormalizedCard(name="Old"))
    chunk = _pack_png_chunk(b"tEXt", b"ccv3\x00" + base64.b64encode(json.dumps(v3).encode()))
    path = tmp_dir / "both.png"
    path.write_bytes(PNG_SIGNATURE + chunk + base[len(PNG_SIGNATURE) :])
    card = CardParser().load(path)
    assert (card.name, card.nickname) == ("World", "Sky")
    assert (card.depth_prompt.depth, card.depth_prompt.role) == (4, "system")
    entry = card.character_book.entries[0]
    assert entry.content == "text"
    assert entry.use_regex and entry.scan_depth == 3 and entry.extensions.group == "animals"
    assert (entry.placement, entry.role, entry.depth) == (4, "assistant", 1)
    output = card.to_v2_dict()["data"]
    exported = output["character_book"]["entries"][0]
    assert exported["extensions"] == extensions
    assert exported["content"] == content
    assert output["extensions"] == data["extensions"]
    path.write_bytes(export_png(card, path.read_bytes()))
    assert CardParser().load(path).to_v2_data() == output
    exported["content"] = "@@depth 0\nchanged"
    edited = NormalizedCard.from_v2_data(output).character_book.entries[0]
    assert (edited.content, edited.depth) == ("changed", 0)
