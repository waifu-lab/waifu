import pytest

from waifu.card import (
    CardParser,
    CharacterBook,
    CharacterBookEntry,
    InvalidGreetingError,
    NormalizedCard,
    build_identity_prompt,
    build_world_info_sections,
    expand_macros,
    export_png,
    format_mes_example,
    match_world_info,
    select_greeting,
)

pytestmark = pytest.mark.unit


def test_expand_macros_case_insensitive():
    text = "{{char}} greets {{user}}, {{Char}} likes {{USER}} (\\1 safe)."
    assert expand_macros(text, char="Momiji", user="Alice\\1") == (
        "Momiji greets Alice\\1, Momiji likes Alice\\1 (\\1 safe)."
    )


def test_expand_macros_tavern_aliases():
    text = "<USER>: hi\n<BOT>: halt\n<char> waves at <user>"
    assert expand_macros(text, char="Momiji", user="Alice") == "Alice: hi\nMomiji: halt\nMomiji waves at Alice"


def test_identity_prompt_starts_with_roleplay_frame():
    prompt = build_identity_prompt(NormalizedCard(name="Momiji", description="A white wolf tengu."))
    assert prompt.startswith("## Roleplay\nWrite Momiji's next reply")
    assert "a narrator, a host or the world itself" in prompt
    assert "## Momiji\nA white wolf tengu." in prompt


def test_format_mes_example_converts_start_markers():
    raw = "<START>\n{{user}}: Hi!\n{{char}}: Hello!\n<start>\n{{user}}: Bye!\n{{char}}: See you!\n<START>\n   \n"
    assert format_mes_example(raw) == "{{user}}: Hi!\n{{char}}: Hello!\n\n{{user}}: Bye!\n{{char}}: See you!"


def test_identity_prompt_order_and_exclusions():
    card = NormalizedCard(
        name="Momiji",
        system_prompt="Stay in character as {{char}}.",
        description="{{char}} guards the mountain for {{user}}.",
        personality="Loyal and alert.",
        scenario="Patrolling the waterfall.",
        mes_example="<START>\n{{user}}: Who goes there?\n{{char}}: Halt!",
        first_mes="GREETING_SECRET",
        alternate_greetings=["ALT_GREETING_SECRET"],
        creator_notes="CREATOR_NOTES_SECRET",
        tags=["TAG_SECRET"],
        post_history_instructions="PHI_SECRET",
    )

    prompt = build_identity_prompt(card)
    assert "Stay in character as Momiji." in prompt
    assert "Momiji guards the mountain for User." in prompt
    assert "## Momiji's personality\nLoyal and alert." in prompt
    assert "Patrolling the waterfall." in prompt
    assert "## Example dialogue\nUser: Who goes there?\nMomiji: Halt!" in prompt

    # Verify ordering: system_prompt < description < personality < scenario < mes_example
    positions = [
        prompt.index("Stay in character"),
        prompt.index("Momiji guards the mountain"),
        prompt.index("## Momiji's personality"),
        prompt.index("Patrolling the waterfall"),
        prompt.index("## Example dialogue"),
    ]
    assert positions == sorted(positions)

    for forbidden in ("GREETING_SECRET", "ALT_GREETING_SECRET", "CREATOR_NOTES_SECRET", "TAG_SECRET", "PHI_SECRET"):
        assert forbidden not in prompt


def test_world_info_matching_rules():
    book = CharacterBook(
        name="Lore",
        scan_depth=2,
        entries=[
            CharacterBookEntry(
                id=1,
                name="constant",
                content="Always active.",
                constant=True,
                insertion_order=20,
                position="before_char",
            ),
            CharacterBookEntry(
                id=2,
                name="disabled",
                keys=["sword"],
                content="Disabled entry.",
                enabled=False,
                insertion_order=1,
            ),
            CharacterBookEntry(
                id=3,
                name="primary_before",
                keys=["Sword"],
                content="Sharp blade.",
                insertion_order=10,
                position="before_char",
            ),
            CharacterBookEntry(
                id=4,
                name="case_sensitive_miss",
                keys=["SWORD"],
                content="Case sensitive miss.",
                case_sensitive=True,
                insertion_order=5,
            ),
            CharacterBookEntry(
                id=5,
                name="case_sensitive_hit",
                keys=["Shrine"],
                content="Case sensitive hit.",
                case_sensitive=True,
                insertion_order=15,
                position="after_char",
            ),
            CharacterBookEntry(
                id=6,
                name="selective_hit",
                keys=["forest"],
                secondary_keys=["mist"],
                selective=True,
                content="Misty forest.",
                insertion_order=5,
                position="after_char",
            ),
            CharacterBookEntry(
                id=7,
                name="selective_miss",
                keys=["forest"],
                secondary_keys=["volcano"],
                selective=True,
                content="Volcanic forest.",
                insertion_order=5,
                position="after_char",
            ),
            CharacterBookEntry(
                id=8,
                name="outside_depth",
                keys=["ancient"],
                content="Too old to match.",
                insertion_order=1,
            ),
        ],
    )

    # scan_depth=2 scans only the last 2 history messages ("Shrine", "forest") + current ("sword in mist")
    history = ["ancient relic", "visiting the Shrine", "entering the forest"]
    before, after = match_world_info(book, history, "holding a sword in the mist")

    assert [e.name for e in before] == ["primary_before", "constant"]
    assert [e.name for e in after] == ["selective_hit", "case_sensitive_hit"]

    card = NormalizedCard(name="Momiji", character_book=book)
    sections = build_world_info_sections(card, history, "holding a sword in the mist", user="Alice")
    assert sections == ["Sharp blade.\n\nAlways active.", "Misty forest.\n\nCase sensitive hit."]


def test_select_greeting_and_errors():
    card = NormalizedCard(
        name="Momiji",
        first_mes="Hi {{user}}, I am {{char}}.",
        alternate_greetings=["Alt greeting for {{user}}!"],
    )
    assert select_greeting(card, None, user="Alice") == "Hi Alice, I am Momiji."
    assert select_greeting(card, 0, user="Alice") == "Hi Alice, I am Momiji."
    assert select_greeting(card, 1, user="Alice") == "Alt greeting for Alice!"

    with pytest.raises(InvalidGreetingError):
        select_greeting(card, 2, user="Alice")
    with pytest.raises(InvalidGreetingError):
        select_greeting(card, -1, user="Alice")


def test_png_export_round_trip(tmp_dir):
    card = NormalizedCard(
        name="Momiji Inubashiri",
        description="Wolf tengu guard.",
        personality="Diligent",
        scenario="Youkai Mountain",
        first_mes="Halt, {{user}}!",
        mes_example="<START>\n{{user}}: Hi\n{{char}}: Hello",
        creator_notes="Test card",
        system_prompt="Be concise.",
        post_history_instructions="Remember your duty.",
        alternate_greetings=["Good day, {{user}}."],
        tags=["touhou", "tengu"],
        creator="tester",
        character_version="1.2",
        character_book=CharacterBook(
            name="Mountain Lore",
            scan_depth=6,
            token_budget=500,
            recursive_scanning=False,
            entries=[
                CharacterBookEntry(
                    id=1,
                    name="Waterfall",
                    comment="Main landmark",
                    keys=["waterfall", "river"],
                    secondary_keys=["mist"],
                    content="The Nine Heavens Waterfall.",
                    enabled=True,
                    constant=False,
                    selective=True,
                    insertion_order=42,
                    case_sensitive=True,
                    position="after_char",
                )
            ],
        ),
        extensions={"custom_app": {"mood": "alert"}},
    )

    exported = export_png(card)
    out_path = tmp_dir / "momiji.png"
    out_path.write_bytes(exported)

    parsed = CardParser().load(out_path)
    assert parsed.to_v2_data() == card.to_v2_data()

    # Re-export using the previously exported PNG as avatar base (replaces existing chara chunk cleanly)
    card2 = card.model_copy(update={"description": "Updated guard."})
    re_exported = export_png(card2, avatar_bytes=exported)
    out_path2 = tmp_dir / "momiji2.png"
    out_path2.write_bytes(re_exported)
    parsed2 = CardParser().load(out_path2)
    assert parsed2.to_v2_data() == card2.to_v2_data()
