import json
import shutil
from pathlib import Path
from typing import List, Optional

from waifu.card.parser import CardParser, NormalizedCard


class CharacterManager:
    """
    ```
    characters/
    └── {character_name}/
        ├── card.json
        ├── soul.md       # legacy fallback when card.json is absent
        ├── avatar.png
        └── live2d/
    ```
    """

    def __init__(self, characters_dir: Path) -> None:
        self._characters_dir = characters_dir
        self._parser = CardParser()

    def character_dir(self, character_name: str) -> Path:
        return self._characters_dir / character_name

    def load_card(self, character_name: str) -> Optional[NormalizedCard]:
        char_dir = self._characters_dir / character_name
        card_path = char_dir / "card.json"
        if card_path.exists():
            return self._parser.load(card_path)
        soul_path = char_dir / "soul.md"
        if soul_path.exists():
            return NormalizedCard(
                source_path=soul_path,
                source_format="soul",
                spec="chara_card_v2",
                spec_version="2.0",
                name=character_name,
                description=soul_path.read_text(encoding="utf-8"),
            )
        return None

    def save_card(self, character_name: str, card: NormalizedCard) -> Path:
        char_dir = self.ensure_character_dir(character_name)
        card_path = char_dir / "card.json"
        card_path.write_text(json.dumps(card.to_v2_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return card_path

    def save_avatar(self, character_name: str, data: bytes) -> Path:
        char_dir = self.ensure_character_dir(character_name)
        avatar_path = char_dir / "avatar.png"
        avatar_path.write_bytes(data)
        return avatar_path

    def rename_character(self, old_name: str, new_name: str) -> Path:
        old_dir = self._characters_dir / old_name
        new_dir = self._characters_dir / new_name
        if new_dir.exists():
            raise FileExistsError(f"Character directory '{new_name}' already exists.")
        if old_dir.exists():
            old_dir.rename(new_dir)
        else:
            self.ensure_character_dir(new_name)
        return new_dir

    def delete_character(self, character_name: str) -> None:
        char_dir = self._characters_dir / character_name
        if char_dir.exists():
            shutil.rmtree(char_dir)

    def list_characters(self) -> List[str]:
        if not self._characters_dir.exists():
            return []
        return sorted(d.name for d in self._characters_dir.iterdir() if d.is_dir())

    def ensure_character_dir(self, character_name: str) -> Path:
        char_dir = self._characters_dir / character_name
        char_dir.mkdir(parents=True, exist_ok=True)
        (char_dir / "live2d").mkdir(exist_ok=True)
        return char_dir

    def get_avatar(self, character_name: str) -> Optional[Path]:
        char_dir = self._characters_dir / character_name
        for ext in ("png", "jpg", "jpeg", "webp"):
            path = char_dir / f"avatar.{ext}"
            if path.exists():
                return path
        return None
