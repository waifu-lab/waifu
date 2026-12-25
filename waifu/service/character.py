import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, cast

from waifu_types.services import CharacterConfig

from waifu.card import PNG_SIGNATURE, CardImporter, CharacterManager, NormalizedCard, export_png
from waifu.store.models import Character, Relationship
from waifu.store.repositories.character import CharacterRepository, RelationshipRepository
from waifu_types import CharacterInfo, MemoryMode


class CharacterNotFoundError(LookupError):
    pass


class CharacterConflictError(ValueError):
    pass


@dataclass
class CardImportResult:
    name: str
    source_path: Path
    character_dir: Path
    card_path: Path
    avatar_path: Optional[Path]
    status: str
    character_id: Optional[str] = None


class CharacterService:
    def __init__(
        self,
        char_repo: CharacterRepository,
        rel_repo: RelationshipRepository,
        manager: CharacterManager,
        card_importer: CardImporter,
        config_service: CharacterConfig,
        on_memory_change: Callable[[], None] = lambda: None,
    ) -> None:
        self._chars = char_repo
        self._rels = rel_repo
        self._manager = manager
        self._card_importer = card_importer
        self._config = config_service
        self._on_memory_change = on_memory_change

    def active_name(self) -> Optional[str]:
        return self._config.get("character") or None

    def list_all(self) -> List[Character]:
        return self._chars.list_all()

    def list_available_characters(self) -> List[str]:
        names = {cast(str, char.name) for char in self._chars.list_all()}
        names.update(self._manager.list_characters())
        return sorted(names)

    def get(self, id: str) -> Optional[Character]:
        return self._chars.get(id)

    def load_for_conversation(self, name: str | None) -> tuple[NormalizedCard | None, CharacterInfo | None]:
        card = self._manager.load_card(name) if name is not None else None
        if card is None:
            return None, None
        row = self._ensure_db_row(card.name)
        return card, CharacterInfo(name=card.name, memory_mode=cast(MemoryMode, row.memory_mode))

    def list_summaries(self) -> List[Dict[str, Any]]:
        for name in self._manager.list_characters():
            if self._chars.get_by_name(name) is None and self._manager.load_card(name) is not None:
                self._ensure_db_row(name)

        active = self.active_name()
        items: List[Dict[str, Any]] = []
        for row in self._chars.list_all():
            name = cast(str, row.name)
            card = self._manager.load_card(name)
            if card is None:
                continue
            items.append(
                {
                    "id": str(row.id),
                    "name": name,
                    "memory_mode": row.memory_mode,
                    "live2d_dir": row.live2d_dir,
                    "avatar_url": self._avatar_url(str(row.id), name),
                    "tags": list(card.tags),
                    "creator": card.creator,
                    "character_version": card.character_version,
                    "description_preview": card.description[:200],
                    "active": name == active,
                }
            )
        return items

    def get_detail(self, id: str) -> Dict[str, Any]:
        row = self._require_row(id)
        name = cast(str, row.name)
        card = self._manager.load_card(name)
        if card is None:
            raise CharacterNotFoundError(f"Character '{name}' card not found.")
        return self._format_detail(row, card)

    def get_active_detail(self) -> Optional[Dict[str, Any]]:
        name = self.active_name()
        if name is None:
            return None
        card = self._manager.load_card(name)
        if card is None:
            return None
        row = self._ensure_db_row(name)
        return self._format_detail(row, card)

    def create_from_card(self, data: Dict[str, Any]) -> Dict[str, Any]:
        card = NormalizedCard.from_v2_data(data)
        name = self._normalize_character_name(card.name)
        card.name = name
        if self._chars.get_by_name(name) is not None or self._manager.character_dir(name).exists():
            raise CharacterConflictError(f"Character '{name}' already exists.")

        card_path = self._manager.save_card(name, card)
        live2d_dir = self._manager.character_dir(name) / "live2d"
        row = self._chars.create(name, str(card_path), None, str(live2d_dir))
        return self._format_detail(row, card)

    def update_from_card(
        self, id: str, data: Dict[str, Any] | None, *, memory_mode: MemoryMode | None = None
    ) -> Dict[str, Any]:
        if data is None:
            self._chars.update(id, memory_mode=memory_mode)
            self._on_memory_change()
            return self.get_detail(id)
        row = self._require_row(id)
        old_name = cast(str, row.name)
        card = NormalizedCard.from_v2_data(data)
        new_name = self._normalize_character_name(card.name)
        card.name = new_name
        was_active = old_name == self.active_name()

        if new_name != old_name:
            if self._chars.get_by_name(new_name) is not None:
                raise CharacterConflictError(f"Character '{new_name}' already exists.")
            self._manager.rename_character(old_name, new_name)

        card_path = self._manager.save_card(new_name, card)
        char_dir = self._manager.character_dir(new_name)
        avatar_path = self._manager.get_avatar(new_name)
        self._chars.update(
            id,
            name=new_name,
            memory_mode=memory_mode if memory_mode is not None else row.memory_mode,
            soul_path=str(card_path),
            avatar_path=str(avatar_path) if avatar_path else None,
            live2d_dir=str(char_dir / "live2d"),
        )
        updated = self._require_row(id)
        if updated.memory_mode != row.memory_mode:
            self._on_memory_change()
        if was_active:
            self._config.set("character", new_name)
        return self._format_detail(updated, card)

    def delete(self, id: str) -> None:
        row = self._require_row(id)
        name = cast(str, row.name)
        was_active = name == self.active_name()
        self._chars.delete(id)
        self._manager.delete_character(name)
        self._on_memory_change()
        if was_active:
            self._config.set("character", None)

    def activate(self, ref: str) -> Character:
        name = self.resolve_character_name(ref)
        if self._manager.load_card(name) is None:
            raise CharacterNotFoundError(f"Character '{name}' card not found.")
        row = self._ensure_db_row(name)
        self._config.set("character", name)
        return row

    def deactivate(self) -> None:
        self._config.set("character", None)

    def get_avatar_path(self, id: str) -> Path:
        row = self._require_row(id)
        avatar = self._manager.get_avatar(cast(str, row.name))
        if avatar is None:
            raise FileNotFoundError(f"Character '{row.name}' has no avatar.")
        return avatar

    def set_avatar(self, id: str, data: bytes) -> Path:
        row = self._require_row(id)
        if not data.startswith(PNG_SIGNATURE):
            raise ValueError("Avatar must be a PNG image.")
        avatar_path = self._manager.save_avatar(cast(str, row.name), data)
        self._chars.update(id, avatar_path=str(avatar_path))
        return avatar_path

    def export_card(self, id: str, fmt: str) -> tuple[bytes, str, str]:
        row = self._require_row(id)
        name = cast(str, row.name)
        card = self._manager.load_card(name)
        if card is None:
            raise CharacterNotFoundError(f"Character '{name}' card not found.")

        if fmt == "json":
            content = json.dumps(card.to_v2_dict(), ensure_ascii=False, indent=2).encode("utf-8")
            return content, "application/json", f"{name}.json"
        if fmt == "png":
            avatar = self._manager.get_avatar(name)
            avatar_bytes = avatar.read_bytes() if avatar is not None else None
            if avatar_bytes is not None and not avatar_bytes.startswith(PNG_SIGNATURE):
                avatar_bytes = None
            return export_png(card, avatar_bytes), "image/png", f"{name}.png"
        raise ValueError(f"Unsupported export format: {fmt}")

    def get_relationship(self, character_id: str, user_id: str, display_name: str) -> Relationship:
        return self._rels.get_or_create(character_id, user_id, display_name)

    def update_relationship(self, character_id: str, user_id: str, **fields) -> None:
        self._rels.update(character_id, user_id, **fields)
        self._on_memory_change()

    def list_relationships(self, character_id: str) -> List[Relationship]:
        return self._rels.list_by_character(character_id)

    def get_relationship_detail(self, character_id: str, user_id: str) -> Optional[Relationship]:
        return self._rels.get(character_id, user_id)

    def import_card(self, path: str | Path, *, overwrite: bool = False) -> CardImportResult:
        card = self._card_importer.load(Path(path))
        return self._materialize_card(card, overwrite=overwrite)

    def sync_card(self, path: str | Path) -> CardImportResult:
        return self.import_card(path, overwrite=True)

    def import_all_cards(
        self, *, overwrite: bool = False
    ) -> tuple[list[CardImportResult], list[tuple[Path, Exception]]]:
        results: list[CardImportResult] = []
        errors: list[tuple[Path, Exception]] = []
        for path in self._card_importer.scan():
            try:
                card = self._card_importer.load(path)
                results.append(self._materialize_card(card, overwrite=overwrite))
            except Exception as exc:
                errors.append((path, exc))
        return results, errors

    def sync_all_cards(self) -> tuple[list[CardImportResult], list[tuple[Path, Exception]]]:
        return self.import_all_cards(overwrite=True)

    def resolve_character_name(self, ref: str) -> str:
        raw = ref.strip()
        if not raw:
            raise ValueError("Character name is required.")

        row = self._chars.get(raw)
        if row is not None:
            return cast(str, row.name)

        row = self._chars.get_by_name(raw)
        if row is not None:
            return cast(str, row.name)

        if raw in self._manager.list_characters():
            return raw

        raise CharacterNotFoundError(f"Character '{ref}' not found.")

    def _require_row(self, id: str) -> Character:
        row = self._chars.get(id)
        if row is None:
            raise CharacterNotFoundError(f"Character '{id}' not found.")
        return row

    def _ensure_db_row(self, name: str) -> Character:
        row = self._chars.get_by_name(name)
        if row is not None:
            return row
        char_dir = self._manager.ensure_character_dir(name)
        card_path = char_dir / "card.json"
        soul_path = card_path if card_path.exists() else char_dir / "soul.md"
        avatar_path = self._manager.get_avatar(name)
        live2d_dir = char_dir / "live2d"
        return self._chars.create(
            name,
            str(soul_path),
            str(avatar_path) if avatar_path else None,
            str(live2d_dir),
        )

    def _avatar_url(self, char_id: str, name: str) -> Optional[str]:
        return f"/characters/{char_id}/avatar" if self._manager.get_avatar(name) is not None else None

    def _format_detail(self, row: Character, card: NormalizedCard) -> Dict[str, Any]:
        char_id = str(row.id)
        name = cast(str, row.name)
        return {
            "id": char_id,
            "name": name,
            "memory_mode": row.memory_mode,
            "live2d_dir": row.live2d_dir,
            "avatar_url": self._avatar_url(char_id, name),
            "active": name == self.active_name(),
            "card": card.to_v2_data(),
        }

    def _materialize_card(self, card: NormalizedCard, *, overwrite: bool) -> CardImportResult:
        name = self._normalize_character_name(card.name)
        card.name = name
        existing = self._chars.get_by_name(name)
        char_dir = self._manager.ensure_character_dir(name)
        card_path = char_dir / "card.json"
        source_path = card.source_path or card_path

        if existing is not None and card_path.exists() and not overwrite:
            avatar = self._manager.get_avatar(name)
            return CardImportResult(
                name=name,
                source_path=source_path,
                character_dir=char_dir,
                card_path=card_path,
                avatar_path=avatar,
                status="skipped",
                character_id=str(existing.id),
            )

        self._manager.save_card(name, card)
        avatar_path = self._sync_avatar(card, char_dir)
        live2d_dir = char_dir / "live2d"

        if existing is None:
            row = self._chars.create(
                name,
                str(card_path),
                str(avatar_path) if avatar_path else None,
                str(live2d_dir),
            )
            status = "created"
        else:
            self._chars.update(
                str(existing.id),
                soul_path=str(card_path),
                avatar_path=str(avatar_path) if avatar_path else existing.avatar_path,
                live2d_dir=str(live2d_dir),
            )
            row = self._require_row(str(existing.id))
            status = "updated"

        if name == self.active_name():
            self._config.set("character", name)

        return CardImportResult(
            name=name,
            source_path=source_path,
            character_dir=char_dir,
            card_path=card_path,
            avatar_path=avatar_path,
            status=status,
            character_id=str(row.id),
        )

    @staticmethod
    def _normalize_character_name(name: str) -> str:
        cleaned = re.sub(r'[<>:"/\\\\|?*]', "_", name).strip().strip(".")
        if not cleaned:
            raise ValueError("Card name is empty after sanitization.")
        return cleaned

    @staticmethod
    def _sync_avatar(card: NormalizedCard, char_dir: Path) -> Optional[Path]:
        if card.source_format != "png" or card.source_path is None:
            return None
        avatar_path = char_dir / "avatar.png"
        shutil.copy2(card.source_path, avatar_path)
        return avatar_path
