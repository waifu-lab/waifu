from __future__ import annotations

import base64
import hashlib
import json
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SUPPORTED_SUFFIXES = {".png", ".json", ".yml", ".yaml", ".charx"}


class CardError(Exception):
    pass


class UnsupportedFormatError(CardError):
    pass


class CardParseError(CardError):
    pass


class CharacterBookEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    keys: list[str] = Field(default_factory=list)
    secondary_keys: list[str] = Field(default_factory=list)
    content: str = ""
    enabled: bool = True
    constant: bool = False
    selective: bool = False
    insertion_order: int = 100
    case_sensitive: bool = False
    position: Literal["before_char", "after_char"] = "before_char"
    name: str = ""
    comment: str = ""
    id: int | str | None = None

    @field_validator("keys", "secondary_keys", mode="before")
    @classmethod
    def _normalize_keys(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(x) for x in value]
        return [str(value)]

    @field_validator("case_sensitive", "constant", "selective", mode="before")
    @classmethod
    def _normalize_bool_false(cls, value: Any) -> bool:
        return False if value is None else bool(value)

    @field_validator("enabled", mode="before")
    @classmethod
    def _normalize_enabled(cls, value: Any) -> bool:
        return True if value is None else bool(value)

    @field_validator("position", mode="before")
    @classmethod
    def _normalize_position(cls, value: Any) -> str:
        if value in ("before_char", "after_char"):
            return value
        return "before_char"

    @field_validator("name", "comment", "content", mode="before")
    @classmethod
    def _normalize_str(cls, value: Any) -> str:
        return "" if value is None else str(value)


class CharacterBook(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = ""
    scan_depth: Optional[int] = None
    token_budget: Optional[int] = None
    recursive_scanning: bool = False
    entries: list[CharacterBookEntry] = Field(default_factory=list)

    @field_validator("name", mode="before")
    @classmethod
    def _normalize_name(cls, value: Any) -> str:
        return "" if value is None else str(value)

    @field_validator("recursive_scanning", mode="before")
    @classmethod
    def _normalize_recursive(cls, value: Any) -> bool:
        return False if value is None else bool(value)

    @field_validator("entries", mode="before")
    @classmethod
    def _normalize_entries(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, dict):
            return list(value.values())
        return list(value)


class NormalizedCard(BaseModel):
    source_path: Optional[Path] = None
    source_format: Literal["png", "json", "yaml", "charx", "soul"] = "json"
    spec: str = "chara_card_v2"
    spec_version: str | None = "2.0"

    name: str
    description: str = ""
    personality: str = ""
    scenario: str = ""
    first_mes: str = ""
    mes_example: str = ""

    creator_notes: str = ""
    system_prompt: str = ""
    post_history_instructions: str = ""
    alternate_greetings: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    creator: str = ""
    character_version: str = ""
    character_book: Optional[CharacterBook] = None
    extensions: dict[str, Any] = Field(default_factory=dict)

    raw: dict[str, Any] = Field(default_factory=dict, repr=False)

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        if isinstance(value, str):
            return [x.strip() for x in value.split(",") if x.strip()]
        return [str(value).strip()]

    @field_validator("alternate_greetings", mode="before")
    @classmethod
    def normalize_alt_greetings(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(x) for x in value]
        if isinstance(value, str):
            return [value]
        return [str(value)]

    @field_validator("extensions", mode="before")
    @classmethod
    def normalize_extensions(cls, value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, dict) else {}

    def to_v2_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "personality": self.personality,
            "scenario": self.scenario,
            "first_mes": self.first_mes,
            "mes_example": self.mes_example,
            "creator_notes": self.creator_notes,
            "system_prompt": self.system_prompt,
            "post_history_instructions": self.post_history_instructions,
            "alternate_greetings": list(self.alternate_greetings),
            "tags": list(self.tags),
            "creator": self.creator,
            "character_version": self.character_version,
            "character_book": self.character_book.model_dump() if self.character_book is not None else None,
            "extensions": dict(self.extensions),
        }

    def to_v2_dict(self) -> dict[str, Any]:
        return {
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": self.to_v2_data(),
        }

    @classmethod
    def from_v2_data(
        cls,
        data: dict[str, Any],
        *,
        source_path: Optional[Path] = None,
        source_format: Literal["png", "json", "yaml", "charx", "soul"] = "json",
        spec: str = "chara_card_v2",
        spec_version: str | None = "2.0",
        raw: Optional[dict[str, Any]] = None,
    ) -> NormalizedCard:
        book_raw = data.get("character_book")
        book = CharacterBook.model_validate(book_raw) if book_raw is not None else None
        return cls(
            source_path=source_path,
            source_format=source_format,
            spec=spec,
            spec_version=spec_version,
            name=str(data.get("name", "")).strip(),
            description=str(data.get("description") or ""),
            personality=str(data.get("personality") or ""),
            scenario=str(data.get("scenario") or ""),
            first_mes=str(data.get("first_mes") or ""),
            mes_example=str(data.get("mes_example") or ""),
            creator_notes=str(data.get("creator_notes") or ""),
            system_prompt=str(data.get("system_prompt") or ""),
            post_history_instructions=str(data.get("post_history_instructions") or ""),
            alternate_greetings=data.get("alternate_greetings", []),
            tags=data.get("tags", []),
            creator=str(data.get("creator") or ""),
            character_version=str(data.get("character_version") or ""),
            character_book=book,
            extensions=data.get("extensions") or {},
            raw=raw or {},
        )


class CardParser:
    def load(self, path: str | Path) -> NormalizedCard:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        raw, source_format = self._load_raw(p)
        card = self._normalize(raw, p, source_format)
        if not card.name:
            raise CardParseError("Card is missing a character name.")
        return card

    def fingerprint(self, card: NormalizedCard) -> str:
        payload = {
            "spec": card.spec,
            "spec_version": card.spec_version,
            **card.to_v2_data(),
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _load_raw(self, path: Path) -> tuple[dict[str, Any], str]:
        suffix = path.suffix.lower()

        if suffix == ".png":
            payload = self._extract_png_payload(path)
            try:
                return json.loads(payload), "png"
            except json.JSONDecodeError as exc:
                raise CardParseError(f"Failed to parse embedded JSON in PNG: {exc}") from exc

        if suffix == ".json":
            try:
                return json.loads(path.read_text(encoding="utf-8")), "json"
            except json.JSONDecodeError as exc:
                raise CardParseError(f"Failed to parse JSON: {exc}") from exc

        if suffix in {".yml", ".yaml"}:
            try:
                obj = yaml.safe_load(path.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                raise CardParseError(f"Failed to parse YAML: {exc}") from exc
            if not isinstance(obj, dict):
                raise CardParseError("YAML root must be a mapping/object.")
            return obj, "yaml"

        if suffix == ".charx":
            return self._extract_charx_payload(path), "charx"

        raise UnsupportedFormatError(f"Unsupported file extension: {suffix}")

    @staticmethod
    def _iter_png_chunks(data: bytes):
        if not data.startswith(PNG_SIGNATURE):
            raise CardParseError("Not a valid PNG file.")
        i = len(PNG_SIGNATURE)
        data_len = len(data)
        while i + 12 <= data_len:
            length = struct.unpack(">I", data[i : i + 4])[0]
            i += 4
            chunk_type = data[i : i + 4].decode("latin-1")
            i += 4
            chunk_data = data[i : i + length]
            i += length
            i += 4  # skip CRC
            yield chunk_type, chunk_data
            if chunk_type == "IEND":
                break

    def _extract_png_payload(self, path: Path) -> str:
        data = path.read_bytes()
        text_chunks: dict[str, str] = {}

        for chunk_type, chunk_data in self._iter_png_chunks(data):
            if chunk_type != "tEXt":
                continue
            if b"\x00" not in chunk_data:
                continue
            keyword, text = chunk_data.split(b"\x00", 1)
            key = keyword.decode("latin-1", errors="ignore").lower().strip()
            text_chunks[key] = text.decode("latin-1", errors="ignore")

        for key in ("ccv3", "chara"):
            if key in text_chunks:
                try:
                    return base64.b64decode(text_chunks[key]).decode("utf-8")
                except Exception as exc:
                    raise CardParseError(f"Failed to decode PNG metadata Base64/UTF-8: {exc}") from exc

        raise CardParseError("No ccv3 or chara tEXt chunk found in PNG.")

    @staticmethod
    def _extract_charx_payload(path: Path) -> dict[str, Any]:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                raw = zf.read("card.json")
        except KeyError as exc:
            raise CardParseError("card.json not found in CHARX archive.") from exc
        except zipfile.BadZipFile as exc:
            raise CardParseError("Not a valid CHARX/ZIP file.") from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise CardParseError(f"Failed to parse CHARX card.json: {exc}") from exc

    @staticmethod
    def _normalize(raw: dict[str, Any], source_path: Path, source_format: str) -> NormalizedCard:
        spec = raw.get("spec")
        data = raw.get("data", {}) if isinstance(raw.get("data"), dict) else {}

        if spec in {"chara_card_v2", "chara_card_v3"} and data:
            merged = dict(data)
            if not merged.get("name") and raw.get("name"):
                merged["name"] = raw["name"]
            return NormalizedCard.from_v2_data(
                merged,
                source_path=source_path,
                source_format=source_format,  # type: ignore[arg-type]
                spec=spec,
                spec_version=str(raw.get("spec_version")) if raw.get("spec_version") is not None else None,
                raw=raw,
            )

        if "name" in raw and "first_mes" in raw:
            return NormalizedCard(
                source_path=source_path,
                source_format=source_format,  # type: ignore[arg-type]
                spec="tavern_card_v1",
                spec_version=None,
                name=str(raw.get("name", "")).strip(),
                description=str(raw.get("description", "")),
                personality=str(raw.get("personality", "")),
                scenario=str(raw.get("scenario", "")),
                first_mes=str(raw.get("first_mes", "")),
                mes_example=str(raw.get("mes_example", "")),
                creator_notes=str(raw.get("creatorcomment", raw.get("creator_notes", ""))),
                tags=raw.get("tags", []),
                creator=str(raw.get("creator", "")),
                raw=raw,
            )

        if "char_name" in raw:
            return NormalizedCard(
                source_path=source_path,
                source_format=source_format,  # type: ignore[arg-type]
                spec="pygmalion_gradio",
                spec_version=None,
                name=str(raw.get("char_name", "")).strip(),
                description=str(raw.get("char_persona", "")),
                personality="",
                scenario=str(raw.get("world_scenario", "")),
                first_mes=str(raw.get("char_greeting", "")),
                mes_example=str(raw.get("example_dialogue", "")),
                creator_notes=str(raw.get("creatorcomment", raw.get("creator_notes", ""))),
                tags=raw.get("tags", []),
                creator=str(raw.get("creator", "")),
                raw=raw,
            )

        if "name" in raw and ("context" in raw or "greeting" in raw):
            return NormalizedCard(
                source_path=source_path,
                source_format=source_format,  # type: ignore[arg-type]
                spec="yaml_interchange",
                spec_version=None,
                name=str(raw.get("name", "")).strip(),
                description=str(raw.get("context", "")),
                first_mes=str(raw.get("greeting", "")),
                raw=raw,
            )

        raise CardParseError("Unrecognized card data structure.")


def _pack_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _transparent_png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00\x00")
    return (
        PNG_SIGNATURE + _pack_png_chunk(b"IHDR", ihdr) + _pack_png_chunk(b"IDAT", idat) + _pack_png_chunk(b"IEND", b"")
    )


def export_png(card: NormalizedCard, avatar_bytes: bytes | None = None) -> bytes:
    """Embed V2 card JSON into a PNG `chara` tEXt chunk (using a 1x1 transparent PNG if no avatar)."""
    source = avatar_bytes if avatar_bytes is not None else _transparent_png()
    payload = base64.b64encode(json.dumps(card.to_v2_dict(), ensure_ascii=False).encode("utf-8"))
    chara_chunk = _pack_png_chunk(b"tEXt", b"chara\x00" + payload)

    out = bytearray(PNG_SIGNATURE)
    for chunk_type, chunk_data in CardParser._iter_png_chunks(source):
        if chunk_type == "tEXt" and b"\x00" in chunk_data:
            key = chunk_data.split(b"\x00", 1)[0].decode("latin-1", errors="ignore").lower().strip()
            if key in ("chara", "ccv3"):
                continue
        if chunk_type == "IEND":
            out.extend(chara_chunk)
        out.extend(_pack_png_chunk(chunk_type.encode("latin-1"), chunk_data))
    return bytes(out)
