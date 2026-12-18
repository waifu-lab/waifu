import asyncio
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel as PydanticBaseModel

from waifu.service.character import CharacterConflictError, CharacterNotFoundError, CharacterService
from waifu_types import MemoryMode


class CharacterCardRequest(PydanticBaseModel):
    card: Dict[str, Any]


class UpdateCharacterRequest(PydanticBaseModel):
    card: Optional[Dict[str, Any]] = None
    memory_mode: Optional[MemoryMode] = None


class UpdateRelationshipRequest(PydanticBaseModel):
    display_name: Optional[str] = None
    notes: Optional[str] = None
    memory_path: Optional[str] = None


class ImportCardRequest(PydanticBaseModel):
    path: str
    overwrite: bool = False


class ImportCardsRequest(PydanticBaseModel):
    overwrite: bool = False


def _serialize_import_result(result: Any) -> Dict[str, Any]:
    return {
        "id": result.character_id,
        "name": result.name,
        "status": result.status,
        "source_path": str(result.source_path),
        "card_path": str(result.card_path),
        "avatar_path": str(result.avatar_path) if result.avatar_path else None,
    }


def make_character_router(character_service: CharacterService, *, cards_dir: Path | None = None) -> APIRouter:
    router = APIRouter(prefix="/characters", tags=["characters"])

    @router.get("/")
    async def list_characters() -> List[Dict[str, Any]]:
        return character_service.list_summaries()

    @router.get("/active")
    async def get_active_character() -> Optional[Dict[str, Any]]:
        return character_service.get_active_detail()

    @router.post("/")
    async def create_character(body: CharacterCardRequest) -> Dict[str, Any]:
        try:
            return character_service.create_from_card(body.card)
        except CharacterConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/deactivate")
    async def deactivate_character() -> Dict[str, str]:
        character_service.deactivate()
        return {"status": "deactivated"}

    @router.post("/import-card")
    async def import_card(body: ImportCardRequest) -> Dict[str, Any]:
        try:
            result = character_service.import_card(body.path, overwrite=body.overwrite)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _serialize_import_result(result)

    @router.post("/import-card/upload")
    async def import_card_upload(
        file: UploadFile = File(...),
        overwrite: bool = Form(False),
    ) -> Dict[str, Any]:
        suffix = Path(file.filename or "").suffix or ".bin"
        upload_dir = cards_dir if cards_dir is not None else Path(tempfile.gettempdir())
        await asyncio.to_thread(upload_dir.mkdir, parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=str(upload_dir))
        temp_path = Path(handle.name)
        try:
            content = await file.read()
            handle.write(content)
            handle.close()
            result = character_service.import_card(temp_path, overwrite=overwrite)
            return {"id": result.character_id, "name": result.name, "status": result.status}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if not handle.closed:
                handle.close()
            await asyncio.to_thread(temp_path.unlink, missing_ok=True)

    @router.post("/import-cards")
    async def import_cards(body: ImportCardsRequest) -> Dict[str, Any]:
        results, errors = character_service.import_all_cards(overwrite=body.overwrite)
        return {
            "results": [_serialize_import_result(r) for r in results],
            "errors": [{"path": str(path), "error": str(exc)} for path, exc in errors],
        }

    @router.get("/{id}")
    async def get_character(id: str) -> Dict[str, Any]:
        try:
            return character_service.get_detail(id)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.put("/{id}")
    async def update_character(id: str, body: UpdateCharacterRequest) -> Dict[str, Any]:
        if body.card is None and body.memory_mode is None:
            raise HTTPException(status_code=400, detail="No fields to update")
        try:
            return character_service.update_from_card(id, body.card, memory_mode=body.memory_mode)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (CharacterConflictError, FileExistsError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/{id}")
    async def delete_character(id: str) -> Dict[str, str]:
        try:
            character_service.delete(id)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"id": id, "status": "deleted"}

    @router.post("/{id}/activate")
    async def activate_character(id: str) -> Dict[str, str]:
        try:
            character_service.activate(id)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"id": id, "status": "activated"}

    @router.get("/{id}/avatar")
    async def get_avatar(id: str) -> FileResponse:
        try:
            avatar = character_service.get_avatar_path(id)
        except (CharacterNotFoundError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(avatar)

    @router.put("/{id}/avatar")
    async def upload_avatar(id: str, file: UploadFile = File(...)) -> Dict[str, str]:
        content = await file.read()
        try:
            character_service.set_avatar(id, content)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"id": id, "avatar_url": f"/characters/{id}/avatar"}

    @router.get("/{id}/export")
    async def export_character(id: str, format: str = Query("json")) -> Response:
        try:
            content, media_type, filename = character_service.export_card(id, format)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
        )

    @router.get("/{id}/relationships")
    async def list_relationships(id: str) -> List[Dict[str, Any]]:
        return [
            {
                "user_id": r.user_id,
                "display_name": r.display_name,
                "notes": r.notes,
                "memory_path": r.memory_path,
            }
            for r in character_service.list_relationships(id)
        ]

    @router.get("/{id}/relationships/{uid}")
    async def get_relationship(id: str, uid: str) -> Dict[str, Any]:
        rel = character_service.get_relationship_detail(id, uid)
        if rel is None:
            raise HTTPException(status_code=404, detail="Relationship not found")
        return {
            "user_id": rel.user_id,
            "display_name": rel.display_name,
            "notes": rel.notes,
            "memory_path": rel.memory_path,
        }

    @router.put("/{id}/relationships/{uid}")
    async def update_relationship(id: str, uid: str, body: UpdateRelationshipRequest) -> Dict[str, str]:
        fields = body.model_dump(exclude_none=True)
        if not fields:
            raise HTTPException(status_code=400, detail="No fields to update")
        character_service.update_relationship(id, uid, **fields)
        return {"status": "updated"}

    return router
