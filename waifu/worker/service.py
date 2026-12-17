import asyncio
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple, cast

from waifu.config import WorkerConfig
from waifu.logger import logger
from waifu.store.models import WorkerTask
from waifu.worker.parsers import ParsedEvent, parse_claude_line, parse_codex_line
from waifu_types import Event, EventName, IncomingRequest, OutgoingResponse, ReplyFn, RequestMeta

_STREAM_READER_LIMIT = 10 * 1024 * 1024  # 10 MB for large stream-json lines (e.g. claude init)


class WorkerNotFoundError(LookupError):
    pass


class WorkerTaskNotFoundError(LookupError):
    pass


def _noop_reply(
    response: Optional[OutgoingResponse] = None,
    *,
    chunk: Optional[str] = None,
    event: Optional[Event] = None,
) -> None:
    del response, chunk, event


def _resolve_command(cfg: WorkerConfig) -> Optional[str]:
    if cfg.command:
        if os.path.sep in cfg.command or (os.path.altsep and os.path.altsep in cfg.command):
            return cfg.command if Path(cfg.command).is_file() else None
        return shutil.which(cfg.command)
    if cfg.kind == "claude_code":
        return shutil.which("claude")
    if cfg.kind == "codex":
        return shutil.which("codex")
    return None


def _resolve_cwd(cfg: WorkerConfig, cwd: Optional[str]) -> str:
    # 相對路徑以 worker 設定的 cwd 為基準，不能落到伺服器自己的工作目錄
    base = cfg.cwd or os.getcwd()
    return str((Path(base) / cwd).resolve()) if cwd else base


def _build_argv_and_stdin(cfg: WorkerConfig, exe: str, task: str, cwd: str) -> Tuple[List[str], Optional[bytes]]:
    if cfg.kind == "claude_code":
        argv = [exe, "-p", "--output-format", "stream-json", "--verbose", *cfg.args]
        stdin_data: Optional[bytes] = task.encode("utf-8")
    elif cfg.kind == "codex":
        argv = [exe, "exec", "--json", "-C", cwd, *cfg.args, "-"]
        stdin_data = task.encode("utf-8")
    elif any("{prompt}" in arg for arg in cfg.args):
        argv = [exe, *(arg.replace("{prompt}", task) for arg in cfg.args)]
        stdin_data = None
    else:
        argv = [exe, *cfg.args]
        stdin_data = task.encode("utf-8")

    if sys.platform == "win32" and Path(exe).suffix.lower() in (".cmd", ".bat"):
        if stdin_data is None:
            # cmd.exe 會再解析一次參數，任務內容裡的 & | 之類會變成指令
            raise ValueError(f"Worker '{cfg.name}': {{prompt}} cannot be passed through {Path(exe).name}; use stdin")
        argv = ["cmd.exe", "/c", *argv]
    return argv, stdin_data


async def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if sys.platform == "win32":
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/PID",
            str(proc.pid),
            "/T",
            "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    else:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()


async def _write_stdin(stdin: asyncio.StreamWriter, data: bytes) -> None:
    # 不讀 stdin 就結束的 command worker 是合法的，管線已關閉時直接略過
    try:
        stdin.write(data)
        await stdin.drain()
        stdin.close()
    except (BrokenPipeError, ConnectionResetError):
        pass


def _serialize_task(row: WorkerTask) -> Dict[str, Any]:
    started = cast(datetime, row.started_at)
    finished = cast(Optional[datetime], row.finished_at)
    return {
        "id": cast(str, row.id),
        "conversation_id": cast(str, row.conversation_id),
        "worker": cast(str, row.worker),
        "task": cast(str, row.task),
        "cwd": cast(str, row.cwd),
        "status": cast(str, row.status),
        "started_at": started.isoformat() + "Z",
        "finished_at": finished.isoformat() + "Z" if finished is not None else None,
        "result": cast(Optional[str], row.result),
        "error": cast(Optional[str], row.error),
    }


class WorkerService:
    def __init__(
        self,
        workers: Sequence[WorkerConfig],
        workers_dir: Path,
        dispatch_fn: Callable[[IncomingRequest], Awaitable[OutgoingResponse]],
        proactive_reply_fn: Callable[[IncomingRequest], Optional[ReplyFn]],
    ) -> None:
        self._workers: Dict[str, WorkerConfig] = {w.name: w for w in workers}
        self._workers_dir = workers_dir
        self._dispatch = dispatch_fn
        self._proactive_reply_fn = proactive_reply_fn
        self._procs: Dict[str, asyncio.subprocess.Process] = {}
        self._tasks: Dict[str, asyncio.Task[None]] = {}
        self._cancelled: set[str] = set()
        self._interrupted: set[str] = set()

    @property
    def workers(self) -> List[WorkerConfig]:
        return list(self._workers.values())

    def mark_stale_interrupted(self) -> int:
        return (
            WorkerTask.update(status="interrupted", finished_at=datetime.utcnow())
            .where(WorkerTask.status == "running")
            .execute()
        )

    def list_workers(self) -> List[Dict[str, Any]]:
        result: List[Dict[str, Any]] = []
        for cfg in self._workers.values():
            resolved = _resolve_command(cfg)
            result.append(
                {
                    "name": cfg.name,
                    "kind": cfg.kind,
                    "description": cfg.description,
                    "command": resolved,
                    "available": resolved is not None,
                    "cwd": cfg.cwd,
                    "timeout_s": cfg.timeout_s,
                }
            )
        return result

    def list_tasks(self, conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
        q = WorkerTask.select().order_by(WorkerTask.started_at.desc())
        if conversation_id:
            q = q.where(WorkerTask.conversation_id == conversation_id)
        return [_serialize_task(row) for row in q]

    def get_task(self, task_id: str) -> Dict[str, Any]:
        row = WorkerTask.get_or_none(WorkerTask.id == task_id)
        if row is None:
            raise WorkerTaskNotFoundError(f"Worker task '{task_id}' not found.")
        data = _serialize_task(row)
        data["log"] = self._read_log(task_id)
        return data

    def assign(self, worker_name: str, task: str, cwd: Optional[str], request: IncomingRequest) -> str:
        cfg = self._workers.get(worker_name)
        if cfg is None:
            raise WorkerNotFoundError(f"Worker '{worker_name}' is not configured.")
        exe = _resolve_command(cfg)
        if exe is None:
            raise FileNotFoundError(f"Executable for worker '{worker_name}' not found.")

        effective_cwd = _resolve_cwd(cfg, cwd)
        argv, stdin_data = _build_argv_and_stdin(cfg, exe, task, effective_cwd)
        row = WorkerTask.create(
            conversation_id=request.conversation_id,
            worker=cfg.name,
            task=task,
            cwd=effective_cwd,
            status="running",
        )
        task_id = cast(str, row.id)
        bg = asyncio.create_task(self._run_task(task_id, cfg, argv, stdin_data, effective_cwd, request))
        self._tasks[task_id] = bg
        bg.add_done_callback(lambda _t, tid=task_id: self._tasks.pop(tid, None))
        return task_id

    async def cancel(self, task_id: str) -> str:
        row = WorkerTask.get_or_none(WorkerTask.id == task_id)
        if row is None:
            raise WorkerTaskNotFoundError(f"Worker task '{task_id}' not found.")
        current_status = cast(str, row.status)
        if current_status != "running":
            return current_status
        self._cancelled.add(task_id)
        proc = self._procs.get(task_id)
        if proc is not None:
            await _terminate_process_tree(proc)
        bg = self._tasks.get(task_id)
        if bg is not None:
            await asyncio.wait([bg])
        WorkerTask.update(status="cancelled", finished_at=datetime.utcnow()).where(WorkerTask.id == task_id).execute()
        return "cancelled"

    async def shutdown(self) -> None:
        running_ids = list(self._tasks)
        for tid in running_ids:
            self._interrupted.add(tid)
        await asyncio.gather(*[_terminate_process_tree(p) for p in list(self._procs.values())], return_exceptions=True)
        tasks = list(self._tasks.values())
        if tasks:
            await asyncio.wait(tasks)
        self.mark_stale_interrupted()

    def _log_path(self, task_id: str) -> Path:
        return self._workers_dir / f"{task_id}.log"

    def _append_log(self, task_id: str, worker: str, text: str) -> None:
        self._workers_dir.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now(timezone.utc).isoformat(), "worker": worker, "text": text}
        with open(self._log_path(task_id), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _read_log(self, task_id: str) -> List[Dict[str, Any]]:
        path = self._log_path(task_id)
        if not path.is_file():
            return []
        entries: List[Dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
        return entries

    async def _emit_progress(self, request: IncomingRequest, task_id: str, worker: str, text: str) -> None:
        self._append_log(task_id, worker, text)
        reply_fn = self._proactive_reply_fn(request)
        if reply_fn is None:
            return
        ev = Event(event=EventName.WORKER_PROGRESS, data={"task_id": task_id, "worker": worker, "text": text})
        res = reply_fn(event=ev)
        if asyncio.iscoroutine(res):
            await res

    async def _run_task(
        self,
        task_id: str,
        cfg: WorkerConfig,
        argv: List[str],
        stdin_data: Optional[bytes],
        cwd: str,
        request: IncomingRequest,
    ) -> None:
        status = "failed"
        result_text: Optional[str] = None
        error_text: Optional[str] = None
        proc: Optional[asyncio.subprocess.Process] = None

        try:
            if task_id not in self._cancelled and task_id not in self._interrupted:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE if stdin_data is not None else asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=cwd,
                    limit=_STREAM_READER_LIMIT,
                )
                self._procs[task_id] = proc
                if task_id in self._cancelled or task_id in self._interrupted:
                    await _terminate_process_tree(proc)
                else:
                    if stdin_data is not None and proc.stdin is not None:
                        await _write_stdin(proc.stdin, stdin_data)

                    status, result_text, error_text = await asyncio.wait_for(
                        self._consume_process(task_id, cfg, proc, request),
                        timeout=cfg.timeout_s,
                    )
        except asyncio.TimeoutError:
            if proc is not None:
                await _terminate_process_tree(proc)
            error_text = f"Worker '{cfg.name}' timed out after {cfg.timeout_s}s."
        except Exception as exc:
            logger.exception("Worker '{}' task {} failed unexpectedly", cfg.name, task_id)
            error_text = str(exc)
        finally:
            self._procs.pop(task_id, None)

        if task_id in self._cancelled:
            status = "cancelled"
        elif task_id in self._interrupted:
            status = "interrupted"

        WorkerTask.update(
            status=status,
            finished_at=datetime.utcnow(),
            result=result_text,
            error=error_text,
        ).where(WorkerTask.id == task_id).execute()

        if status in ("succeeded", "failed"):
            await self._dispatch_completion(task_id, cfg.name, status, result_text, error_text, request)

    async def _consume_structured(
        self,
        task_id: str,
        cfg: WorkerConfig,
        stdout: asyncio.StreamReader,
        parser: Callable[[str], List[ParsedEvent]],
        request: IncomingRequest,
    ) -> Tuple[Optional[str], bool]:
        final_result: Optional[str] = None
        is_error = False
        while raw_line := await stdout.readline():
            for ev in parser(raw_line.decode("utf-8", errors="replace")):
                if ev.progress:
                    await self._emit_progress(request, task_id, cfg.name, ev.progress)
                if ev.final_result is not None:
                    final_result = ev.final_result
                    is_error = ev.is_error
        return final_result, is_error

    async def _consume_plain(
        self,
        task_id: str,
        cfg: WorkerConfig,
        stdout: asyncio.StreamReader,
        request: IncomingRequest,
    ) -> str:
        stdout_lines: List[str] = []
        while raw_line := await stdout.readline():
            line = raw_line.decode("utf-8", errors="replace")
            stdout_lines.append(line)
            stripped = line.strip()
            if stripped:
                await self._emit_progress(request, task_id, cfg.name, stripped)
        return "".join(stdout_lines).strip()

    async def _consume_process(
        self,
        task_id: str,
        cfg: WorkerConfig,
        proc: asyncio.subprocess.Process,
        request: IncomingRequest,
    ) -> Tuple[str, Optional[str], Optional[str]]:
        assert proc.stdout is not None and proc.stderr is not None
        stderr_task = asyncio.create_task(proc.stderr.read())
        parser: Optional[Callable[[str], List[ParsedEvent]]] = (
            parse_claude_line if cfg.kind == "claude_code" else parse_codex_line if cfg.kind == "codex" else None
        )

        if parser is None:
            output = await self._consume_plain(task_id, cfg, proc.stdout, request)
            returncode = await proc.wait()
            stderr_text = (await stderr_task).decode("utf-8", errors="replace").strip()
            if returncode == 0:
                return "succeeded", output, None
            return "failed", None, stderr_text or output or f"Process exited with code {returncode}"

        final_result, is_error = await self._consume_structured(task_id, cfg, proc.stdout, parser, request)
        returncode = await proc.wait()
        stderr_text = (await stderr_task).decode("utf-8", errors="replace").strip()
        if returncode == 0 and not is_error:
            return "succeeded", final_result or "", None
        return "failed", None, final_result or stderr_text or f"Process exited with code {returncode}"

    async def _dispatch_completion(
        self,
        task_id: str,
        worker_name: str,
        status: str,
        result: Optional[str],
        error: Optional[str],
        origin: IncomingRequest,
    ) -> None:
        if status == "succeeded":
            body = (
                f"Worker '{worker_name}' 已完成任務（task_id={task_id}）：\n\n"
                f"{result or '(無輸出)'}\n\n"
                "請用你的口吻向使用者簡要回報結果。"
            )
        else:
            body = (
                f"Worker '{worker_name}' 執行任務失敗（task_id={task_id}）：\n\n"
                f"{error or '未知錯誤'}\n\n"
                "請用你的口吻向使用者說明失敗原因。"
            )

        reply_fn = self._proactive_reply_fn(origin) or _noop_reply
        followup = IncomingRequest(
            conversation_id=origin.conversation_id,
            mode=origin.mode,
            sender=origin.sender,
            source=origin.source,
            content=body,
            features=set(origin.features),
            metadata={
                RequestMeta.WORKER_RESULT: True,
                RequestMeta.OWNER: origin.metadata.get(RequestMeta.OWNER, False),
            },
            reply_fn=reply_fn,
        )
        await self._dispatch(followup)
