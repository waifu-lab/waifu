import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, cast

from hai.tool import Tool
from shuvi.agent import Agent
from shuvi.types import AgentCallbacks, AgentConfig, LoopConfig, UserMessage, VerificationRecord, VerifyFn

from waifu.frontmatter import FrontmatterError, parse_frontmatter, parse_inline_list
from waifu.logger import logger
from waifu_types import Event, EventName, IncomingRequest

if TYPE_CHECKING:
    from hai.providers.providers import ProviderText

_AGENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VALID_MODELS = ("main", "utility")


class AgentParseError(FrontmatterError):
    pass


@dataclass
class SubAgentSpec:
    name: str
    description: str
    prompt: str = ""
    model: Literal["main", "utility"] = "main"
    tools: List[str] = field(default_factory=list)
    max_iterations: int = 8
    verifier: Optional[str] = None
    path: Optional[Path] = None


def validate_agent_name(name: str) -> str:
    if not isinstance(name, str) or not _AGENT_NAME_RE.fullmatch(name):
        raise AgentParseError(f"invalid agent name: {name!r}")
    return name


def _parse_model(raw: Any, path: Path) -> Literal["main", "utility"]:
    if raw is None or raw == "":
        return "main"
    if raw not in _VALID_MODELS:
        raise AgentParseError(f"{path}: invalid model {raw!r}, expected 'main' or 'utility'")
    return raw


def _parse_tools(raw: Any, path: Path) -> List[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        return parse_inline_list(raw)
    if isinstance(raw, list):
        return [str(t) for t in raw]
    raise AgentParseError(f"{path}: invalid tools field")


def _parse_max_iterations(raw: Any, path: Path) -> int:
    if raw is None or raw == "":
        return 8
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise AgentParseError(f"{path}: invalid max_iterations {raw!r}") from exc
    if value < 1:
        raise AgentParseError(f"{path}: max_iterations must be >= 1")
    return value


def _parse_verifier(raw: Any, path: Path) -> Optional[str]:
    if raw is None or raw == "" or raw == []:
        return None
    if not isinstance(raw, str):
        raise AgentParseError(f"{path}: invalid verifier {raw!r}")
    return raw.strip() or None


def parse_agent_md(path: Path) -> SubAgentSpec:
    text = path.read_text(encoding="utf-8")
    try:
        data, body = parse_frontmatter(text)
    except FrontmatterError as exc:
        raise AgentParseError(f"{path}: {exc}") from exc

    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise AgentParseError(f"{path}: frontmatter missing 'name'")
    validate_agent_name(name)

    description = data.get("description")
    if not isinstance(description, str) or not description:
        raise AgentParseError(f"{path}: frontmatter missing 'description'")

    return SubAgentSpec(
        name=name,
        description=description,
        prompt=body.strip(),
        model=_parse_model(data.get("model"), path),
        tools=_parse_tools(data.get("tools"), path),
        max_iterations=_parse_max_iterations(data.get("max_iterations"), path),
        verifier=_parse_verifier(data.get("verifier"), path),
        path=path,
    )


def render_agent_md(spec: SubAgentSpec) -> str:
    tools_str = ", ".join(spec.tools)
    lines = [
        "---",
        f"name: {spec.name}",
        f"description: {spec.description}",
        f"model: {spec.model}",
        f"tools: [{tools_str}]",
        f"max_iterations: {spec.max_iterations}",
    ]
    if spec.verifier:
        lines.append(f"verifier: {spec.verifier}")
    lines.append("---")
    body = spec.prompt.strip()
    if body:
        lines.append(body)
    return "\n".join(lines) + "\n"


class AgentRegistry:
    def __init__(self, agents_dir: Path) -> None:
        self._dir = agents_dir
        self._agents: Dict[str, SubAgentSpec] = {}

    @property
    def agents_dir(self) -> Path:
        return self._dir

    def load(self) -> int:
        self._agents.clear()
        if not self._dir.exists():
            return 0
        for path in sorted(self._dir.glob("*.md")):
            try:
                spec = parse_agent_md(path)
            except AgentParseError as exc:
                logger.error("Skipping invalid agent definition {}: {}", path, exc)
                continue
            self._agents[spec.name] = spec
        return len(self._agents)

    def reload(self) -> int:
        return self.load()

    def list(self) -> List[SubAgentSpec]:
        return list(self._agents.values())

    def get(self, name: str) -> Optional[SubAgentSpec]:
        return self._agents.get(name)

    def put(self, spec: SubAgentSpec) -> SubAgentSpec:
        validate_agent_name(spec.name)
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"{spec.name}.md"
        path.write_text(render_agent_md(spec), encoding="utf-8")
        stored = parse_agent_md(path)
        self._agents[stored.name] = stored
        return stored

    def delete(self, name: str) -> bool:
        spec = self._agents.pop(name, None)
        if spec is None:
            return False
        cast(Path, spec.path).unlink()
        return True

    def __len__(self) -> int:
        return len(self._agents)


def _last_assistant_text(messages: Sequence[Any]) -> str:
    for msg in reversed(messages):
        if msg.role == "assistant" and isinstance(msg.content, str) and msg.content:
            return msg.content
    return ""


def _parse_verification(text: str) -> VerificationRecord:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            raw = "\n".join(lines[1:-1]).strip()
    data = json.loads(raw)
    return VerificationRecord(passed=bool(data["pass"]), reason=str(data.get("reason", "")))


def _make_callbacks(agent_name: str, request: IncomingRequest) -> AgentCallbacks:
    async def _on_tool_call(tool_name: str, arguments: str) -> None:
        await request.reply_event(
            Event(event=EventName.TOOL_CALL, data={"agent": agent_name, "name": tool_name, "arguments": arguments})
        )

    async def _on_tool_result(tool_name: str, result: str) -> None:
        await request.reply_event(
            Event(event=EventName.TOOL_RESULT, data={"agent": agent_name, "name": tool_name, "result": result})
        )

    async def _on_tool_error(tool_name: str, exc: Exception) -> None:
        logger.warning("Sub-agent '{}' tool '{}' raised an error: {}", agent_name, tool_name, exc)
        await request.reply_event(
            Event(event=EventName.TOOL_ERROR, data={"agent": agent_name, "name": tool_name, "error": str(exc)})
        )

    return AgentCallbacks(tool_call=_on_tool_call, tool_result=_on_tool_result, on_tool_error=_on_tool_error)


class SubAgentRunner:
    def __init__(
        self,
        registry: AgentRegistry,
        *,
        main_provider: "ProviderText",
        utility_provider: Optional["ProviderText"] = None,
    ) -> None:
        self.registry = registry
        self.main_provider = main_provider
        self.utility_provider = utility_provider or main_provider

    def _provider_for(self, spec: SubAgentSpec) -> "ProviderText":
        return self.utility_provider if spec.model == "utility" else self.main_provider

    def _build_verifier(self, verifier_name: str, task: str) -> VerifyFn:
        verifier_spec = self.registry.get(verifier_name)
        if verifier_spec is None:
            raise KeyError(f"Unknown verifier agent: {verifier_name}")
        system_prompt = (
            f'{verifier_spec.prompt}\n\nRespond with ONLY a JSON object matching {{"pass": bool, "reason": str}}.'
        ).strip()

        async def _verify(messages: Sequence[Any]) -> VerificationRecord:
            answer = _last_assistant_text(messages)
            verifier_agent = Agent(
                AgentConfig(
                    provider=self._provider_for(verifier_spec),
                    system_prompt=system_prompt,
                    tools=[],
                    loop=LoopConfig(max_inner_iterations=1),
                )
            )
            prompt = f"## Task\n{task}\n\n## Answer\n{answer}"
            result = await verifier_agent.run(messages=[UserMessage(content=[{"type": "text", "text": prompt}])])
            return _parse_verification(_last_assistant_text(result.messages))

        return _verify

    async def run(
        self,
        agent_name: str,
        task: str,
        request: IncomingRequest,
        available_tools: Sequence[Tool],
    ) -> str:
        spec = self.registry.get(agent_name)
        if spec is None:
            raise KeyError(f"Unknown sub-agent: {agent_name}")

        allowed = set(spec.tools)
        sub_tools = [tool for tool in available_tools if tool.name in allowed and tool.name != "delegate"]
        verify_completion = [self._build_verifier(spec.verifier, task)] if spec.verifier else None

        sub_agent = Agent(
            AgentConfig(
                provider=self._provider_for(spec),
                system_prompt=spec.prompt,
                tools=sub_tools,
                loop=LoopConfig(max_inner_iterations=spec.max_iterations, verify_completion=verify_completion),
                callbacks=_make_callbacks(spec.name, request),
            )
        )

        await request.reply_event(Event(event=EventName.DELEGATE_STARTED, data={"agent": spec.name, "task": task}))
        outcome = "error"
        try:
            result = await sub_agent.run(messages=[UserMessage(content=[{"type": "text", "text": task}])])
            outcome = result.outcome.value
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            await request.reply_event(
                Event(event=EventName.DELEGATE_FINISHED, data={"agent": spec.name, "outcome": outcome})
            )

        return _last_assistant_text(result.messages)


def make_delegate_tools(
    runner: SubAgentRunner,
    request: IncomingRequest,
    available_tools: list[Tool],
) -> list[Tool]:
    agents = runner.registry.list()
    if not agents:
        return []

    tools_snapshot = [tool for tool in available_tools if tool.name != "delegate"]
    names = [agent.name for agent in agents]
    agent_lines = "\n".join(f"- {agent.name}: {agent.description}" for agent in agents)
    description = f"Delegate a subtask to a sub-agent and return its final answer.\nAvailable agents:\n{agent_lines}"

    async def _delegate(agent: str, task: str) -> str:
        return await runner.run(agent, task, request, tools_snapshot)

    return [
        Tool(
            name="delegate",
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "enum": names,
                        "description": "Name of the sub-agent to run.",
                    },
                    "task": {
                        "type": "string",
                        "description": "Task instructions for the sub-agent.",
                    },
                },
                "required": ["agent", "task"],
            },
            func=_delegate,
        )
    ]


__all__ = [
    "AgentParseError",
    "AgentRegistry",
    "SubAgentRunner",
    "SubAgentSpec",
    "make_delegate_tools",
    "parse_agent_md",
    "render_agent_md",
    "validate_agent_name",
]
