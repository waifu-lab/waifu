from typing import List

from pydantic import BaseModel, Field


class SystemPromptLayers(BaseModel):
    """
    分層的提示容器

    runtime 以外各層組成 system prompt，同一對話每輪都要相同，供應商的前綴快取才能命中；
    每輪會變的內容放 runtime，附在最新的使用者訊息前。
    """

    behavior_rules: List[str] = Field(default_factory=list)
    identity: List[str] = Field(default_factory=list)
    tool_constraints: List[str] = Field(default_factory=list)
    output_discipline: List[str] = Field(default_factory=list)
    user_custom: List[str] = Field(default_factory=list)
    runtime: List[str] = Field(default_factory=list)

    def render(self) -> str:
        ordered: List[str] = [
            *self.behavior_rules,
            *self.identity,
            *self.tool_constraints,
            *self.output_discipline,
            *self.user_custom,
        ]
        return "\n\n".join(s for s in ordered if s)

    def render_runtime(self) -> str:
        return "\n\n".join(s for s in self.runtime if s)
