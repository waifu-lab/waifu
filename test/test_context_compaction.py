from types import SimpleNamespace

import pytest

from waifu.agent.compaction import ContextBudget, find_cut_index
from waifu.config import ContextConfig

pytestmark = pytest.mark.unit


def _m(role: str) -> SimpleNamespace:
    return SimpleNamespace(role=role)


def test_find_cut_index_respects_tool_call_boundaries():
    # Plain conversation without tool calls
    plain = [_m("user"), _m("assistant")] * 5  # 10 messages
    assert find_cut_index(plain, keep=4) == 6
    assert find_cut_index(plain, keep=10) == 0
    assert find_cut_index(plain, keep=12) == 0

    # Cut landing inside a multi-tool call walks back to include the assistant tool_calls
    with_tools = [
        _m("user"),
        _m("assistant"),
        _m("user"),
        _m("assistant"),
        _m("tool"),
        _m("tool"),
        _m("assistant"),
        _m("user"),
        _m("assistant"),
    ]
    # keep=4 -> raw cut=5 (t5) -> walks back to index 3 (assistant tool_calls)
    assert find_cut_index(with_tools, keep=4) == 3

    # Entire prefix is one tool-call group -> cannot cut cleanly -> returns 0
    all_tool_prefix = [
        _m("assistant"),
        _m("tool"),
        _m("tool"),
        _m("assistant"),
    ]
    assert find_cut_index(all_tool_prefix, keep=2) == 0


def test_context_budget_estimation_and_thresholds():
    budget = ContextBudget()

    # No context_tokens -> chars // 4 across all messages
    msgs_plain = [
        SimpleNamespace(role="user", content="a" * 40, context_tokens=None),
        SimpleNamespace(role="assistant", content="b" * 80, context_tokens=None),
    ]
    assert budget.estimate(msgs_plain) == 30

    # Latest assistant context_tokens + subsequent messages chars // 4 + pending_text
    msgs_real = [
        SimpleNamespace(role="user", content="x" * 400, context_tokens=None),
        SimpleNamespace(role="assistant", content="y" * 400, context_tokens=500),
        SimpleNamespace(role="user", content="z" * 40, context_tokens=None),
    ]
    assert budget.estimate(msgs_real) == 510
    assert budget.estimate(msgs_real, pending_text="p" * 20) == 515

    # Stale context_tokens before fresh_from are ignored (uses summary + messages chars // 4)
    summary = SimpleNamespace(role="system", content="s" * 40, context_tokens=None)
    assert budget.estimate(msgs_real, latest_summary=summary, fresh_from=2) == 10 + 100 + 100 + 10

    # Threshold check: token budget mode
    cfg_budget = ContextConfig(
        history_strategy="summary",
        context_token_budget=600,
        compact_threshold=0.85,  # threshold = 510
    )
    assert not budget.exceeds(msgs_real, cfg_budget)  # 510 <= 510
    assert budget.exceeds(msgs_real, cfg_budget, pending_text="p" * 4)  # 511 > 510

    # Threshold check: context_token_budget=None uses max_history_messages
    cfg_count = ContextConfig(
        history_strategy="summary",
        context_token_budget=None,
        max_history_messages=3,
    )
    assert not budget.exceeds(msgs_real, cfg_count)  # 3 <= 3
    assert budget.exceeds(msgs_real, cfg_count, pending_text="next")  # 4 > 3
