"""Tests for apply_tool_tier_ceiling (c6-hub SEC-07).

WORKSPACE_MCP_MAX_TOOL_TIER must stop every other tier knob (the --tool-tier
flag, the legacy Docker TOOL_TIER variable, WORKSPACE_MCP_TOOL_TIER) from
widening the tool surface, and must fail closed on a typo.
"""

import pytest

from core.tool_tier_loader import apply_tool_tier_ceiling


@pytest.mark.parametrize("requested", [None, "core", "extended", "complete"])
def test_no_ceiling_is_a_no_op(requested):
    assert apply_tool_tier_ceiling(requested, None) == requested
    assert apply_tool_tier_ceiling(requested, "") == requested
    assert apply_tool_tier_ceiling(requested, "   ") == requested


def test_no_requested_tier_uses_ceiling():
    # No tier normally means "load every tool" -> must be clamped too.
    assert apply_tool_tier_ceiling(None, "core") == "core"


@pytest.mark.parametrize("requested", ["extended", "complete"])
def test_wider_request_is_clamped(requested):
    assert apply_tool_tier_ceiling(requested, "core") == "core"


def test_narrower_or_equal_request_is_kept():
    assert apply_tool_tier_ceiling("core", "extended") == "core"
    assert apply_tool_tier_ceiling("extended", "extended") == "extended"


def test_ceiling_is_case_and_whitespace_insensitive():
    assert apply_tool_tier_ceiling("complete", "  CORE ") == "core"


def test_invalid_ceiling_fails_closed():
    with pytest.raises(ValueError, match="WORKSPACE_MCP_MAX_TOOL_TIER"):
        apply_tool_tier_ceiling("core", "cor")
