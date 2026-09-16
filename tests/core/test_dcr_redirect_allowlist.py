"""Tests for DCR redirect-URI allowlist enforcement at /register (c6-hub SEC-07)."""

from types import SimpleNamespace

import pytest
from mcp.server.auth.provider import RegistrationError

from core.server import _check_dcr_redirect_uris, _install_dcr_redirect_allowlist

ALLOWED = [
    "https://claude.ai/api/mcp/auth_callback",
    "https://claude.com/api/mcp/auth_callback",
]


def test_allowlisted_redirect_passes():
    _check_dcr_redirect_uris(["https://claude.ai/api/mcp/auth_callback"], ALLOWED)


@pytest.mark.parametrize(
    "uri",
    [
        "https://evil.example/api/mcp/auth_callback",
        "https://claude.ai.evil.example/api/mcp/auth_callback",
        "https://claude.ai@evil.example/api/mcp/auth_callback",
        "http://localhost:3000/callback",
        "https://claude.ai/other",
    ],
)
def test_foreign_redirect_rejected(uri):
    with pytest.raises(RegistrationError) as exc:
        _check_dcr_redirect_uris([uri], ALLOWED)
    assert exc.value.error == "invalid_redirect_uri"


def test_one_bad_uri_among_good_rejected():
    with pytest.raises(RegistrationError):
        _check_dcr_redirect_uris(
            ["https://claude.ai/api/mcp/auth_callback", "https://evil.example/cb"],
            ALLOWED,
        )


@pytest.mark.parametrize("uris", [None, []])
def test_missing_redirect_uris_rejected(uris):
    with pytest.raises(RegistrationError):
        _check_dcr_redirect_uris(uris, ALLOWED)


@pytest.mark.asyncio
async def test_wrapper_blocks_before_storage_and_passes_good_clients():
    stored = []

    class FakeProvider:
        async def register_client(self, client_info):
            stored.append(client_info)

    provider = FakeProvider()
    _install_dcr_redirect_allowlist(provider, ALLOWED)

    bad = SimpleNamespace(redirect_uris=["https://evil.example/cb"])
    with pytest.raises(RegistrationError):
        await provider.register_client(bad)
    assert stored == []

    good = SimpleNamespace(redirect_uris=["https://claude.com/api/mcp/auth_callback"])
    await provider.register_client(good)
    assert stored == [good]
