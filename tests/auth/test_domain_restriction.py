import time
from types import SimpleNamespace

import httpx
import pytest
from fastmcp.server.auth import TokenVerifier
from fastmcp.server.auth.auth import AccessToken
from fastmcp.server.auth.oauth_proxy.models import ClientCode
from fastmcp.server.auth.providers.google import GoogleProvider
from key_value.aio.stores.memory import MemoryStore
from mcp.server.auth.provider import AuthorizationCode, TokenError
from mcp.shared.auth import OAuthClientInformationFull

import core.server as server_module
from auth.domain_restriction import (
    ALLOWED_DOMAINS_ENV,
    AllowedDomainsConfigError,
    DomainRestrictedGoogleProvider,
    DomainRestrictedTokenVerifier,
    check_identity,
    parse_allowed_domains,
)

ALLOWED = frozenset({"example.org"})


def staff_claims(email="alice@example.org", hd="example.org", verified="true"):
    user_data = {"email": email, "verified_email": verified == "true"}
    if hd is not None:
        user_data["hd"] = hd
    return {
        "sub": "123",
        "email": email,
        "email_verified": verified,
        "google_user_data": user_data,
    }


# ---------------------------------------------------------------- parsing


def test_parse_unset_disables_restriction():
    assert parse_allowed_domains(None) is None


@pytest.mark.parametrize("raw", ["", "   ", ",", " , ,"])
def test_parse_set_but_empty_fails_closed(raw):
    with pytest.raises(AllowedDomainsConfigError):
        parse_allowed_domains(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "*.example.org",
        "cc hub.org",
        "localhost",
        "example.org/",
        "user@example.org",
        "-x.org",
    ],
)
def test_parse_invalid_domain_fails_closed(raw):
    with pytest.raises(AllowedDomainsConfigError):
        parse_allowed_domains(raw)


def test_parse_normalises():
    assert parse_allowed_domains(" @Example.ORG , example.com ,") == frozenset(
        {"example.org", "example.com"}
    )


# ---------------------------------------------------------- identity check


def test_staff_account_allowed():
    assert check_identity(staff_claims(), ALLOWED) == (True, "ok")


def test_uppercase_email_allowed():
    ok, _ = check_identity(
        staff_claims(email="Alice@EXAMPLE.org", hd="Example.ORG"), ALLOWED
    )
    assert ok


def test_boolean_verified_from_userinfo_allowed():
    claims = staff_claims()
    claims["email_verified"] = None  # tokeninfo omitted it
    assert check_identity(claims, ALLOWED)[0]


@pytest.mark.parametrize(
    "claims,reason_part",
    [
        (staff_claims(email="outsider@gmail.com", hd=None), "email domain"),
        (staff_claims(hd=None), "hosted-domain"),
        (staff_claims(hd="other.org"), "hosted domain"),
        (staff_claims(email="x@gmail.com", hd="example.org"), "email domain"),
        (staff_claims(email="x@sub.example.org", hd="example.org"), "email domain"),
        (staff_claims(email="x@evil-example.org", hd="example.org"), "email domain"),
        (staff_claims(email="example.org@gmail.com", hd=None), "email domain"),
        (
            staff_claims(email="x@example.org.evil.com", hd="example.org"),
            "email domain",
        ),
        (staff_claims(email="@example.org"), "malformed"),
        (staff_claims(email=""), "no email"),
        (staff_claims(email=None), "no email"),
    ],
)
def test_refused_identities(claims, reason_part):
    ok, reason = check_identity(claims, ALLOWED)
    assert not ok
    assert reason_part in reason


def test_unverified_email_refused():
    claims = staff_claims(verified="false")
    claims["google_user_data"]["verified_email"] = False
    ok, reason = check_identity(claims, ALLOWED)
    assert not ok and "verified" in reason


def test_no_claims_or_no_domains_refused():
    assert not check_identity(None, ALLOWED)[0]
    assert not check_identity(staff_claims(), [])[0]


# --------------------------------------------------------------- verifier


class FakeVerifier(TokenVerifier):
    """Maps token string -> claims (or None = Google says invalid)."""

    def __init__(self, table, raises=False):
        super().__init__(required_scopes=["openid"])
        self.table = table
        self.raises = raises
        self.calls = []

    async def verify_token(self, token):
        self.calls.append(token)
        if self.raises:
            raise RuntimeError("boom")
        claims = self.table.get(token)
        if claims is None:
            return None
        return AccessToken(
            token=token,
            client_id=claims.get("sub", "s"),
            scopes=["openid"],
            expires_at=int(time.time()) + 3600,
            claims=claims,
        )


TABLE = {
    "staff-token": staff_claims(),
    "outsider-token": {
        "sub": "999",
        "email": "outsider@gmail.com",
        "email_verified": "true",
        "google_user_data": {"email": "outsider@gmail.com", "verified_email": True},
    },
    "no-userinfo-token": {
        "sub": "1",
        "email": "bob@example.org",
        "email_verified": "true",
        "google_user_data": None,
    },
}


@pytest.mark.asyncio
async def test_verifier_passes_staff_and_refuses_outsider():
    v = DomainRestrictedTokenVerifier(FakeVerifier(TABLE), ALLOWED)
    assert (await v.verify_token("staff-token")).claims["email"] == "alice@example.org"
    assert await v.verify_token("outsider-token") is None
    assert await v.verify_token("unknown") is None


@pytest.mark.asyncio
async def test_verifier_inner_exception_fails_closed():
    v = DomainRestrictedTokenVerifier(FakeVerifier(TABLE, raises=True), ALLOWED)
    assert await v.verify_token("staff-token") is None


def _userinfo_client(status, body):
    def handler(request):
        return httpx.Response(status, json=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_verifier_retries_userinfo_when_inner_lost_it():
    client = _userinfo_client(
        200, {"email": "bob@example.org", "verified_email": True, "hd": "example.org"}
    )
    v = DomainRestrictedTokenVerifier(FakeVerifier(TABLE), ALLOWED, http_client=client)
    result = await v.verify_token("no-userinfo-token")
    assert result is not None
    assert result.claims["google_user_data"]["hd"] == "example.org"


@pytest.mark.asyncio
async def test_verifier_userinfo_retry_failure_fails_closed():
    v = DomainRestrictedTokenVerifier(
        FakeVerifier(TABLE), ALLOWED, http_client=_userinfo_client(500, {})
    )
    assert await v.verify_token("no-userinfo-token") is None


@pytest.mark.asyncio
async def test_verifier_userinfo_retry_cannot_launder_outsider():
    # Even if userinfo claims an allowed hd, the tokeninfo email must match.
    client = _userinfo_client(
        200,
        {"email": "alice@example.org", "verified_email": True, "hd": "example.org"},
    )
    table = {
        "t": {
            "sub": "1",
            "email": "x@gmail.com",
            "email_verified": "true",
            "google_user_data": None,
        }
    }
    v = DomainRestrictedTokenVerifier(FakeVerifier(table), ALLOWED, http_client=client)
    assert await v.verify_token("t") is None


def test_verifier_requires_domains():
    with pytest.raises(AllowedDomainsConfigError):
        DomainRestrictedTokenVerifier(FakeVerifier(TABLE), [])


# ---------------------------------------------- provider (sign-in + existing sessions)

BASE = "https://mcp.example.test"
REDIRECT = "https://claude.ai/api/mcp/auth_callback"


def _provider_kwargs(storage):
    return dict(
        client_id="cid.apps.googleusercontent.com",
        client_secret="client-secret-value",
        base_url=BASE,
        redirect_path="/oauth2callback",
        required_scopes=["openid"],
        client_storage=storage,
        jwt_signing_key="a-long-enough-jwt-signing-key",
    )


def _restricted(storage):
    p = DomainRestrictedGoogleProvider(
        allowed_domains=ALLOWED, **_provider_kwargs(storage)
    )
    p._token_validator._inner = FakeVerifier(TABLE)
    p.set_mcp_path("/mcp")
    return p


def _plain(storage):
    p = GoogleProvider(**_provider_kwargs(storage))
    p._token_validator = FakeVerifier(TABLE)
    p.set_mcp_path("/mcp")
    return p


CLIENT = OAuthClientInformationFull(
    client_id="client-1", redirect_uris=[REDIRECT], token_endpoint_auth_method="none"
)


async def _put_code(provider, upstream_access_token):
    code = f"code-{upstream_access_token}-{time.time()}"
    await provider._code_store.put(
        key=code,
        value=ClientCode(
            code=code,
            client_id="client-1",
            redirect_uri=REDIRECT,
            code_challenge="x",
            code_challenge_method="S256",
            scopes=["openid"],
            idp_tokens={
                "access_token": upstream_access_token,
                "refresh_token": f"refresh-for:{upstream_access_token}",
                "expires_in": 3600,
                "scope": "openid",
            },
            expires_at=time.time() + 300,
            created_at=time.time(),
        ),
    )
    auth_code = AuthorizationCode(
        code=code,
        scopes=["openid"],
        expires_at=time.time() + 300,
        client_id="client-1",
        code_challenge="x",
        redirect_uri=REDIRECT,
        redirect_uri_provided_explicitly=True,
    )
    return code, auth_code


async def _sign_in(provider, upstream_access_token):
    code, auth_code = await _put_code(provider, upstream_access_token)
    return code, await provider.exchange_authorization_code(CLIENT, auth_code)


def test_provider_adds_hd_hint_for_single_domain():
    p = _restricted(MemoryStore())
    assert p._extra_authorize_params["hd"] == "example.org"
    assert p._extra_authorize_params["access_type"] == "offline"


@pytest.mark.asyncio
async def test_sign_in_refuses_outsider_and_burns_code():
    p = _restricted(MemoryStore())
    code, auth_code = await _put_code(p, "outsider-token")
    with pytest.raises(TokenError) as ei:
        await p.exchange_authorization_code(CLIENT, auth_code)
    assert ei.value.error == "invalid_grant"
    assert "not permitted" in ei.value.error_description
    assert await p._code_store.get(key=code) is None


@pytest.mark.asyncio
async def test_sign_in_unverifiable_gets_retry_message():
    p = _restricted(MemoryStore())
    with pytest.raises(TokenError) as ei:
        await _sign_in(p, "unknown-token")  # Google says invalid / unreachable
    assert "try signing in again" in ei.value.error_description


@pytest.mark.asyncio
async def test_sign_in_allows_staff_and_requests_work():
    p = _restricted(MemoryStore())
    _, tokens = await _sign_in(p, "staff-token")
    loaded = await p.load_access_token(tokens.access_token)
    assert loaded is not None and loaded.claims["email"] == "alice@example.org"
    assert await p.verify_token(tokens.access_token) is not None


@pytest.mark.asyncio
async def test_existing_sessions_survive_for_staff_and_die_for_outsider():
    """Tokens issued BEFORE the restriction (plain GoogleProvider, same store and
    key) keep working for staff and stop working for an outsider."""
    store = MemoryStore()
    before = _plain(store)
    _, staff = await _sign_in(before, "staff-token")
    _, outsider = await _sign_in(before, "outsider-token")
    assert await before.load_access_token(outsider.access_token) is not None

    after = _restricted(store)  # same storage + signing key = server restart
    assert await after.load_access_token(staff.access_token) is not None
    assert await after.load_access_token(outsider.access_token) is None


# ------------------------------------------------------------ server wiring


def _oauth_config(external=False, enabled=True):
    return SimpleNamespace(
        is_oauth21_enabled=lambda: enabled,
        is_configured=lambda: True,
        is_public_client=lambda: False,
        is_external_oauth21_provider=lambda: external,
        client_id="client-id",
        client_secret="client-secret",
        get_oauth_base_url=lambda: BASE,
        redirect_path="/oauth2callback",
        port=8000,
        base_uri="http://localhost",
    )


@pytest.fixture
def http_server(monkeypatch):
    monkeypatch.setattr(server_module, "get_transport_mode", lambda: "streamable-http")
    monkeypatch.setattr(server_module, "set_auth_provider", lambda provider: None)
    monkeypatch.setattr(server_module, "_ensure_legacy_callback_route", lambda: None)
    monkeypatch.setattr(server_module, "_auth_provider", server_module._auth_provider)
    monkeypatch.setattr(server_module.server, "auth", server_module.server.auth)
    monkeypatch.setenv("WORKSPACE_MCP_OAUTH_PROXY_STORAGE_BACKEND", "memory")
    return monkeypatch


def test_server_uses_restricted_provider_when_configured(http_server):
    http_server.setenv(ALLOWED_DOMAINS_ENV, "example.org")
    http_server.setattr("auth.oauth_config.get_oauth_config", lambda: _oauth_config())
    server_module.configure_server_for_http()
    assert isinstance(server_module.server.auth, DomainRestrictedGoogleProvider)
    assert server_module.server.auth.allowed_domains == ALLOWED


def test_server_unrestricted_when_unset(http_server):
    http_server.delenv(ALLOWED_DOMAINS_ENV, raising=False)
    http_server.setattr("auth.oauth_config.get_oauth_config", lambda: _oauth_config())
    server_module.configure_server_for_http()
    assert type(server_module.server.auth) is GoogleProvider


def test_server_refuses_to_start_with_empty_value(http_server):
    http_server.setenv(ALLOWED_DOMAINS_ENV, " ")
    http_server.setattr("auth.oauth_config.get_oauth_config", lambda: _oauth_config())
    with pytest.raises(AllowedDomainsConfigError):
        server_module.configure_server_for_http()


def test_server_refuses_to_start_in_legacy_mode(http_server):
    http_server.setenv(ALLOWED_DOMAINS_ENV, "example.org")
    http_server.setattr(
        "auth.oauth_config.get_oauth_config", lambda: _oauth_config(enabled=False)
    )
    with pytest.raises(RuntimeError, match="requires OAuth 2.1"):
        server_module.configure_server_for_http()


def test_server_refuses_to_start_with_external_provider(http_server):
    http_server.setenv(ALLOWED_DOMAINS_ENV, "example.org")
    http_server.setattr(
        "auth.oauth_config.get_oauth_config", lambda: _oauth_config(external=True)
    )
    with pytest.raises(RuntimeError, match="external"):
        server_module.configure_server_for_http()


# ------------------------------------------------------- refresh-token grant


class FakeUpstreamOAuthClient:
    async def refresh_token(self, url, refresh_token, scope=None, **kw):
        # "refresh-for:<access token>" -> hand back that same upstream token
        return {"access_token": refresh_token.split(":", 1)[1], "expires_in": 3600}


async def _refresh(provider, tokens):
    provider._create_upstream_oauth_client = lambda: FakeUpstreamOAuthClient()
    rt = await provider.load_refresh_token(CLIENT, tokens.refresh_token)
    assert rt is not None
    return await provider.exchange_refresh_token(CLIENT, rt, ["openid"])


@pytest.mark.asyncio
async def test_refresh_grant_works_for_staff_session_from_before():
    store = MemoryStore()
    _, staff = await _sign_in(_plain(store), "staff-token")
    after = _restricted(store)
    new = await _refresh(after, staff)
    assert await after.load_access_token(new.access_token) is not None


@pytest.mark.asyncio
async def test_refresh_grant_refused_for_outsider_session_from_before():
    store = MemoryStore()
    _, outsider = await _sign_in(_plain(store), "outsider-token")
    after = _restricted(store)
    with pytest.raises(TokenError) as ei:
        await _refresh(after, outsider)
    assert ei.value.error == "invalid_grant"


@pytest.mark.asyncio
async def test_refresh_grant_not_blocked_by_transient_failure():
    store = MemoryStore()
    _, staff = await _sign_in(_plain(store), "staff-token")
    after = _restricted(store)
    after._domain_verifier._inner = FakeVerifier(TABLE, raises=True)  # Google down
    new = await _refresh(after, staff)  # must not raise: no forced sign-out
    assert new.access_token


@pytest.mark.asyncio
async def test_expired_upstream_is_silently_refreshed_for_staff_only():
    store = MemoryStore()
    before = _plain(store)
    _, staff = await _sign_in(before, "staff-token")
    _, outsider = await _sign_in(before, "outsider-token")
    after = _restricted(store)
    after._create_upstream_oauth_client = lambda: FakeUpstreamOAuthClient()
    # Expire both upstream tokens; verification of the stale token fails first.
    for tok in (staff, outsider):
        jti = after.jwt_issuer.verify_token(tok.access_token)["jti"]
        mapping = await after._jti_mapping_store.get(key=jti)
        up = await after._upstream_token_store.get(key=mapping.upstream_token_id)
        up.expires_at = time.time() - 10
        up.access_token = "expired-token"
        await after._upstream_token_store.put(key=up.upstream_token_id, value=up)
    after._domain_verifier._inner = FakeVerifier(TABLE)
    # staff: refresh-for:staff-token -> staff-token -> allowed
    assert await after.load_access_token(staff.access_token) is not None
    assert await after.load_access_token(outsider.access_token) is None


# ------------------------------------- real GoogleTokenVerifier claim shapes


def _google(userinfo_up=True):
    people = {
        "staff": {"email": "alice@example.org", "hd": "example.org", "sub": "11"},
        "outsider": {"email": "outsider@gmail.com", "hd": None, "sub": "22"},
    }
    state = {"userinfo_up": userinfo_up}

    def handler(request):
        if request.url.path == "/tokeninfo":
            who = people.get(request.url.params.get("access_token"))
            if not who:
                return httpx.Response(400, json={"error": "invalid_token"})
            return httpx.Response(
                200,
                json={
                    "aud": "cid",
                    "sub": who["sub"],
                    "scope": "openid https://www.googleapis.com/auth/userinfo.email",
                    "expires_in": "3599",
                    "email": who["email"],
                    "email_verified": "true",
                },
            )
        if request.url.path == "/oauth2/v2/userinfo":
            if not state["userinfo_up"]:
                return httpx.Response(503, json={})
            who = people.get(request.headers["authorization"].split()[-1])
            body = {"email": who["email"], "verified_email": True, "id": who["sub"]}
            if who["hd"]:
                body["hd"] = who["hd"]
            return httpx.Response(200, json=body)
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    kwargs = _provider_kwargs(MemoryStore())
    p = DomainRestrictedGoogleProvider(
        allowed_domains=ALLOWED, http_client=client, **kwargs
    )
    return p, state


@pytest.mark.asyncio
async def test_real_google_verifier_shapes():
    p, state = _google()
    assert await p._token_validator.verify_token("staff") is not None
    assert await p._token_validator.verify_token("outsider") is None
    # userinfo goes down: a recently accepted account keeps working (cached hd)...
    state["userinfo_up"] = False
    assert await p._token_validator.verify_token("staff") is not None
    # ...the outsider is still refused (tokeninfo email domain), definitively.
    result, definite = await p._domain_verifier.evaluate("outsider")
    assert result is None and definite


@pytest.mark.asyncio
async def test_real_google_verifier_unknown_user_userinfo_down_is_not_definite():
    p, _ = _google(userinfo_up=False)
    result, definite = await p._domain_verifier.evaluate("staff")
    assert result is None and not definite
