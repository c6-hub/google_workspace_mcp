"""
Restrict OAuth 2.1 sign-ins to Google accounts from specific Workspace domains.

Configure with ``WORKSPACE_MCP_ALLOWED_DOMAINS`` (comma-separated, e.g.
``example.org`` or ``example.org,example.com``). When it is set, an account is
accepted only if ALL of the following hold:

* Google says the email address is verified;
* the email address's domain (exact match, case-insensitive) is in the list;
* the Google Workspace hosted-domain claim (``hd``, from the userinfo
  endpoint) is present and is in the list. Consumer accounts (gmail.com and
  "Google accounts" made with a non-Google email) have no ``hd`` and are
  refused.

The check runs in two places:

1. At sign-in (``/token`` authorization-code exchange): a refused account gets
   ``invalid_grant`` and no FastMCP tokens are issued.
2. On EVERY authenticated request: the upstream Google token is re-verified on
   each request already (FastMCP token swap); the domain check is layered on
   that verification, so tokens issued before this setting existed stop
   working as soon as the server restarts with it.

Fail-closed rules:

* unset            -> no restriction (upstream default behaviour);
* set but empty or containing an invalid domain -> the server refuses to start;
* any missing / unparsable claim -> the request is refused.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Iterable, Optional

import httpx
from fastmcp.server.auth import TokenVerifier
from fastmcp.server.auth.auth import AccessToken
from fastmcp.server.auth.providers.google import GoogleProvider
from mcp.server.auth.provider import AuthorizationCode, RefreshToken, TokenError
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

logger = logging.getLogger(__name__)

ALLOWED_DOMAINS_ENV = "WORKSPACE_MCP_ALLOWED_DOMAINS"

_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"

# A DNS hostname: labels of letters/digits/hyphens, at least one dot, no
# leading/trailing hyphen in a label. Deliberately strict: no wildcards.
_DOMAIN_RE = re.compile(
    r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]$"
)


class AllowedDomainsConfigError(RuntimeError):
    """Raised when WORKSPACE_MCP_ALLOWED_DOMAINS is set but unusable."""


def parse_allowed_domains(raw: Optional[str]) -> Optional[frozenset[str]]:
    """Parse the env value.

    Returns None when the variable is unset (restriction disabled). Raises
    AllowedDomainsConfigError when it is set but empty or contains anything
    that is not a plain domain name, so a typo can never silently open the
    server.
    """
    if raw is None:
        return None
    parts = [p.strip().lower().lstrip("@") for p in raw.split(",")]
    parts = [p for p in parts if p]
    if not parts:
        raise AllowedDomainsConfigError(
            f"{ALLOWED_DOMAINS_ENV} is set but empty; refusing to start. "
            "Unset it to disable the restriction, or list at least one domain."
        )
    bad = [p for p in parts if not _DOMAIN_RE.match(p)]
    if bad:
        raise AllowedDomainsConfigError(
            f"{ALLOWED_DOMAINS_ENV} contains invalid domain(s) {bad!r}; refusing to start."
        )
    return frozenset(parts)


def get_allowed_domains_from_env() -> Optional[frozenset[str]]:
    return parse_allowed_domains(os.environ.get(ALLOWED_DOMAINS_ENV))


def _is_true(value: Any) -> bool:
    # Google tokeninfo returns "true"/"false" strings; userinfo returns booleans.
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return False


def _hosted_domain(claims: dict[str, Any]) -> Optional[str]:
    user_data = claims.get("google_user_data")
    hd = None
    if isinstance(user_data, dict):
        hd = user_data.get("hd")
    if hd is None:
        hd = claims.get("hd")
    if not isinstance(hd, str) or not hd.strip():
        return None
    return hd.strip().lower()


def check_identity(
    claims: Optional[dict[str, Any]], allowed_domains: Iterable[str]
) -> tuple[bool, str]:
    """Return (allowed, reason). Pure function; never raises."""
    try:
        allowed = frozenset(d.lower() for d in allowed_domains)
        if not allowed:
            return False, "no allowed domains configured"
        if not isinstance(claims, dict):
            return False, "no identity claims"

        email = claims.get("email")
        if not isinstance(email, str) or not email.strip():
            return False, "no email claim"
        email = email.strip().lower()
        local, sep, email_domain = email.rpartition("@")
        if not sep or not local or not email_domain:
            return False, "malformed email claim"

        verified = claims.get("email_verified")
        if not _is_true(verified):
            user_data = claims.get("google_user_data")
            if not (
                isinstance(user_data, dict)
                and _is_true(user_data.get("verified_email"))
            ):
                return False, "email not verified"

        if email_domain not in allowed:
            return False, f"email domain {email_domain!r} not allowed"

        hd = _hosted_domain(claims)
        if hd is None:
            return False, "no Google Workspace hosted-domain (hd) claim"
        if hd not in allowed:
            return False, f"hosted domain {hd!r} not allowed"

        return True, "ok"
    except Exception as exc:  # pragma: no cover - defensive, fail closed
        return False, f"identity check error: {type(exc).__name__}"


_POSITIVE_CACHE_TTL_SECONDS = 30 * 60
_POSITIVE_CACHE_MAX = 2048

_REFUSED_MESSAGE = (
    "This Google account is not permitted on this server. Sign in with your "
    "organisation's Google Workspace account."
)
_UNVERIFIABLE_MESSAGE = (
    "Could not verify your Google account right now. Please try signing in again."
)


class DomainRestrictedTokenVerifier(TokenVerifier):
    """Wraps a Google token verifier and refuses accounts outside the allowed domains.

    The inner verifier (tokeninfo) still runs on every call, so revoked or
    expired tokens are refused as before. Only the userinfo-derived ``hd`` of a
    recently ACCEPTED account is cached (per Google ``sub`` + email), so a
    transient userinfo failure does not lock out a known user. Refusals are
    never cached.
    """

    def __init__(
        self,
        inner: TokenVerifier,
        allowed_domains: Iterable[str],
        *,
        timeout_seconds: int = 10,
        http_client: Optional[httpx.AsyncClient] = None,
        positive_cache_ttl_seconds: float = _POSITIVE_CACHE_TTL_SECONDS,
    ):
        super().__init__(required_scopes=getattr(inner, "required_scopes", None))
        self._inner = inner
        self.allowed_domains = frozenset(d.lower() for d in allowed_domains)
        if not self.allowed_domains:
            raise AllowedDomainsConfigError("allowed_domains must not be empty")
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client
        self._cache_ttl = positive_cache_ttl_seconds
        # sub -> (expires_at, email, hd)
        self._positive: dict[str, tuple[float, str, str]] = {}

    async def _fetch_userinfo(self, token: str) -> Optional[dict[str, Any]]:
        try:
            if self._http_client is not None:
                resp = await self._http_client.get(
                    _USERINFO_URL, headers={"Authorization": f"Bearer {token}"}
                )
            else:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    resp = await client.get(
                        _USERINFO_URL, headers={"Authorization": f"Bearer {token}"}
                    )
            if resp.status_code != 200:
                return None
            data = resp.json()
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.debug("Domain restriction: userinfo retry failed: %s", exc)
            return None

    def _remember(self, claims: dict[str, Any]) -> None:
        sub = claims.get("sub")
        email = claims.get("email")
        hd = _hosted_domain(claims)
        if not (isinstance(sub, str) and isinstance(email, str) and hd):
            return
        if len(self._positive) >= _POSITIVE_CACHE_MAX:
            now = time.time()
            self._positive = {k: v for k, v in self._positive.items() if v[0] > now}
            if len(self._positive) >= _POSITIVE_CACHE_MAX:
                self._positive.clear()
        self._positive[sub] = (time.time() + self._cache_ttl, email.lower(), hd)

    def _cached_hd(self, claims: dict[str, Any]) -> Optional[str]:
        sub = claims.get("sub")
        email = claims.get("email")
        entry = self._positive.get(sub) if isinstance(sub, str) else None
        if not entry or not isinstance(email, str):
            return None
        expires_at, cached_email, hd = entry
        if expires_at <= time.time() or cached_email != email.strip().lower():
            return None
        return hd

    async def evaluate(self, token: str) -> tuple[Optional[AccessToken], bool]:
        """Return (accepted token or None, definite).

        ``definite`` is False when the refusal may be transient (Google
        unreachable, userinfo unavailable): callers must not treat it as proof
        the account is outside the allowed domains.
        """
        try:
            result = await self._inner.verify_token(token)
        except Exception as exc:
            logger.debug("Domain restriction: inner verifier raised: %s", exc)
            return None, False
        if result is None:
            # Invalid/expired token, or Google unreachable: not a domain verdict.
            return None, False

        claims = dict(result.claims or {})
        user_data_missing = not claims.get("google_user_data")
        # The inner Google verifier swallows userinfo failures, leaving no hd.
        # Retry userinfo once, then fall back to a recent positive verdict.
        if _hosted_domain(claims) is None and user_data_missing:
            user_data = await self._fetch_userinfo(token)
            if user_data:
                claims["google_user_data"] = user_data
                if not claims.get("email"):
                    claims["email"] = user_data.get("email")
                user_data_missing = False
            else:
                cached = self._cached_hd(claims)
                if cached:
                    claims["hd"] = cached
            result = result.model_copy(update={"claims": claims})

        allowed, reason = check_identity(claims, self.allowed_domains)
        if allowed:
            self._remember(claims)
            return result, True

        definite = not (user_data_missing and _hosted_domain(claims) is None) or (
            reason.startswith("email domain")
        )
        logger.warning(
            "Domain restriction: refused Google account %s (%s%s)",
            claims.get("email") or "<unknown>",
            reason,
            "" if definite else "; userinfo unavailable, may be transient",
        )
        return None, definite

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        result, _ = await self.evaluate(token)
        return result


class DomainRestrictedGoogleProvider(GoogleProvider):
    """GoogleProvider that only accepts accounts from the allowed domains.

    Storage, collection names and token formats are those of GoogleProvider;
    this subclass only adds checks, so existing sign-ins are kept.
    """

    def __init__(self, *, allowed_domains: Iterable[str], **kwargs: Any):
        domains = frozenset(d.lower() for d in allowed_domains)
        if not domains:
            raise AllowedDomainsConfigError("allowed_domains must not be empty")
        if len(domains) == 1:
            # UX hint only (Google pre-filters the account chooser); the real
            # check is server-side below.
            extra = dict(kwargs.pop("extra_authorize_params", None) or {})
            extra.setdefault("hd", next(iter(domains)))
            kwargs["extra_authorize_params"] = extra
        super().__init__(**kwargs)
        self.allowed_domains = domains
        self._domain_verifier = DomainRestrictedTokenVerifier(
            self._token_validator,
            domains,
            http_client=kwargs.get("http_client"),
        )
        self._token_validator = self._domain_verifier

    async def exchange_authorization_code(
        self,
        client: OAuthClientInformationFull,
        authorization_code: AuthorizationCode,
    ) -> OAuthToken:
        code_model = await self._code_store.get(key=authorization_code.code)
        if code_model is not None:
            idp_tokens = code_model.idp_tokens or {}
            access_token = idp_tokens.get("access_token")
            validated, definite = (
                await self._domain_verifier.evaluate(access_token)
                if isinstance(access_token, str) and access_token
                else (None, False)
            )
            if validated is None:
                await self._code_store.delete(key=authorization_code.code)
                raise TokenError(
                    "invalid_grant",
                    _REFUSED_MESSAGE if definite else _UNVERIFIABLE_MESSAGE,
                )
        return await super().exchange_authorization_code(client, authorization_code)

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        tokens = await super().exchange_refresh_token(client, refresh_token, scopes)
        # Stop an outsider's client from keeping a refresh loop alive. Only a
        # DEFINITE refusal blocks the grant: a transient Google failure must
        # never cost an allowed user their sign-in (requests are checked anyway).
        try:
            payload = self.jwt_issuer.verify_token(tokens.access_token)
            mapping = await self._jti_mapping_store.get(key=payload["jti"])
            upstream = (
                await self._upstream_token_store.get(key=mapping.upstream_token_id)
                if mapping
                else None
            )
            if upstream is None:
                return tokens
            validated, definite = await self._domain_verifier.evaluate(
                upstream.access_token
            )
        except Exception as exc:
            logger.debug("Domain restriction: refresh-grant check skipped: %s", exc)
            return tokens
        if validated is None and definite:
            raise TokenError("invalid_grant", _REFUSED_MESSAGE)
        return tokens
