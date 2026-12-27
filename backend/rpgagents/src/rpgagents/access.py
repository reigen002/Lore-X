"""Owner identities come only from server configuration or a local session."""
import hmac
import ipaddress
import json
import os
import re
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

def configured_tokens():
    raw = os.getenv("LORE_X_API_TOKENS")
    if raw is None:
        return {}
    try:
        pairs = json.loads(raw, object_pairs_hook=lambda items: items)
        if not raw.lstrip().startswith("{") or not pairs:
            raise ValueError
        tokens = {}
        for name, token in pairs:
            if (not isinstance(token, str) or not re.fullmatch(r"[!-~]{32,512}", token)
                    or not re.fullmatch(r"[\w.-]{1,64}", name) or name in tokens or token in tokens.values()):
                raise ValueError
            tokens[name] = token
        return tokens
    except (ValueError, TypeError):
        raise ValueError("LORE_X_API_TOKENS must map distinct profile names to unique bearer tokens") from None


def token_owner(tokens, supplied):
    if supplied and supplied.isascii():
        for name, token in tokens.items():
            if hmac.compare_digest(token, supplied):
                return "profile:" + name
    return None


def mcp_owner():
    tokens = configured_tokens()
    if not tokens:
        return "local"
    owner = token_owner(tokens, os.getenv("LORE_X_MCP_TOKEN"))
    if not owner:
        raise ValueError("Configure LORE_X_MCP_TOKEN for this MCP server")
    return owner


class AccessPolicy:
    def __init__(self):
        self.tokens = configured_tokens()
        self.origins = {f"http://{host}:{port}" for host in ("localhost", "127.0.0.1", "[::1]")
                        for port in (3000, 8000, 8001)}
        for origin in os.getenv("LORE_X_ORIGINS", "").split(","):
            if origin.strip():
                if not re.fullmatch(r"https?://[^/*\s?#@]+", origin.strip()):
                    raise ValueError("LORE_X_ORIGINS must contain explicit HTTP(S) origins")
                self.origins.add(origin.strip())

    def owner(self, request: Request):
        origin = request.headers.get("origin")
        if origin is not None and origin not in self.origins:
            raise HTTPException(403, "Browser origin is not allowed")
        if self.tokens:
            scheme, _, secret = request.headers.get("authorization", "").partition(" ")
            owner = token_owner(self.tokens, secret) if scheme.lower() == "bearer" else None
            if owner is None:
                raise HTTPException(401, "Enter a valid access token in Settings", headers={"WWW-Authenticate": "Bearer"})
            return owner
        self.require_local(request)
        return "local"

    @staticmethod
    def require_local(request: Request, *, local_origin=False):
        try:
            local = request.client and ipaddress.ip_address(request.client.host).is_loopback
            origin = request.headers.get("origin")
            if local_origin and origin and urlsplit(origin).hostname not in _LOCAL_HOSTS:
                local = False
        except ValueError:
            local = False
        if not local or request.url.hostname not in _LOCAL_HOSTS:
            raise HTTPException(403, "Local access only")
