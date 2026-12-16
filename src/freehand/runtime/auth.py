"""Sign in with ChatGPT: OpenAI's documented self-serve flow for open-source, locally run apps.

Docs: developers.openai.com/siwc/token-sharing-open-source (sign-in, token-reference, errors-and-recovery).
The first sign-in registers this app with `client_id=dynamic_agent_client`; OpenAI returns an issued client ID bound to
the user and workspace, which every later sign-in and refresh uses. The access token is a Bearer token for the normal
`api.openai.com/v1/responses` endpoint and draws on the user's ChatGPT plan usage.

Sign in with Grok: xAI's OAuth device authorization (RFC 8628) gives a Bearer token for `api.x.ai/v1` that draws on the
person's SuperGrok subscription. It is kept under "grok" in the same file.

Credentials live in $FREEHAND_HOME/auth.json (default ~/.freehand), written atomically with mode 0600. Tokens are never
logged or printed. Standard library only, Python 3.9+.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import fcntl
except ImportError:  # Windows: refreshes are not serialized across processes
    fcntl = None  # type: ignore[assignment]

try:
    from .. import __version__ as _version
except (ImportError, ValueError):  # copied into a container, where the package around it is absent
    _version = ""
# Some gateways refuse urllib's own "Python-urllib/3.x" (Cloudflare answers 403, error 1010).
USER_AGENT = f"freehand/{_version}" if _version else "freehand"

AGENT_NAME = "Freehand"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"
RESOURCE = "https://api.openai.com/v1"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPE = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
CALLBACK_PATH = "/auth/callback"
DEFAULT_PORT = 1455
USAGE_URL = "https://chatgpt.com/settings/usage"
REFRESH_MARGIN_S = 300           # refresh this close to expiry so no request starts with a token about to lapse
# Refresh errors after which the token set is unusable: clear it and sign in again with the issued client ID.
TERMINAL_REFRESH_ERRORS = {"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
                           "refresh_token_invalidated", "refresh_token_reused"}
# xAI registers no clients for other apps: the sign-in uses the public client of xAI's own grok CLI.
GROK_CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
GROK_SCOPE = "openid profile email offline_access grok-cli:access api:access"
GROK_LOGIN = "`freehand login grok`"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
XAI_API_BASE = "https://api.x.ai/v1"    # the only address the Grok sign-in is ever sent to, whatever auth says
GROK_ADDRESS = f"Grok sign-in requires xAI's own Chat Completions endpoint, {XAI_API_BASE}."
XAI_KEY_ENV = "XAI_API_KEY"
SUBSCRIPTIONS = ("chatgpt", "grok")     # sign-ins paid by the month: their cost is only what the tokens would cost


class AuthError(Exception):
    """A sign-in or refresh problem; temporary unless it is a NeedLogin."""


class NeedLogin(AuthError):
    """No usable credentials: the user has to run `freehand login`."""


_PRIVATE_HOMES: set[str] = set()


def home() -> Path:
    """$FREEHAND_HOME (default ~/.freehand), kept private to its owner (0700) like ~/.ssh.

    Everything under it (sessions, transcripts, traces, snapshots, logs) is written with the default umask, so the
    directory itself is what keeps other local accounts out. A home created or left wider by an older version is
    tightened the first time this process uses it."""
    path = Path(os.environ.get("FREEHAND_HOME") or (Path.home() / ".freehand"))
    key = str(path)
    if key not in _PRIVATE_HOMES:
        _PRIVATE_HOMES.add(key)
        with contextlib.suppress(OSError):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            if path.stat().st_mode & 0o077 and path.stat().st_uid == os.getuid():
                path.chmod(0o700)
    return path


def auth_base() -> str:
    return (os.environ.get("FREEHAND_AUTH_BASE") or "https://auth.openai.com").rstrip("/")


def grok_auth_base() -> str:
    return (os.environ.get("FREEHAND_XAI_AUTH_BASE") or "https://auth.x.ai").rstrip("/")


def grok_client_id() -> str:
    return os.environ.get("FREEHAND_XAI_CLIENT_ID") or GROK_CLIENT_ID


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def jwt_claims(token: str) -> dict[str, Any]:
    try:
        payload = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except Exception as exc:  # noqa: BLE001
        raise AuthError(f"malformed ID token ({exc})") from None


def error_code(body: str) -> str | None:
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if isinstance(err, dict):
        return err.get("code") or err.get("type")
    return err if isinstance(err, str) else data.get("code")


def post_form(url: str, fields: dict[str, str], timeout: float = 60) -> dict[str, Any]:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(fields).encode(), method="POST", headers={
        "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json",
        "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw) if raw.strip() else {}


def get_json(url: str, token: str | None = None, timeout: float = 60) -> Any:
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
        return json.loads(resp.read())


# ----------------------------------------------------------------------------------------------------------------- #
class Store:
    """auth.json: {"active": <subject>, "accounts": {<subject>: record}}, plus a stable per-install host ID."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else home()
        self.path = self.root / "auth.json"

    def load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        data.setdefault("active", None)
        data.setdefault("accounts", {})
        return data

    def _write_private(self, path: Path, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)

    def save(self, data: dict[str, Any]) -> None:
        self._write_private(self.path, json.dumps(data, indent=1) + "\n")

    def host_id(self) -> str:
        """Opaque, stable, per-install ID (urn:uuid form), created once before the first sign-in."""
        path = self.root / "host_id"
        try:
            value = path.read_text(encoding="utf-8").strip()
            if value.startswith("urn:uuid:"):
                return value
        except FileNotFoundError:
            pass
        value = f"urn:uuid:{uuid.uuid4()}"
        self._write_private(path, value + "\n")
        return value

    def active(self) -> dict[str, Any] | None:
        data = self.load()
        return data["accounts"].get(data["active"]) if data["active"] else None

    def has_login(self) -> bool:
        acct = self.active()
        return bool(acct and acct.get("refresh_token") and acct.get("plan_usage"))

    def api_keys(self) -> dict[str, str]:
        """API keys saved with `freehand login <provider>`, each under the name of the environment variable it
        stands in for (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...)."""
        try:
            keys = self.load().get("api_keys")
        except (OSError, ValueError):
            return {}
        return {k: v for k, v in keys.items() if isinstance(v, str) and v} if isinstance(keys, dict) else {}

    def set_api_key(self, name: str, value: str | None) -> bool:
        """Save a key under *name*, or remove it with None. Returns whether anything changed."""
        with self._locked():
            data = self.load()
            keys = data.get("api_keys") if isinstance(data.get("api_keys"), dict) else {}
            if value is None and name not in keys:
                return False
            if value is None:
                keys.pop(name)
            else:
                keys[name] = value
            data["api_keys"] = keys
            self.save(data)
            return True

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize refreshes across processes: refresh tokens rotate, and a race invalidates one of them."""
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(self.root / "auth.lock", "a") as f:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl:
                    fcntl.flock(f, fcntl.LOCK_UN)

    def access_token(self, force_refresh: bool = False, timeout: float = 60) -> str:
        """A valid access token for the active account, refreshing it when it is near expiry (or when forced)."""
        acct = self.active()
        if not acct or not acct.get("refresh_token"):
            raise NeedLogin("not signed in with ChatGPT; run `freehand login`")
        if not force_refresh and float(acct.get("expires_at") or 0) - REFRESH_MARGIN_S > time.time():
            return acct["access_token"]
        seen = acct.get("access_token")
        with self._locked():
            data = self.load()                       # another process may have refreshed while we waited
            acct = data["accounts"].get(data["active"]) if data["active"] else None
            if not acct or not acct.get("refresh_token"):
                raise NeedLogin("not signed in with ChatGPT; run `freehand login`")
            fresh = float(acct.get("expires_at") or 0) - REFRESH_MARGIN_S > time.time()
            if fresh and (not force_refresh or acct.get("access_token") != seen):
                return acct["access_token"]
            try:
                token = post_form(f"{auth_base()}/api/accounts/oauth/token", {
                    "grant_type": "refresh_token", "client_id": acct["client_id"],
                    "refresh_token": acct["refresh_token"], "resource": RESOURCE},
                    timeout=timeout)                # no scope: keep the grant
            except urllib.error.HTTPError as exc:
                code = error_code(exc.read().decode("utf-8", "replace"))
                if code in TERMINAL_REFRESH_ERRORS:
                    _clear_tokens(acct)
                    self.save(data)
                    raise NeedLogin(f"the ChatGPT sign-in is no longer valid ({code}); run `freehand login`") from None
                raise AuthError(f"token refresh failed (HTTP {exc.code}, {code or 'no error code'})") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as exc:
                raise AuthError(f"token refresh failed ({exc.__class__.__name__})") from None
            _apply_token_response(acct, token)
            self.save(data)
            return acct["access_token"]

    def grok(self) -> dict[str, Any] | None:
        return self.load().get("grok")

    def has_grok_login(self) -> bool:
        record = self.grok()
        return bool(record and record.get("refresh_token"))

    def grok_token(self, force_refresh: bool = False, timeout: float = 60) -> str:
        """A valid access token from the Grok sign-in, refreshed like access_token() refreshes ChatGPT's."""
        record = self.grok()
        if not record or not record.get("refresh_token"):
            raise NeedLogin(f"not signed in with Grok; run {GROK_LOGIN}")
        if not force_refresh and float(record["expires_at"]) - REFRESH_MARGIN_S > time.time():
            return record["access_token"]
        seen = record.get("access_token")
        with self._locked():
            data = self.load()                       # another process may have refreshed while we waited
            record = data.get("grok")
            if not record or not record.get("refresh_token"):
                raise NeedLogin(f"not signed in with Grok; run {GROK_LOGIN}")
            fresh = float(record["expires_at"]) - REFRESH_MARGIN_S > time.time()
            if fresh and (not force_refresh or record.get("access_token") != seen):
                return record["access_token"]
            try:
                token = grok_post("/oauth2/token", {"grant_type": "refresh_token", "client_id": record["client_id"],
                                                    "refresh_token": record["refresh_token"]}, timeout=timeout)
            except OAuthRefused as exc:
                if exc.code not in TERMINAL_REFRESH_ERRORS:
                    raise
                _clear_tokens(record)
                self.save(data)
                raise NeedLogin(f"the Grok sign-in is no longer valid ({exc.code}); run {GROK_LOGIN}") from None
            _apply_grok_tokens(record, token)
            self.save(data)
            return record["access_token"]


def _clear_tokens(acct: dict[str, Any]) -> None:
    for key in ("access_token", "refresh_token", "id_token", "expires_at"):
        acct.pop(key, None)


def _apply_token_response(acct: dict[str, Any], token: dict[str, Any]) -> None:
    """Replace access token, expiry, scopes and (rotated) refresh token together."""
    for field in ("access_token", "refresh_token", "expires_in"):
        if not token.get(field):
            raise AuthError(f"token response is missing {field}")
    scopes = str(token.get("scope") or "").split() or acct.get("scopes") or []
    acct.update(access_token=token["access_token"], refresh_token=token["refresh_token"],
                token_type=token.get("token_type") or "Bearer", expires_at=time.time() + float(token["expires_in"]),
                scopes=scopes, plan_usage=PLAN_SCOPE in scopes, saved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if token.get("id_token"):
        acct["id_token"] = token["id_token"]


# ----------------------------------------------------------------------------------------------------------------- #
class _Callback:
    """Loopback listener for the browser redirect. It is started before the browser opens."""

    def __init__(self, state: str, port: int) -> None:
        self.state = state
        self.result: dict[str, str] = {}
        self.done = threading.Event()
        cb = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _page(self, status: int, text: str) -> None:
                body = (f"<!doctype html><meta charset=utf-8><title>Freehand</title>"
                        f"<body style='font-family:system-ui;padding:3em'><p>{text}</p></body>").encode()
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                url = urllib.parse.urlsplit(self.path)
                if url.path != CALLBACK_PATH:
                    self._page(404, "Not found.")
                    return
                q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
                if q.get("state") != cb.state:              # validate state before anything else
                    self._page(400, "This sign-in link does not match the pending Freehand sign-in.")
                    return
                if q.get("error"):
                    self._page(400, "ChatGPT was not connected. You can close this window.")
                elif not q.get("code"):
                    self._page(400, "The callback did not contain an authorization code.")
                    q = {"error": "missing_code"}
                else:
                    self._page(200, "Signed in. You can close this window and return to the terminal.")
                cb.result = q
                cb.done.set()

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            if port == 0:
                raise
            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)   # only the port may vary
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.port}{CALLBACK_PATH}"   # 127.0.0.1, never localhost

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def check_id_token(id_token: str, client_id: str, nonce: str) -> dict[str, Any]:
    """Validate the ID token's claims. It comes straight from the token endpoint over TLS, which OpenID Connect Core
    (3.1.3.7) accepts in place of checking the signature; the standard library has no RS256 verifier."""
    claims = jwt_claims(id_token)
    aud = claims.get("aud")
    if claims.get("iss") != auth_base():
        raise AuthError("ID token issuer does not match")
    if client_id not in (aud if isinstance(aud, list) else [aud]):
        raise AuthError("ID token audience does not match the issued client ID")
    if float(claims.get("exp") or 0) < time.time() - 60:
        raise AuthError("ID token has expired")
    if claims.get("nonce") != nonce:
        raise AuthError("ID token nonce does not match this sign-in")
    if not claims.get("sub"):
        raise AuthError("ID token has no subject")
    return claims


def login(store: Store, *, new_account: bool = False, port: int = DEFAULT_PORT,
          open_browser: Callable[[str], Any] | None = None, notify: Callable[[str], Any] = print,
          timeout: float = 600) -> tuple[dict[str, Any], bool]:
    """Run the browser sign-in. Returns (account record, first_sign_in)."""
    host_id = store.host_id()
    existing = None if new_account else store.active()
    reauth = bool(existing and existing.get("client_id"))
    client_id = existing["client_id"] if reauth else DYNAMIC_CLIENT_ID
    verifier = b64url(secrets.token_bytes(32))
    state, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    cb = _Callback(state, port)
    try:
        params = {"client_id": client_id, "response_type": "code", "redirect_uri": cb.redirect_uri,
                  "scope": SCOPE, "resource": RESOURCE, "state": state, "nonce": nonce,
                  "code_challenge": b64url(hashlib.sha256(verifier.encode()).digest()),
                  "code_challenge_method": "S256", "ext_agent_host_id": host_id}
        if reauth:
            if existing.get("email"):
                params["login_hint"] = existing["email"]
        else:
            params["agent_name_hint"] = AGENT_NAME          # first registration only
        url = f"{auth_base()}/api/accounts/authorize?{urllib.parse.urlencode(params)}"
        notify(f"Continue with ChatGPT in your browser. If it does not open, visit:\n{url}")
        if open_browser is None:
            import webbrowser
            open_browser = webbrowser.open
        open_browser(url)
        if not cb.done.wait(timeout):
            raise AuthError("timed out waiting for the browser sign-in")
        result = cb.result
    finally:
        cb.close()
    if result.get("error"):
        raise AuthError(f"ChatGPT sign-in was not completed ({result['error']})")
    issued = result.get("client_id")
    if reauth:
        if issued and issued != client_id:
            raise AuthError("the callback returned a different client ID than this registration; not saved")
        issued = client_id
    elif not issued or issued == DYNAMIC_CLIENT_ID:
        raise AuthError("registration incomplete: the callback did not contain an issued client ID")
    try:
        token = post_form(f"{auth_base()}/api/accounts/oauth/token", {
            "grant_type": "authorization_code", "client_id": issued, "code": result["code"],
            "code_verifier": verifier, "redirect_uri": cb.redirect_uri, "resource": RESOURCE})
    except urllib.error.HTTPError as exc:
        code = error_code(exc.read().decode("utf-8", "replace"))
        raise AuthError(f"code exchange failed (HTTP {exc.code}, {code or 'no error code'}); run `freehand login` again") from None
    if not token.get("id_token"):
        raise AuthError("token response did not contain an ID token")
    claims = check_id_token(token["id_token"], issued, nonce)
    if reauth and existing.get("subject") and claims["sub"] != existing["subject"]:
        raise AuthError("signed in as a different account; use `freehand login --new-account` to add it")
    with store._locked():                   # the file also holds the Grok sign-in, whose refreshes rotate its token
        data = store.load()
        acct = data["accounts"].get(claims["sub"]) or {}
        first = not acct.get("client_id")
        acct.update(subject=claims["sub"], email=claims.get("email"), issuer=claims.get("iss"),
                    client_id=issued, ext_agent_host_id=host_id)
        _apply_token_response(acct, token)
        data["accounts"][claims["sub"]] = acct
        data["active"] = claims["sub"]
        store.save(data)
    return acct, first


def logout(store: Store) -> bool:
    """Revoke the refresh token, then clear the tokens. Keeps the issued client ID and the host ID.
    Returns whether revocation was confirmed."""
    data = store.load()
    subject = data["active"]
    acct = data["accounts"].get(subject) if subject else None
    if not acct or not acct.get("refresh_token"):
        return True
    revoked = False
    for attempt in range(3):
        try:
            endpoint = get_json(f"{auth_base()}/.well-known/openid-configuration")["revocation_endpoint"]
            post_form(endpoint, {"token": acct["refresh_token"], "token_type_hint": "refresh_token",
                                 "client_id": acct["client_id"]})
            revoked = True
            break
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError):
            pass
        time.sleep(1.0 * (attempt + 1))
    # Read again: while OpenAI was asked, another process may have saved a Grok refresh (which rotates its refresh
    # token) or a key, and the snapshot from before would put the retired values back.
    with store._locked():
        data = store.load()
        acct = data["accounts"].get(subject)
        if acct:
            _clear_tokens(acct)
            store.save(data)
    return revoked


def list_models(token: str, api_base: str = RESOURCE, timeout: float = 5) -> list[dict[str, Any]]:
    """Models this credential may use, in the server's order. Plan sign-in returns {"models": [...]} with slug,
    display_name and visibility (show only "list"); an API key returns the standard {"data": [{"id": ...}]}."""
    data = get_json(f"{api_base.rstrip('/')}/models", token, timeout=timeout)
    if isinstance(data.get("models"), list):
        return [{"slug": m.get("slug"), "name": m.get("display_name") or m.get("slug")}
                for m in data["models"] if m.get("visibility", "list") == "list" and m.get("slug")]
    return [{"slug": m.get("id"), "name": m.get("id")} for m in data.get("data") or [] if m.get("id")]


# ---- Google Cloud (Vertex AI) -------------------------------------------------------------------------------------- #
# Vertex AI takes no API key: requests carry an access token from the person's Google sign-in (Application Default
# Credentials: `gcloud auth application-default login`, a service account's file, or the metadata server of a Google
# machine). Google's own library reads and refreshes it; it is an optional dependency, imported only here, so that
# this module still imports with nothing but the standard library.
GOOGLE_INSTALL = "Vertex AI needs Google's sign-in library: pip install 'freehand-ai[vertex]'"
GOOGLE_LOGIN = "Not signed in to Google Cloud. Run `gcloud auth application-default login`."
GOOGLE_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
_google: dict[str, Any] = {}
_google_lock = threading.Lock()


def google_credentials_file() -> Path | None:
    """Where Application Default Credentials are kept on this machine, when they are; None on a Google machine that
    has only its metadata server."""
    named = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if named:
        return Path(named).expanduser()
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "gcloud"
    else:
        root = Path(os.environ.get("CLOUDSDK_CONFIG") or Path.home() / ".config" / "gcloud")
    found = root / "application_default_credentials.json"
    return found if found.is_file() else None


def google_installed() -> bool:
    """Whether Google's sign-in library is there to import (`freehand-ai[vertex]`), without importing it."""
    try:
        return importlib.util.find_spec("google.auth") is not None
    except (ImportError, ValueError):       # no "google" package at all, or one without a spec
        return False


def google_problem() -> str | None:
    """Why there is no Google sign-in to use, in words for the person; None when there seems to be one. Reads files
    only: whether the sign-in still works is learned when a token is asked for."""
    if not google_installed():
        return GOOGLE_INSTALL
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") and not google_credentials_file().is_file():
        return f"GOOGLE_APPLICATION_CREDENTIALS names {google_credentials_file()}, which does not exist."
    return None if google_credentials_file() else GOOGLE_LOGIN


def google_token(force_refresh: bool = False) -> str:
    """An access token from the Google sign-in, refreshed when it is about to expire (they last an hour) or when
    *force_refresh* (the service refused the last one). NeedLogin when there is none to use; AuthError when Google
    could not be reached, which is worth retrying."""
    try:
        import google.auth
        import google.auth.exceptions
        import google.auth.transport.requests
    except ImportError:
        raise NeedLogin(GOOGLE_INSTALL) from None
    with _google_lock:
        try:
            creds = _google.get("credentials")
            if creds is None:
                creds, _ = google.auth.default(scopes=list(GOOGLE_SCOPES))
                _google["credentials"] = creds
            if force_refresh or not creds.valid or not creds.token:
                creds.refresh(google.auth.transport.requests.Request())
        except google.auth.exceptions.DefaultCredentialsError:
            raise NeedLogin(GOOGLE_LOGIN) from None
        except google.auth.exceptions.RefreshError as exc:
            _google.clear()                 # a revoked or expired sign-in: read it again once the person renews it
            raise NeedLogin(f"The Google sign-in could not be refreshed ({exc}). Run "
                            "`gcloud auth application-default login`.") from None
        except google.auth.exceptions.TransportError as exc:
            raise AuthError(f"Google's sign-in service could not be reached: {exc}") from None
        return str(creds.token)


# ---- Grok (xAI) ---------------------------------------------------------------------------------------------------- #
class OAuthRefused(AuthError):
    """xAI's sign-in service answered with an OAuth error (RFC 6749 5.2, RFC 8628 3.5); *code* is its error code."""

    def __init__(self, status: int, code: str | None) -> None:
        super().__init__(f"xAI's sign-in service refused (HTTP {status}, {code or 'no error code'})")
        self.status = status
        self.code = code


def grok_post(path: str, fields: dict[str, str], timeout: float = 60) -> dict[str, Any]:
    try:
        return post_form(f"{grok_auth_base()}{path}", fields, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise OAuthRefused(exc.code, error_code(exc.read().decode("utf-8", "replace"))) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise AuthError(f"xAI's sign-in service could not be reached ({exc.__class__.__name__})") from None
    except ValueError:
        raise AuthError("xAI's sign-in service answered with something other than JSON") from None


def _apply_grok_tokens(record: dict[str, Any], token: dict[str, Any]) -> None:
    """Take a token response into the Grok record. A refresh may leave the refresh token out: the one there is then
    stays valid (RFC 6749 6)."""
    if not token.get("access_token"):
        raise AuthError("xAI's token response has no access token")
    refresh = token.get("refresh_token") or record.get("refresh_token")
    if not refresh:
        raise AuthError("xAI's token response has no refresh token, so the sign-in could not be kept")
    if token.get("expires_in"):
        expires_at = time.time() + float(token["expires_in"])
    else:                       # expires_in is only recommended: then the access token's own expiry
        try:
            expires_at = float(jwt_claims(token["access_token"])["exp"])
        except (AuthError, KeyError, TypeError, ValueError):
            raise AuthError("xAI's token response does not say when the access token expires") from None
    record.update(access_token=token["access_token"], refresh_token=refresh, expires_at=expires_at,
                  saved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if token.get("id_token"):   # shown to the person only: who signed in
        record["email"] = jwt_claims(token["id_token"]).get("email")


def grok_login(store: Store, notify: Callable[[str, str], Any], *, sleep: Callable[[float], Any] = time.sleep,
               timeout: float = 900) -> dict[str, Any]:
    """xAI's device sign-in: *notify* is given the page where the person confirms the sign-in and the code it shows,
    then the token endpoint is asked, as often as xAI allows, until they have. Returns the saved record."""
    client_id = grok_client_id()
    device = grok_post("/oauth2/device/code", {"client_id": client_id, "scope": GROK_SCOPE, "referrer": "freehand"})
    for field in ("device_code", "user_code", "verification_uri"):
        if not device.get(field):
            raise AuthError(f"xAI's device authorization answer has no {field}")
    notify(device.get("verification_uri_complete") or device["verification_uri"], device["user_code"])
    interval = float(device.get("interval") or 5)       # RFC 8628 3.2: five seconds when xAI names none
    deadline = time.monotonic() + timeout
    while True:
        sleep(interval)
        if time.monotonic() > deadline:
            raise AuthError("timed out waiting for the code to be confirmed")
        try:
            token = grok_post("/oauth2/token", {"grant_type": DEVICE_GRANT, "client_id": client_id,
                                                "device_code": device["device_code"]})
            break
        except OAuthRefused as exc:
            if exc.code == "authorization_pending":
                continue
            if exc.code == "slow_down":
                interval += 5                           # RFC 8628 3.5: for this and every later request
                continue
            if exc.code == "expired_token":
                raise AuthError(f"the code expired before it was confirmed; run {GROK_LOGIN} again") from None
            if exc.code == "access_denied":
                raise AuthError("the sign-in was declined on xAI's page") from None
            raise
    record: dict[str, Any] = {"client_id": client_id}
    _apply_grok_tokens(record, token)
    with store._locked():
        data = store.load()
        data["grok"] = record
        store.save(data)
    return record


def grok_logout(store: Store) -> bool:
    """Forget the Grok sign-in, after asking xAI to revoke its refresh token at the revocation endpoint its OpenID
    configuration names. Returns whether xAI confirmed that; the sign-in is removed here either way."""
    record = store.grok()
    if not record:
        return True
    revoked = not record.get("refresh_token")             # already cleared: nothing left to revoke
    if not revoked:
        try:
            config = get_json(f"{grok_auth_base()}/.well-known/openid-configuration", timeout=10)
            post_form(config["revocation_endpoint"], {"token": record["refresh_token"],
                                                      "token_type_hint": "refresh_token",
                                                      "client_id": record["client_id"]}, timeout=10)
            revoked = True
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError, TypeError):
            pass                                          # the return value tells the person it was not confirmed
    with store._locked():
        data = store.load()
        data.pop("grok", None)
        store.save(data)
    return revoked
