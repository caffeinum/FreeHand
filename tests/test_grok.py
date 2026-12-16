"""Sign in with Grok: xAI's device authorization against a fake xAI sign-in service, the token on Chat Completions
requests, and where the sign-in may and may not be sent."""
from __future__ import annotations

import json
import stat
import uuid
from types import SimpleNamespace

import pytest

from fake_providers import FakeChat
from fakes import FakeXAIAuth, grok_signed_in, load_runtime, make_session, meta, signed_in_store
from repl_driver import wait_until
from freehand import cli, connections, session, ui
from freehand.runtime import agent as agent_mod
from freehand.runtime import auth, providers
from freehand.workbench import WorkbenchError

XAI = "https://api.x.ai/v1"


@pytest.fixture()
def fake_xai(monkeypatch):
    srv = FakeXAIAuth()
    monkeypatch.setenv("FREEHAND_XAI_AUTH_BASE", srv.url)
    yield srv
    srv.close()


def sign_in(srv, **kw):
    """Run the device sign-in with the waits recorded instead of slept; returns (record, what notify got, waits)."""
    shown, waits = [], []
    record = auth.grok_login(auth.Store(), lambda url, code: shown.append((url, code)), sleep=waits.append, **kw)
    return record, shown, waits


# ---- the device sign-in ------------------------------------------------------------------------------------------ #
def test_the_device_sign_in_waits_while_pending_and_keeps_the_tokens_privately(fake_xai, isolated_home):
    fake_xai.answers = ["authorization_pending", "authorization_pending"]
    record, shown, waits = sign_in(fake_xai)

    assert shown == [(f"{fake_xai.url}/device?user_code=ABCD-1234", "ABCD-1234")]
    assert waits == [3, 3, 3]                                   # the interval xAI asked for, before every poll
    assert fake_xai.device_forms == [{"client_id": auth.GROK_CLIENT_ID, "scope": auth.GROK_SCOPE,
                                      "referrer": "freehand"}]
    assert fake_xai.token_forms[-1] == {"grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                                        "client_id": auth.GROK_CLIENT_ID, "device_code": "device-1"}
    assert len(fake_xai.token_forms) == 3
    assert record["email"] == "dev@example.com" and record["client_id"] == auth.GROK_CLIENT_ID

    store = auth.Store()
    assert store.has_grok_login() and not store.has_login()
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    saved = json.loads(store.path.read_text())["grok"]
    assert saved["access_token"] == "grok-access-1" and saved["refresh_token"] == "grok-refresh-1"
    assert "id_token" not in saved                            # only who signed in is kept from it


def test_slow_down_lengthens_every_later_wait(fake_xai):
    fake_xai.answers = ["slow_down", "authorization_pending"]
    _, _, waits = sign_in(fake_xai)
    assert waits == [3, 8, 8]


@pytest.mark.parametrize("answer, said", [("expired_token", "code expired before it was confirmed"),
                                          ("access_denied", "declined"), ("invalid_client", "invalid_client")])
def test_a_code_that_expires_or_is_declined_ends_the_sign_in_and_saves_nothing(fake_xai, answer, said):
    fake_xai.answers = ["authorization_pending", answer]
    with pytest.raises(auth.AuthError, match=said):
        sign_in(fake_xai)
    assert not auth.Store().has_grok_login() and auth.Store().grok() is None


def test_waiting_ends_at_the_timeout(fake_xai):
    fake_xai.answers = ["authorization_pending"] * 10
    with pytest.raises(auth.AuthError, match="timed out"):
        sign_in(fake_xai, timeout=0)
    assert auth.Store().grok() is None


def test_the_client_id_can_be_overridden_and_refreshes_keep_the_one_signed_in_with(fake_xai, monkeypatch):
    monkeypatch.setenv("FREEHAND_XAI_CLIENT_ID", "my-registered-client")
    record, _, _ = sign_in(fake_xai)
    assert record["client_id"] == "my-registered-client"
    assert {f["client_id"] for f in fake_xai.device_forms + fake_xai.token_forms} == {"my-registered-client"}
    monkeypatch.delenv("FREEHAND_XAI_CLIENT_ID")
    assert auth.Store().grok_token(force_refresh=True) == "grok-access-2"
    assert fake_xai.token_forms[-1]["client_id"] == "my-registered-client"


# ---- refresh and sign-out ---------------------------------------------------------------------------------------- #
def test_a_token_near_expiry_is_refreshed_and_the_rotated_refresh_token_kept(fake_xai, isolated_home):
    grok_signed_in(isolated_home, expires_in=10)                # inside the refresh margin
    store = auth.Store()
    assert store.grok_token() == "grok-access-1"
    assert fake_xai.token_forms == [{"grant_type": "refresh_token", "client_id": auth.GROK_CLIENT_ID,
                                     "refresh_token": "grok-refresh-0"}]
    assert store.grok()["refresh_token"] == "grok-refresh-1"
    assert store.grok_token() == "grok-access-1" and len(fake_xai.token_forms) == 1    # still valid

    fake_xai.rotate = False                                     # a refresh may leave the refresh token out
    assert store.grok_token(force_refresh=True) == "grok-access-2"
    assert store.grok()["refresh_token"] == "grok-refresh-1"


def test_a_refused_refresh_signs_out_and_a_failing_service_is_only_retried(fake_xai, isolated_home):
    grok_signed_in(isolated_home, expires_in=10)
    store = auth.Store()
    fake_xai.refresh_error = (503, "temporarily_unavailable")
    with pytest.raises(auth.AuthError) as failed:
        store.grok_token()
    assert not isinstance(failed.value, auth.NeedLogin) and store.has_grok_login()

    fake_xai.refresh_error = (400, "invalid_grant")
    with pytest.raises(auth.NeedLogin, match="freehand login grok"):
        store.grok_token()
    assert not store.has_grok_login() and "access_token" not in store.grok()


def test_sign_out_revokes_the_refresh_token_and_leaves_chatgpt_alone(fake_xai, isolated_home):
    signed_in_store(isolated_home)
    grok_signed_in(isolated_home)
    store = auth.Store()
    assert auth.grok_logout(store) is True
    assert fake_xai.revoked == [{"token": "grok-refresh-0", "token_type_hint": "refresh_token",
                                 "client_id": auth.GROK_CLIENT_ID}]
    assert store.grok() is None and store.has_login() and store.active()["refresh_token"] == "refresh-0"


def test_sign_out_without_xai_reachable_still_forgets_the_sign_in(isolated_home, monkeypatch):
    monkeypatch.setenv("FREEHAND_XAI_AUTH_BASE", "http://127.0.0.1:9")     # nothing listens there
    grok_signed_in(isolated_home)
    assert auth.grok_logout(auth.Store()) is False and auth.Store().grok() is None


# ---- where the sign-in goes -------------------------------------------------------------------------------------- #
def test_the_grok_sign_in_is_sent_only_to_xai_whatever_auth_says(monkeypatch, isolated_home):
    chat = {"provider": "openai-chat", "api_base": XAI, "auth": "auto"}
    assert not agent_mod.grok_signs(chat)                                        # not signed in
    grok_signed_in(isolated_home)
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    monkeypatch.setenv("OTHER_KEY", "other-key")
    assert agent_mod.grok_signs(chat)                                            # over the preset's key, too
    assert agent_mod.grok_signs({**chat, "api_base": XAI + "/", "api_key_env": "XAI_API_KEY"})
    assert not agent_mod.grok_signs({**chat, "api_base": "http://127.0.0.1:4000/v1"})   # a gateway, a local server
    assert not agent_mod.grok_signs({**chat, "api_key_env": "OTHER_KEY"})        # a key of its own, named
    assert not agent_mod.grok_signs({**chat, "auth": "api_key"})
    assert not agent_mod.grok_signs({**chat, "provider": "openai-responses"})
    asked = {**chat, "auth": "grok", "api_key_env": "OTHER_KEY"}
    assert agent_mod.grok_signs(asked)                                           # asked for, at xAI's address
    for elsewhere in ({"api_base": "http://127.0.0.1:1/v1"}, {"api_base": "https://openrouter.ai/api/v1"},
                      {"provider": "openai-responses"}, {"gateway": {"api_base": "https://gw.example/v1"}}):
        assert not agent_mod.grok_signs({**asked, **elsewhere}), elsewhere
    assert not agent_mod.plan_signs({**chat, "auth": "grok"})


def test_auth_grok_at_another_address_stops_before_anything_is_sent(tmp_path, isolated_home):
    grok_signed_in(isolated_home)
    srv = FakeChat([{"content": "Hello."}])
    try:
        h = make_session(tmp_path, srv.url + "/v1", provider="openai-chat", auth="grok", model="grok-4.7",
                         pricing_per_token=None)
        assert load_runtime(h).Agent(h).run() != 0
    finally:
        srv.close()
    assert srv.headers == []
    assert meta(h)["status"] == "error" and auth.GROK_ADDRESS in meta(h)["finish_summary"]
    cfg = {"provider": "openai-chat", "api_base": srv.url + "/v1", "auth": "grok"}
    assert session.credentials_problem(cfg) == auth.GROK_ADDRESS
    assert session.credentials_problem({**cfg, "api_base": XAI}) is None


def test_the_sign_in_signs_chat_requests_and_a_refused_token_is_refreshed_once(tmp_path, fake_xai, isolated_home,
                                                                               monkeypatch):
    grok_signed_in(isolated_home)
    srv = FakeChat([("error", 401, {"error": {"message": "token expired"}}), {"content": "Hello."}])
    try:
        h = make_session(tmp_path, srv.url + "/v1", provider="openai-chat", auth="grok", model="grok-4.7",
                         pricing_per_token=None)
        rt = load_runtime(h)
        monkeypatch.setattr(rt._auth, "XAI_API_BASE", srv.url + "/v1")       # the fake stands in for xAI
        assert rt.Agent(h).run() == 0
    finally:
        srv.close()
    assert [x["authorization"] for x in srv.headers] == ["Bearer grok-access-0", "Bearer grok-access-1"]
    assert {x["x-grok-conv-id"] for x in srv.headers} == {str(uuid.UUID(meta(h)["session_id"]))}
    assert fake_xai.token_forms == [{"grant_type": "refresh_token", "client_id": auth.GROK_CLIENT_ID,
                                     "refresh_token": "grok-refresh-0"}]
    assert meta(h)["auth"] == "grok" and meta(h)["status"] == "done"
    for f in h.rglob("*"):                                      # the tokens stay in auth.json
        if f.is_file() and f.suffix in (".json", ".jsonl", ".md", ".log"):
            assert "grok-access" not in f.read_text(errors="replace"), f


def test_auto_sends_another_address_neither_the_sign_in_nor_the_conversation_id(tmp_path, isolated_home):
    grok_signed_in(isolated_home)
    srv = FakeChat([{"content": "Hello."}])
    try:
        h = make_session(tmp_path, srv.url + "/v1", provider="openai-chat", auth="auto", model="grok-4.7",
                         pricing_per_token=None)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert "authorization" not in srv.headers[0] and "x-grok-conv-id" not in srv.headers[0]


def test_xais_address_keeps_a_conversation_on_one_prompt_cache_with_a_key_too(monkeypatch):
    sent = []
    monkeypatch.setattr(providers.Chat, "body", lambda self, agent: {})
    monkeypatch.setattr(providers, "_post", lambda agent, url, headers, body, read: sent.append((url, headers))
                        or {"output": [], "usage": {}})
    sid = uuid.uuid4().hex
    for base in (XAI, "https://api.deepseek.com/v1"):
        agent = SimpleNamespace(cfg={"api_base": base}, meta={"session_id": sid}, sending=lambda body, key: None)
        providers.Chat().send(agent, "a-key", "api_key")
    assert sent[0] == (XAI + "/chat/completions", {"Content-Type": "application/json", "Authorization": "Bearer a-key",
                                                    "x-grok-conv-id": str(uuid.UUID(sid))})
    assert "x-grok-conv-id" not in sent[1][1]


def test_a_sign_in_xai_no_longer_accepts_says_how_to_sign_in_again(tmp_path, isolated_home):
    grok_signed_in(isolated_home)
    rt = load_runtime(make_session(tmp_path, "http://x/v1", provider="openai-chat", auth="grok"))
    a = rt.Agent(tmp_path / "session")
    a.meta["auth"] = "grok"
    text = a.failure_text(rt.ModelError(401, json.dumps({"error": {"message": "bad token"}})))
    assert "did not accept the Grok sign-in (HTTP 401): bad token." in text and "`freehand login grok`" in text


# ---- connections, the web page's services ------------------------------------------------------------------------ #
@pytest.mark.parametrize("config", [{"provider": "openai-chat", "auth": "grok", "api_base": "https://proxy.example/v1"},
                                    {"provider": "openai-chat", "auth": "grok"},
                                    {"provider": "openai-responses", "auth": "grok", "api_base": XAI},
                                    {"provider": "openai-chat", "auth": "grok", "api_base": XAI,
                                     "gateway": {"api_base": "https://gw.example/v1"}}])
def test_a_grok_sign_in_connection_must_be_to_xais_own_endpoint(config):
    with pytest.raises(WorkbenchError, match="Grok sign-in requires xAI's own"):
        connections.validate(config)


def test_a_grok_sign_in_connection_is_ready_once_signed_in(isolated_home):
    config = connections.validate({"provider": "openai-chat", "auth": "grok", "api_base": XAI})
    assert connections.credential(config) == {"source": "", "variable": "", "ready": False, "saved": False}
    assert session.credentials_problem(config) == "Not signed in with Grok. Run `freehand login grok`."
    grok_signed_in(isolated_home)
    assert connections.credential(config)["source"] == "sign-in" and session.credentials_problem(config) is None
    assert connections.label(config) == "Grok"
    preset = next(p for p in connections.overview()["presets"] if p["id"] == "grok")
    assert preset["config"] == {"provider": "openai-chat", "api_base": XAI, "model": "grok-4.7", "auth": "grok"}


def test_the_session_says_it_runs_on_the_subscription(isolated_home):
    cfg = {"provider": "openai-chat", "api_base": XAI, "api_key_env": "XAI_API_KEY", "auth": "auto"}
    assert ui.service_text(cfg) == "xAI API"
    grok_signed_in(isolated_home)
    assert ui.service_text(cfg) == "SuperGrok plan" and ui.service_text(cfg, "api_key") == "xAI API"
    agent = SimpleNamespace(cfg=cfg, meta={"auth": "grok", "cost_usd": 0.5, "input_tokens": 10, "cost_known": True})
    assert ui.plan_text(agent) == "Using SuperGrok plan" and ui.cost_text(agent) == "≈$0.50 at API prices"


# ---- the command line -------------------------------------------------------------------------------------------- #
def test_login_grok_signs_in_becomes_the_default_and_logout_revokes(tmp_path, fake_xai, monkeypatch, capsys):
    fake_xai.interval = 0.01
    monkeypatch.setattr("webbrowser.open", lambda url: pytest.fail("--no-browser opened a browser"))
    assert cli.main(["login", "grok", "--no-browser"]) == 0
    out = capsys.readouterr().out
    assert f"Open {fake_xai.url}/device?user_code=ABCD-1234 and confirm the code ABCD-1234." in out
    assert "Signed in with Grok as dev@example.com." in out and "New sessions use Grok" in out
    settings = session.load_settings()
    assert (settings["provider"], settings["api_base"], settings["auth"]) == ("openai-chat", XAI, "grok")
    cfg = json.loads((session.create(tmp_path, interactive=True) / "config.json").read_text())
    assert cfg["model"] == "grok-4.7" and cfg["auth"] == "grok" and session.credentials_problem(cfg) is None

    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "Signed in with Grok as dev@example.com" in out and "Grok access token: valid for" in out

    listed = []
    monkeypatch.setattr(auth, "list_models", lambda token, base, timeout=5: listed.append((token, base))
                        or [{"slug": "grok-4.7", "name": "grok-4.7"}])
    assert cli.main(["models"]) == 0 and "grok-4.7" in capsys.readouterr().out
    assert listed == [("grok-access-1", XAI)]

    assert cli.main(["logout", "grok"]) == 0
    out = capsys.readouterr()
    assert "Signed out of Grok; xAI revoked the sign-in." in out.out
    assert fake_xai.revoked[0]["token"] == "grok-refresh-1" and not auth.Store().has_grok_login()
    assert "grok-access" not in out.out + out.err
    assert cli.main(["logout", "grok"]) == 0 and "Not signed in with Grok." in capsys.readouterr().out


def test_login_grok_leaves_another_default_unless_asked(fake_xai, monkeypatch, capsys):
    fake_xai.interval = 0.01
    auth.Store().set_api_key("OPENAI_API_KEY", "sk-openai")
    assert cli.main(["login", "grok", "--no-browser"]) == 0
    assert "--default" in capsys.readouterr().out and "provider" not in session.load_settings()
    assert cli.main(["login", "grok", "--no-browser", "--default"]) == 0
    assert session.load_settings()["auth"] == "grok"


def test_login_xai_still_saves_an_api_key(monkeypatch, capsys):
    import io
    import sys
    monkeypatch.setattr(sys, "stdin", io.StringIO("xai-key-typed\n"))
    assert cli.main(["login", "xai"]) == 0
    assert auth.Store().api_keys() == {"XAI_API_KEY": "xai-key-typed"} and auth.Store().grok() is None
    settings = session.load_settings()
    assert settings["api_key_env"] == "XAI_API_KEY" and settings["auth"] == "api_key"


def test_choosing_the_xai_key_after_grok_makes_the_key_sign(fake_xai, monkeypatch, capsys):
    import io
    import sys
    fake_xai.interval = 0.01
    old_xai = {"api_base": XAI, "api_key_env": "XAI_API_KEY", "model": "grok-4.7"}     # saved before auth was written
    session.set_default_provider("openai-chat", old_xai)
    assert cli.main(["login", "grok", "--no-browser", "--default"]) == 0
    assert agent_mod.grok_signs(session.load_settings())
    monkeypatch.setattr(sys, "stdin", io.StringIO("xai-key-typed\n"))
    assert cli.main(["login", "xai", "--default"]) == 0
    assert "New sessions use xAI" in capsys.readouterr().out
    settings = session.load_settings()
    assert settings["auth"] == "api_key" and not agent_mod.grok_signs(settings)
    assert connections.credential(settings)["source"] == "saved"


def test_an_address_for_another_service_never_gets_a_grok_default(tmp_path, isolated_home, monkeypatch):
    grok_signed_in(isolated_home)
    session.set_default_provider("openai-chat", session.service_settings("grok"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    other = {"provider": "openai-chat", "api_base": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY"}
    for overrides in (other, {"api_base": "https://openrouter.ai/api/v1", "model": "x/y"}):
        cfg = session.new_config(tmp_path, interactive=False, overrides=overrides)
        assert cfg["auth"] == "auto" and not agent_mod.grok_signs(cfg), overrides
    assert session.new_config(tmp_path, interactive=False, overrides=other)["api_key_env"] == "DEEPSEEK_API_KEY"
    kept = session.new_config(tmp_path, interactive=False, overrides={"api_base": XAI + "/", "model": "grok-5"})
    assert kept["auth"] == "grok" and agent_mod.grok_signs(kept)
    asked = session.new_config(tmp_path, interactive=False, overrides={**other, "auth": "grok"})
    assert asked["auth"] == "grok" and session.credentials_problem(asked) == auth.GROK_ADDRESS


# ---- the web page ------------------------------------------------------------------------------------------------ #
def test_the_page_signs_in_with_grok_shows_it_and_signs_out(tmp_path, fake_xai):
    from test_server import Client
    fake_xai.interval = 0.01
    c = Client(tmp_path)
    try:
        status, got = c.request("/api/login", {"service": "grok"})
        assert status == 200 and got["signin"]["service"] == "grok" and got["signin"]["code"] == "ABCD-1234"
        assert got["signin"]["url"] == f"{fake_xai.url}/device?user_code=ABCD-1234"
        wait_until(lambda: c.request("/api/settings")[1]["signin"]["done"], what="the Grok sign-in")
        shown = c.request("/api/settings")[1]
        row = next(r for r in shown["credentials"] if r["id"] == "grok")
        assert row["present"] and row["source"] == "sign-in" and row["detail"] == "dev@example.com"
        assert "grok-access" not in json.dumps(shown) and "grok-refresh" not in json.dumps(shown)
        assert c.request("/api/provider", {"service": "grok"})[1]["current"] == "grok"
        assert session.read_settings()["auth"] == "grok"
        shown = c.request("/api/logout", {"service": "grok"})[1]
        assert not next(r for r in shown["credentials"] if r["id"] == "grok")["present"]
        assert fake_xai.revoked and not auth.Store().has_grok_login()
    finally:
        c.close()


def test_the_page_switches_from_grok_to_the_xai_key(tmp_path, isolated_home):
    from test_server import Client
    grok_signed_in(isolated_home)
    auth.Store().set_api_key("XAI_API_KEY", "xai-key")
    c = Client(tmp_path)
    try:
        assert c.request("/api/provider", {"service": "grok"})[1]["current"] == "grok"
        assert c.request("/api/provider", {"service": "xai"})[1]["current"] == "xai"
        settings = session.read_settings()
        assert settings["auth"] == "api_key" and not agent_mod.grok_signs(settings)
        assert c.request("/api/provider", {"service": "grok"})[1]["current"] == "grok"
    finally:
        c.close()


def test_chatgpt_sign_out_keeps_a_grok_refresh_saved_meanwhile(isolated_home, monkeypatch):
    from fakes import FakeAuth
    srv = FakeAuth()
    monkeypatch.setenv("FREEHAND_AUTH_BASE", srv.url)
    signed_in_store(isolated_home)
    grok_signed_in(isolated_home)
    store, revoke = auth.Store(), auth.post_form

    def another_process_refreshes_grok(url, fields, timeout=60):
        data = json.loads(store.path.read_text())
        data["grok"]["refresh_token"] = "grok-refresh-rotated"
        store.path.write_text(json.dumps(data))
        return revoke(url, fields, timeout=timeout)
    monkeypatch.setattr(auth, "post_form", another_process_refreshes_grok)
    try:
        assert auth.logout(store) is True
    finally:
        srv.close()
    assert store.grok()["refresh_token"] == "grok-refresh-rotated" and not store.has_login()


def test_check_grok_checks_the_sign_in_and_never_a_key(monkeypatch, capsys):
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    assert cli.main(["check", "grok"]) == 1
    assert "Not signed in with Grok. Run `freehand login grok`." in capsys.readouterr().err
