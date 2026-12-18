"""Plan limits: the Codex app server is a scripted stand-in; nothing here reaches a real service."""
import json
import os
import stat
import sys

import pytest

import test_workbench
from freehand import limits

client = test_workbench.client          # the fixture, under its own name here
get = test_workbench.get

FAKE = '''#!{python}
import json, sys
reply = json.loads({reply!r})
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "account/rateLimits/read":
        print(json.dumps({{"id": msg["id"], **reply}}), flush=True)
    else:
        print(json.dumps({{"method": "noise"}}), flush=True)      # notifications arrive between replies
        print(json.dumps({{"id": msg["id"], "result": {{}}}}), flush=True)
'''
SNAPSHOT = {"limitId": "codex", "planType": "plus",
            "primary": {"usedPercent": 4, "windowDurationMins": 300, "resetsAt": 1796487151},
            "secondary": {"usedPercent": 41.5, "windowDurationMins": 10080, "resetsAt": 1797074431}}


@pytest.fixture()
def codex(tmp_path, monkeypatch):
    def install(reply):
        path = tmp_path / "bin" / "codex"
        path.parent.mkdir(exist_ok=True)
        path.write_text(FAKE.format(python=sys.executable, reply=json.dumps(reply)), encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("PATH", str(path.parent) + os.pathsep + os.environ["PATH"])
    limits._cache.clear()
    yield install
    limits._cache.clear()


@pytest.mark.skipif(os.name == "nt", reason="the stand-in is a script with a shebang line")
def test_chatgpt_limits_come_from_the_codex_app_server(codex):
    codex({"result": {"rateLimits": {}, "rateLimitsByLimitId": {"codex": SNAPSHOT}}})
    found = limits.read("chatgpt")
    assert found["state"] == "ok" and found["plan"] == "plus" and found["source"] == "Codex CLI"
    assert found["service"] == "ChatGPT plan"           # the name a session on this plan has: how the page pairs them
    assert found["windows"] == [
        {"id": "primary", "used_percent": 4.0, "minutes": 300, "resets_at": 1796487151.0},
        {"id": "secondary", "used_percent": 41.5, "minutes": 10080, "resets_at": 1797074431.0}]
    codex({"error": {"code": -32603, "message": "should not be asked again within the cache time"}})
    assert limits.read("chatgpt") is found
    assert limits.read("chatgpt", fresh=True)["state"] == "error"


@pytest.mark.skipif(os.name == "nt", reason="the stand-in is a script with a shebang line")
def test_an_expired_codex_sign_in_asks_for_a_login(codex):
    codex({"error": {"code": -32603, "message": "failed to fetch codex rate limits: 401 Unauthorized; body=..."}})
    found = limits.read("chatgpt")
    assert found["state"] == "signed_out" and found["login"] == "codex login" and "windows" not in found


def test_without_codex_the_row_says_how_to_get_it(monkeypatch):
    limits._cache.clear()
    monkeypatch.setattr(limits, "find_codex", lambda: None)
    found = limits.read("chatgpt", fresh=True)
    assert found["state"] == "missing" and found["install"] == "npm install -g @openai/codex"
    assert found["manage"] == "https://chatgpt.com/settings/usage"
    assert limits.read("anthropic") is None             # nothing reports it, so nothing is shown


def test_limits_lists_only_services_in_use_that_can_report(client, monkeypatch):
    limits._cache.clear()
    monkeypatch.setattr(limits, "find_codex", lambda: None)
    rows = [{"id": "chatgpt", "name": "ChatGPT", "present": False}, {"id": "anthropic", "name": "Anthropic",
                                                                   "present": True}]
    monkeypatch.setattr(client.hub, "credentials", lambda: rows)
    assert get(client, "limits")[1] == {"items": []}
    rows[0]["present"] = True
    items = get(client, "limits")[1]["items"]
    assert [(r["id"], r["name"], r["state"]) for r in items] == [("chatgpt", "ChatGPT", "missing")]


@pytest.mark.skipif(os.name == "nt", reason="the stand-in is a script with a shebang line")
def test_install_runs_the_fixed_npm_command_only_when_confirmed(client, tmp_path, monkeypatch):
    bin_dir, log = tmp_path / "bin", tmp_path / "npm.log"
    bin_dir.mkdir()
    npm = bin_dir / "npm"                   # "installs" by writing a codex next to itself, and records its arguments
    npm.write_text(f"#!{sys.executable}\nimport sys, pathlib\npathlib.Path({str(log)!r}).write_text(' '.join("
                   f"sys.argv[1:]))\nc = pathlib.Path({str(bin_dir / 'codex')!r})\nc.write_text('#!/bin/sh\\n')\n"
                   "c.chmod(0o755)\n", encoding="utf-8")
    npm.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr(limits.Path, "home", lambda: tmp_path)
    limits._cache.clear()
    assert limits.read("chatgpt")["can_install"] is True
    post = test_workbench.post
    assert post(client, "limits-install", service="chatgpt")[0] == 400 and not log.exists()
    assert post(client, "limits-install", service="chatgpt; rm -rf ~", confirm=True)[1]["ok"] is False
    assert not log.exists()
    assert post(client, "limits-install", service="chatgpt", confirm=True)[1]["ok"] is True
    assert log.read_text() == "install -g @openai/codex"
    assert limits.find_codex() == str(bin_dir / "codex") and "chatgpt" not in limits._cache


def test_the_sidebar_names_the_service_in_use(monkeypatch, tmp_path):
    from freehand import ui
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    assert ui.service_text({"provider": "anthropic"}) == "Anthropic API"
    for cfg in ({"provider": "anthropic", "api_base": "http://127.0.0.1:4000"},     # one gateway, three APIs
                {"provider": "openai-responses", "api_base": "http://127.0.0.1:4000/v1"},
                {"provider": "openai-chat", "api_base": "http://127.0.0.1:4000/v1"}):
        assert ui.service_text(cfg) == "127.0.0.1:4000"
    assert ui.service_text({"provider": "copilot"}) == "GitHub Copilot"
    assert ui.service_text({"provider": "openai-responses", "auth": "api_key"}) == "OpenAI API"
    assert ui.service_text({"provider": "openai-responses", "auth": "auto"}, "chatgpt") == "ChatGPT plan"
    assert ui.service_text({"provider": "openai-chat", "api_base": "https://llm.example/v1"}) == "llm.example"
    assert ui.service_text({"provider": "openai-chat"}) == "No service set"


def test_usage_rows_say_which_service_and_whether_a_plan_paid(client):
    from freehand import ui
    from test_no_project import record
    sid = test_workbench.create(client, True)
    c = client.hub.controller(sid)
    record(c.dir, "A task", 1)

    def row():
        return next(r for r in get(client, "usage")[1]["items"] if r["id"] == sid)
    config = json.loads((c.dir / "config.json").read_text(encoding="utf-8"))
    assert row()["service"] == ui.service_text(config) and row()["plan"] is (row()["service"] in ui.PLAN_SERVICES)
    c.agent.meta["auth"] = "chatgpt"                    # as after a call signed with the ChatGPT sign-in
    c.agent.save_meta()
    config.update(provider="openai-responses", api_base="https://api.openai.com/v1")
    (c.dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert (row()["service"], row()["plan"]) == ("ChatGPT plan", True)


# ---- Grok: the SuperGrok plan's weekly pool, from a fake of the grok CLI's proxy -------------------------------- #
BILLING = {"config": {"currentPeriod": {"type": "USAGE_PERIOD_TYPE_WEEKLY", "start": "2026-12-14T23:28:08.375+00:00",
                                        "end": "2026-12-21T23:28:08.375+00:00"},
                      "creditUsagePercent": 13.0, "isUnifiedBillingUser": True,
                      "productUsage": [{"product": "GrokBot", "usagePercent": 11.0}]}}


@pytest.fixture()
def grok_proxy(monkeypatch, isolated_home):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from fakes import grok_signed_in
    state = {"billing": (200, BILLING), "settings": (200, {"subscription_tier_display": "SuperGrok Plus"}),
             "seen": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["seen"].append((self.path, self.headers.get("Authorization"),
                                  self.headers.get("x-grok-client-version")))
            status, body = state["billing" if self.path.startswith("/v1/billing") else "settings"]
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html" if isinstance(body, bytes) else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("FREEHAND_GROK_PROXY_BASE", f"http://127.0.0.1:{httpd.server_address[1]}")
    # the same fake answers POST /oauth2/token with 501, a refusal that is not one of the terminal OAuth codes
    monkeypatch.setenv("FREEHAND_XAI_AUTH_BASE", f"http://127.0.0.1:{httpd.server_address[1]}")
    grok_signed_in(isolated_home)
    limits._cache.clear()
    yield state
    limits._cache.clear()
    httpd.shutdown()
    httpd.server_close()


def test_grok_limits_are_the_weekly_pool_the_proxy_reports_to_the_sign_in(grok_proxy):
    found = limits.read("grok")
    assert found["state"] == "ok" and found["plan"] == "SuperGrok Plus" and found["service"] == "SuperGrok plan"
    assert found["windows"] == [{"id": "weekly", "used_percent": 13.0, "minutes": 10080,
                                 "resets_at": 1797895688.375}]
    assert {(p.split("?")[0], auth, v) for p, auth, v in grok_proxy["seen"]} == {
        ("/v1/billing", "Bearer grok-access-0", "1.0.0"), ("/v1/settings", "Bearer grok-access-0", "1.0.0")}


def test_grok_usage_left_out_at_zero_reads_as_none_used(grok_proxy):
    config = {k: v for k, v in BILLING["config"].items() if k != "creditUsagePercent"}
    grok_proxy["billing"] = (200, {"config": config})
    assert limits.read("grok")["windows"][0]["used_percent"] == 0.0


def test_grok_times_in_nanoseconds_read_on_every_python(grok_proxy):
    period = {"type": "USAGE_PERIOD_TYPE_WEEKLY", "start": "2026-12-14T23:28:08.375123456Z",
              "end": "2026-12-21T23:28:08.5Z"}
    grok_proxy["billing"] = (200, {"config": {**BILLING["config"], "currentPeriod": period}})
    window = limits.read("grok")["windows"][0]
    assert window["minutes"] == 10080 and window["resets_at"] == 1797895688.5


@pytest.mark.parametrize("answer, state", [
    ((401, {"error": "Invalid or expired credentials"}), "signed_out"),
    ((401, b"<html>Unauthorized</html>"), "signed_out"),
    ((403, b""), "signed_out"),
    ((500, [1]), "error"),
    ((502, "oops"), "error"),
    ((502, b"<html>Bad Gateway</html>"), "error"),
    ((200, {"error": "Your Grok CLI version (none) is outdated"}), "error"),
    ((200, {"config": {"creditUsagePercent": 5}}), "error"),
    ((200, {"config": {"currentPeriod": {"start": "last Monday"}}}), "error"),
    ((200, {"config": {"currentPeriod": {"end": "2026-12-21T23:28:08"}}}), "error"),
    ((200, b"<html>maintenance</html>"), "error"),
])
def test_grok_limits_say_why_there_is_no_ring(grok_proxy, answer, state):
    grok_proxy["billing"] = answer
    found = limits.read("grok")
    assert found["state"] == state and "windows" not in found and found["detail"]
    if answer[0] >= 400 and not (isinstance(answer[1], dict) and answer[1].get("error")):
        assert found["detail"] == f"HTTP {answer[0]}"


def test_grok_refresh_that_fails_for_a_passing_reason_is_an_error_of_its_own_row(grok_proxy, isolated_home):
    from fakes import grok_signed_in
    grok_signed_in(isolated_home, expires_in=-60)
    found = limits.read("grok")
    assert found["state"] == "error" and "HTTP 501" in found["detail"] and "grok-" not in found["detail"]
    assert grok_proxy["seen"] == []
    assert json.loads((isolated_home / "auth.json").read_text())["grok"]["refresh_token"] == "grok-refresh-0"


def test_grok_limits_survive_a_garbled_http_answer(grok_proxy, monkeypatch):
    import http.client

    def garbled(*args, **kwargs):
        raise http.client.BadStatusLine("garbage")
    monkeypatch.setattr(limits.urllib.request, "urlopen", garbled)
    assert limits.read("grok")["state"] == "error"


def test_grok_limits_without_a_sign_in_ask_for_one(isolated_home):
    limits._cache.clear()
    found = limits.read("grok", fresh=True)
    assert found["state"] == "signed_out" and found["login"] == "freehand login grok"
