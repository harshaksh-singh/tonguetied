"""Static checks on the chat page, and that the service serves it with the API contract the page relies on."""

import base64
import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tonguetied.rules_agent import respond
from tonguetied.serve import app as app_module
from tonguetied.serve.agent import Model, Router
from tonguetied.serve.app import NewSession, create_app

PAGE = Path(app_module.__file__).parent / "static" / "index.html"
HTML = PAGE.read_text(encoding="utf-8")
SCRIPTS = re.findall(r"<script>(.*?)</script>", HTML, re.S)
STYLES = re.findall(r"<style>(.*?)</style>", HTML, re.S)
JS = "".join(SCRIPTS)
CSS = "".join(STYLES)

REQUIRED_IDS = {
    "banner", "rules-note", "consent", "consent-title", "consent-status", "notice", "notice-summary", "notice-list",
    "notice-version", "notice-err", "notice-retry", "consent-form", "age", "agree", "evalopt", "invite", "start",
    "consent-err", "chat", "log", "typing", "chat-status", "chat-err", "chat-err-text", "retry", "send", "text", "go",
    "manage", "delete", "delete-confirm", "delete-yes", "delete-no", "delete-err",
}  # fmt: skip


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))


def parsed() -> Page:
    p = Page()
    p.feed(HTML)
    return p


def by_id() -> dict[str, tuple[str, dict[str, str | None]]]:
    return {str(a["id"]): (t, a) for t, a in parsed().tags if a.get("id")}


def sha256(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


def test_page_is_self_contained() -> None:
    assert len(SCRIPTS) == 1 and len(STYLES) == 1
    assert not re.search(r"https?://|//[a-z0-9.-]+\.[a-z]{2,}/", HTML, re.I), "no external URLs, fonts or CDNs"
    assert "@import" not in CSS and "url(" not in CSS and "@font-face" not in CSS
    for tag, attrs in parsed().tags:
        assert not (tag == "script" and "src" in attrs) and tag not in {"link", "iframe", "object", "embed", "img"}


def test_csp_safe_markup_and_script() -> None:
    for tag, attrs in parsed().tags:
        handlers = [a for a in attrs if a.startswith("on")]
        assert not handlers, f"inline handler on <{tag}>: {handlers}"
        assert "style" not in attrs, f"style attribute on <{tag}> is blocked by the CSP"
        assert not str(attrs.get("href", "")).lower().startswith("javascript:")
    for banned in ("eval(", "new Function", "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert banned not in JS, banned
    assert not re.search(r"set(Timeout|Interval)\(\s*['\"`]", JS), "string timers are eval"
    assert not re.search(r"\b(alert|confirm|prompt)\(", JS), "no blocking dialogs"
    assert not re.search(r"\.on[a-z]+\s*=", JS), "use addEventListener"


def test_meta_csp_hashes_match_the_inline_blocks() -> None:
    meta = [a for t, a in parsed().tags if t == "meta" and a.get("http-equiv") == "Content-Security-Policy"]
    assert len(meta) == 1
    policy = {d.split()[0]: d.split()[1:] for d in str(meta[0]["content"]).split(";") if d.strip()}
    assert policy["default-src"] == ["'self'"] and policy["connect-src"] == ["'self'"]
    assert policy["object-src"] == ["'none'"] and policy["base-uri"] == ["'none'"]
    expected = (sha256(SCRIPTS[0]), sha256(STYLES[0]))
    assert (policy["script-src"], policy["style-src"]) == ([expected[0]], [expected[1]]), (
        f"after editing the page set script-src {expected[0]}; style-src {expected[1]}"
    )
    assert "unsafe-inline" not in HTML and "unsafe-eval" not in HTML
    assert HTML.index('http-equiv="Content-Security-Policy"') < HTML.index("<style>")


def test_required_elements_and_accessibility() -> None:
    ids = by_id()
    assert ids.keys() >= REQUIRED_IDS, REQUIRED_IDS - ids.keys()
    tags = parsed().tags
    assert ("html", {"lang": "en"}) in tags
    assert any(
        t == "meta" and a.get("name") == "viewport" and "width=device-width" in str(a["content"]) for t, a in tags
    )
    log = ids["log"][1]
    assert log["aria-live"] == "polite" and log["role"] == "log"
    for alert in ("notice-err", "chat-err", "consent-err", "delete-err"):
        assert ids[alert][1].get("role") == "alert"
    labelled = {a["for"] for t, a in tags if t == "label" and a.get("for")}
    # A checkbox is labelled by the <label> that wraps it.
    wrapped = set(re.findall(r'<label[^>]*>\s*<input type="checkbox" id="([a-z-]+)"', HTML))
    for tag, attrs in tags:
        if tag in {"input", "textarea", "select"}:
            assert attrs["id"] in labelled | wrapped, f"unlabelled {tag}#{attrs['id']}"
    for tag, attrs in tags:
        if tag == "button":
            assert attrs.get("type") in {"button", "submit"}, f"button#{attrs.get('id')} needs an explicit type"
    assert ids["delete"][1]["aria-controls"] == "delete-confirm" and ids["delete"][1]["aria-expanded"] == "false"
    assert ids["text"][1]["maxlength"] == "1000" and ids["invite"][1]["maxlength"] == "64"
    assert "isComposing" in JS, "Enter that confirms an IME candidate must not send"


def test_banner_says_unofficial_and_not_irctc() -> None:
    banner = re.search(r'(<p id="banner"[^>]*>)(.*?)</p>', HTML, re.S)
    assert banner and "Unofficial, not IRCTC" in banner.group(2) and "hidden" not in banner.group(1)


def test_styles_cover_dark_mode_motion_narrow_screens_and_devanagari() -> None:
    assert "prefers-color-scheme: dark" in CSS and "prefers-reduced-motion: reduce" in CSS
    assert "[hidden] { display: none !important; }" in CSS
    font = re.search(r"font: [^;]+;", CSS, re.S)
    assert font and "system-ui" in font.group(0) and "Devanagari" in font.group(0)
    widths = [int(w) for w in re.findall(r"(?<![-\w])(?:min-)?width:\s*(\d+)px", CSS)]
    assert all(w <= 360 for w in widths), "nothing may force the page wider than a 360px phone"
    assert "overflow-wrap: anywhere" in CSS


def test_session_storage_is_always_guarded() -> None:
    lines = [line for line in JS.splitlines() if "sessionStorage" in line and not line.strip().startswith("//")]
    assert lines and all("try {" in line for line in lines), lines
    assert "localStorage" not in JS


def test_every_error_status_the_api_returns_is_handled() -> None:
    source = Path(app_module.__file__).read_text(encoding="utf-8")
    codes = {int(c) for c in re.findall(r"HTTP_(\d{3})_", source)} | {
        int(c) for c in re.findall(r"status_code=(\d{3})", source)
    }
    errors = {c for c in codes if c >= 400} | {400, 401, 403, 422, 429, 503}
    for code in sorted(errors):
        assert re.search(rf"case {code}:", JS), f"the page does not handle HTTP {code}"
    for kind in ('"network"', '"timeout"', '"unreadable"', "AbortController"):
        assert kind in JS
    assert re.search(r"case 401:[^}]*expired: true", JS) and re.search(r"case 429:[^}]*quota: true", JS)


def test_page_sends_what_the_api_reads() -> None:
    for field in NewSession.model_fields:
        assert f"{field}:" in JS, f"the consent form never sends {field}"
    assert '"/v1/notice"' in JS and '"/v1/sessions"' in JS and "/messages`" in JS and 'method: "DELETE"' in JS
    assert 'headers.Authorization = "Bearer "' in JS


def function_body(name: str) -> str:
    start = JS.index(f"function {name}(")
    end = JS.find("\n  }\n", start)
    return JS[start:end]


def test_a_changed_notice_deletes_the_old_session_before_a_new_one() -> None:
    assert re.search(r"case 409:[^}]*notice: true", JS)
    sending = function_body("send")
    branch = sending[sending.index("if (x.notice)") :]
    branch = branch[: branch.index("return;")]
    assert "showConsent(" in branch and "loadNotice()" in branch and "clearSession" not in branch
    starting = function_body("startSession")
    assert starting.index("deleteOldSession()") < starting.index('api("/v1/sessions"')
    dropping = function_body("deleteOldSession")
    assert 'method: "DELETE", auth: true' in dropping and dropping.index("api(") < dropping.index("clearSession()")


def test_a_401_on_delete_is_described_honestly() -> None:
    deleting = function_body("deleteData")
    assert "no longer exists" not in deleting
    assert "can no longer prove it owns that session" in deleting and "If it was deleted before" in deleting


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    router = Router(Model("rules", respond))
    return TestClient(create_app(router=router, db=str(tmp_path / "f.db"), invite_codes=set(), admin_token="adm"))


def test_root_serves_the_page(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert r.text == HTML


def test_api_shapes_match_what_the_page_reads(client: TestClient) -> None:
    notice = client.get("/v1/notice").json()
    assert (
        isinstance(notice["summary"], str) and isinstance(notice["data"], list) and isinstance(notice["version"], str)
    )
    assert "rules_version" in notice and isinstance(notice["rules_verified"], bool)
    assert any("18" in line for line in notice["data"]), "the 18+ checkbox must match the notice"
    s = client.post(
        "/v1/sessions", json={"age_confirmed": True, "consent": True, "eval_opt_in": False, "invite_code": None}
    )
    assert s.status_code == 201
    session = s.json()
    assert session["notice_version"] == notice["version"] and session["session_id"] and session["token"]
    url = f"/v1/sessions/{session['session_id']}"
    auth = {"Authorization": f"Bearer {session['token']}"}
    reply = client.post(f"{url}/messages", json={"text": "3AC confirm, 2 log, ₹4,500, 30 ghante baad"}, headers=auth)
    assert reply.status_code == 200
    body = reply.json()
    assert isinstance(body["reply"], str) and body["lang"] in {"en", "hi-Deva", "hi-Latn"}
    assert isinstance(body["tool_calls"], list) and all("name" in c for c in body["tool_calls"])
    assert isinstance(body["latency_ms"], int) and isinstance(body["fell_back"], bool)
    assert isinstance(body["unofficial_estimate"], bool)
    # Errors the page shows must carry {"error": "..."}.
    assert client.post(f"{url}/messages", json={"text": "hi"}).json()["error"]
    assert client.delete(url, headers=auth).status_code == 204
    assert client.delete(url, headers=auth).status_code == 401
