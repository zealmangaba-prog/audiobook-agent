from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import subprocess

from fastapi.testclient import TestClient
import pytest

from app.main import app

INDEX_PATH = Path("static/index.html")
VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
}


class _DOMInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, dict[str, str | None]]] = []
        self.id_counts: Counter[str] = Counter()
        self.elements_by_id: dict[str, dict] = {}
        self.composer_order: list[str] = []

    def _in_composer_box(self) -> bool:
        return any(
            "composer-box" in (attrs.get("class") or "").split()
            for _, attrs in self.stack
        )

    def _record(self, tag: str, attrs: list[tuple[str, str | None]]) -> dict[str, str | None]:
        attr_map = dict(attrs)
        el_id = attr_map.get("id")
        if el_id:
            self.id_counts[el_id] += 1
            ancestors = [
                (t, (a.get("class") or "").split()) for t, a in self.stack
            ]
            self.elements_by_id[el_id] = {
                "tag": tag,
                "attrs": attr_map,
                "ancestors": ancestors,
            }
            if self._in_composer_box():
                self.composer_order.append(el_id)
        return attr_map

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = self._record(tag, attrs)
        if tag not in VOID_TAGS:
            self.stack.append((tag, attr_map))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._record(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


def _load_index_html() -> str:
    assert INDEX_PATH.exists(), "static/index.html not found"
    return INDEX_PATH.read_text(encoding="utf-8")


def _extract_paste_script(html: str) -> str:
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.DOTALL)
    matches = [s for s in scripts if "DEMO_MAX_WORDS" in s and "attachPastedText" in s]
    assert len(matches) == 1, f"Expected 1 paste modal script block, found {len(matches)}"
    return matches[0]


def test_paste_modal_markup_and_placement() -> None:
    html = _load_index_html()
    inspector = _DOMInspector()
    inspector.feed(html)

    # #pasteBtn sits inside .composer-box right before #fileInput
    assert "pasteBtn" in inspector.elements_by_id
    assert "fileInput" in inspector.elements_by_id
    paste_info = inspector.elements_by_id["pasteBtn"]
    assert any("composer-box" in cls for _, cls in paste_info["ancestors"])
    assert inspector.composer_order.index("pasteBtn") < inspector.composer_order.index("fileInput")

    # Existing upload input acceptance stays intact
    assert inspector.elements_by_id["fileInput"]["attrs"].get("accept") == ".txt,.pdf,.epub,.docx"

    # Modal accessibility and initial states
    modal = inspector.elements_by_id["pasteModal"]
    assert modal["attrs"].get("role") == "dialog"
    assert modal["attrs"].get("aria-modal") == "true"
    assert modal["attrs"].get("aria-labelledby") == "pasteModalTitle"
    assert "hidden" in (modal["attrs"].get("class") or "").split()

    # Submit button starts disabled until text is entered
    submit = inspector.elements_by_id["pasteSubmitBtn"]
    assert "disabled" in submit["attrs"]


def test_paste_script_dom_ids_exist_and_are_unique() -> None:
    html = _load_index_html()
    paste_js = _extract_paste_script(html)
    inspector = _DOMInspector()
    inspector.feed(html)

    referenced_ids = sorted(set(re.findall(r'getElementById\("([^"]+)"\)', paste_js)))
    assert len(referenced_ids) >= 12
    for el_id in referenced_ids:
        assert el_id in inspector.elements_by_id, f"Missing DOM element #{el_id}"
        assert inspector.id_counts[el_id] == 1, f"Duplicate DOM id #{el_id}"


def test_paste_modal_css_and_theme_rules() -> None:
    html = _load_index_html()
    styles = "\n".join(re.findall(r"<style\b[^>]*>(.*?)</style>", html, flags=re.DOTALL))
    assert ".paste-btn" in styles
    assert ".paste-modal-backdrop" in styles
    assert ".paste-modal-backdrop.is-light" in styles
    assert "@media (max-width: 480px)" in styles


def test_root_route_serves_paste_modal() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert 'id="pasteBtn"' in resp.text
    assert 'id="pasteModal"' in resp.text
    assert "Load Sample Story" in resp.text


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required for JS checks")
def test_paste_script_syntax_valid(tmp_path: Path) -> None:
    paste_js = _extract_paste_script(_load_index_html())
    script_file = tmp_path / "paste_modal.js"
    script_file.write_text(paste_js, encoding="utf-8")

    result = subprocess.run(
        ["node", "--check", str(script_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"JS syntax error:\n{result.stderr}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required for JS behavior tests")
def test_paste_modal_behavior_in_dom_mock(tmp_path: Path) -> None:
    paste_js = _extract_paste_script(_load_index_html())
    script_file = tmp_path / "paste_modal.js"
    harness_file = tmp_path / "harness.js"
    script_file.write_text(paste_js, encoding="utf-8")

    harness_file.write_text(
        r"""
const assert = require("assert").strict;
const fs = require("fs");
const vm = require("vm");

const code = fs.readFileSync(process.argv[2], "utf8");

function runEnv(opts = {}) {
  const { withDataTransfer = true, dockBg = "rgb(15, 23, 42)", bodyBg = "rgb(15, 23, 42)" } = opts;
  let focusedId = null;
  const observerCallbacks = [];
  const docListeners = {};

  function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
      add: (c) => set.add(c),
      remove: (c) => set.delete(c),
      contains: (c) => set.has(c),
      toggle: (c, force) => {
        if (force === undefined) {
          if (set.has(c)) { set.delete(c); return false; }
          set.add(c); return true;
        }
        if (force) set.add(c); else set.delete(c);
        return Boolean(force);
      },
    };
  }

  function makeElement(id, initialClasses = []) {
    const listeners = {};
    return {
      id,
      value: "",
      disabled: id === "pasteSubmitBtn",
      textContent: "",
      files: [],
      classList: makeClassList(initialClasses),
      addEventListener(type, fn) {
        (listeners[type] ||= []).push(fn);
      },
      dispatchEvent(ev) {
        const event = { target: this, bubbles: false, preventDefault() { this.defaultPrevented = true; }, ...ev };
        for (const fn of listeners[event.type] || []) fn(event);
        return true;
      },
      focus() { focusedId = id; },
    };
  }

  const els = {
    pasteBtn: makeElement("pasteBtn"),
    pasteModal: makeElement("pasteModal", ["hidden"]),
    pasteCloseBtn: makeElement("pasteCloseBtn"),
    pasteCancelBtn: makeElement("pasteCancelBtn"),
    pasteSampleBtn: makeElement("pasteSampleBtn"),
    pasteClearBtn: makeElement("pasteClearBtn"),
    pasteSubmitBtn: makeElement("pasteSubmitBtn"),
    pasteTitleInput: makeElement("pasteTitleInput"),
    pasteTextarea: makeElement("pasteTextarea"),
    pasteMetaRow: makeElement("pasteMetaRow"),
    pasteCounts: makeElement("pasteCounts"),
    pasteLimitHint: makeElement("pasteLimitHint"),
    pasteError: makeElement("pasteError", ["hidden"]),
    fileInput: makeElement("fileInput"),
    attachmentPreview: makeElement("attachmentPreview", ["hidden"]),
    sendBtn: makeElement("sendBtn"),
  };

  const dock = { _bg: dockBg };
  const body = { _bg: bodyBg };
  const documentElement = { _bg: bodyBg };

  const document = {
    body,
    documentElement,
    getElementById: (id) => els[id] || null,
    querySelector: (sel) => (sel === ".composer-dock" ? dock : null),
    addEventListener: (type, fn) => { (docListeners[type] ||= []).push(fn); },
  };

  class MockFile {
    constructor(parts, name, options = {}) {
      this.content = parts.join("");
      this.name = name;
      this.type = options.type || "";
    }
  }

  class MockEvent {
    constructor(type, options = {}) {
      this.type = type;
      this.bubbles = Boolean(options.bubbles);
    }
  }

  class MockDataTransfer {
    constructor() {
      const list = [];
      this.items = { add: (f) => list.push(f) };
      this.files = list;
    }
  }

  class MockMutationObserver {
    constructor(cb) { observerCallbacks.push(cb); }
    observe() {}
  }

  const sandbox = {
    document,
    getComputedStyle: (el) => ({ backgroundColor: el._bg || "rgba(0, 0, 0, 0)" }),
    setTimeout: (fn) => fn(),
    MutationObserver: MockMutationObserver,
    File: MockFile,
    Event: MockEvent,
  };
  if (withDataTransfer) sandbox.DataTransfer = MockDataTransfer;

  vm.runInNewContext(code, sandbox);

  return {
    els,
    dock,
    body,
    getFocused: () => focusedId,
    fireDocKey: (ev) => {
      for (const fn of docListeners.keydown || []) fn({ preventDefault() {}, ...ev });
    },
    triggerThemeChange: () => observerCallbacks.forEach((cb) => cb()),
  };
}

// 1. Open, theme sync, sample story loading, and clear
const env = runEnv({ dockBg: "rgb(15, 23, 42)", bodyBg: "rgb(15, 23, 42)" });
assert.equal(env.els.pasteModal.classList.contains("is-light"), false);
env.dock._bg = "rgba(0, 0, 0, 0)";
env.body._bg = "rgb(248, 250, 252)";
env.triggerThemeChange();
assert.equal(env.els.pasteModal.classList.contains("is-light"), true);

env.els.pasteBtn.dispatchEvent({ type: "click" });
assert.equal(env.els.pasteModal.classList.contains("hidden"), false);
assert.equal(env.getFocused(), "pasteTextarea");
assert.equal(env.els.pasteSubmitBtn.disabled, true);

env.els.pasteSampleBtn.dispatchEvent({ type: "click" });
assert.equal(env.els.pasteTitleInput.value, "The Brass Envelope");
assert.ok(env.els.pasteTextarea.value.length > 100);
assert.equal(env.els.pasteSubmitBtn.disabled, false);
assert.equal(env.els.pasteMetaRow.classList.contains("is-over"), false);

// Existing custom title is preserved when loading sample
env.els.pasteTitleInput.value = "My Custom Scene";
env.els.pasteSampleBtn.dispatchEvent({ type: "click" });
assert.equal(env.els.pasteTitleInput.value, "My Custom Scene");

// Over-limit warning for words and chars
env.els.pasteTextarea.value = Array(5001).fill("word").join(" ");
env.els.pasteTextarea.dispatchEvent({ type: "input" });
assert.equal(env.els.pasteMetaRow.classList.contains("is-over"), true);
assert.ok(env.els.pasteLimitHint.textContent.includes("Over demo cap"));

env.els.pasteTextarea.value = "x".repeat(30001);
env.els.pasteTextarea.dispatchEvent({ type: "input" });
assert.equal(env.els.pasteMetaRow.classList.contains("is-over"), true);

// Clear resets fields and disables submit
env.els.pasteClearBtn.dispatchEvent({ type: "click" });
assert.equal(env.els.pasteTitleInput.value, "");
assert.equal(env.els.pasteTextarea.value, "");
assert.equal(env.els.pasteSubmitBtn.disabled, true);
assert.ok(env.els.pasteCounts.textContent.startsWith("0 / 5,000 words"));

// 2. Attach happy path (custom filename sanitization + bubbling change event)
let changeBubbled = false;
env.els.fileInput.addEventListener("change", (ev) => {
  changeBubbled = ev.bubbles === true;
  env.els.attachmentPreview.classList.remove("hidden");
});
env.els.pasteTitleInput.value = "Chapter 1: Hello, World!";
env.els.pasteTextarea.value = "Hello audiobook world.";
env.els.pasteTextarea.dispatchEvent({ type: "input" });
env.els.pasteSubmitBtn.dispatchEvent({ type: "click" });

assert.equal(changeBubbled, true);
assert.equal(env.els.fileInput.files.length, 1);
assert.equal(env.els.fileInput.files[0].name, "chapter-1-hello-world.txt");
assert.equal(env.els.fileInput.files[0].type, "text/plain");
assert.equal(env.els.fileInput.files[0].content, "Hello audiobook world.");
assert.equal(env.els.pasteModal.classList.contains("hidden"), true);
assert.equal(env.getFocused(), "sendBtn");

// 3. Default filename and length cap (60-char slug + ".txt")
env.els.pasteBtn.dispatchEvent({ type: "click" });
env.els.pasteTitleInput.value = "   ";
env.els.pasteSubmitBtn.dispatchEvent({ type: "click" });
assert.equal(env.els.fileInput.files[0].name, "pasted-chapter.txt");

env.els.pasteBtn.dispatchEvent({ type: "click" });
env.els.pasteTitleInput.value = "a".repeat(80);
env.els.pasteSubmitBtn.dispatchEvent({ type: "click" });
assert.equal(env.els.fileInput.files[0].name.length, 64);

// 4. Keyboard shortcuts (Cmd+Enter attach, Escape close) and backdrop click
env.els.pasteBtn.dispatchEvent({ type: "click" });
env.els.pasteTitleInput.value = "Shortcut Test";
env.els.pasteTextarea.dispatchEvent({ type: "keydown", metaKey: true, key: "Enter" });
assert.equal(env.els.fileInput.files[0].name, "shortcut-test.txt");
assert.equal(env.els.pasteModal.classList.contains("hidden"), true);

env.els.pasteBtn.dispatchEvent({ type: "click" });
env.fireDocKey({ key: "Escape" });
assert.equal(env.els.pasteModal.classList.contains("hidden"), true);
assert.equal(env.getFocused(), "pasteBtn");

env.els.pasteBtn.dispatchEvent({ type: "click" });
env.els.pasteModal.dispatchEvent({ type: "click", target: {} });
assert.equal(env.els.pasteModal.classList.contains("hidden"), false);
env.els.pasteModal.dispatchEvent({ type: "click", target: env.els.pasteModal });
assert.equal(env.els.pasteModal.classList.contains("hidden"), true);

// 5. Attachment rejected (preview stays hidden -> error shown, modal stays open)
const failEnv = runEnv();
failEnv.els.pasteBtn.dispatchEvent({ type: "click" });
failEnv.els.pasteTextarea.value = "Some text";
failEnv.els.pasteTextarea.dispatchEvent({ type: "input" });
failEnv.els.pasteSubmitBtn.dispatchEvent({ type: "click" });
assert.equal(failEnv.els.pasteModal.classList.contains("hidden"), false);
assert.equal(failEnv.els.pasteError.classList.contains("hidden"), false);
assert.ok(failEnv.els.pasteError.textContent.includes("Could not attach"));

// 6. Browser lacking DataTransfer -> clear error message
const noDtEnv = runEnv({ withDataTransfer: false });
noDtEnv.els.pasteBtn.dispatchEvent({ type: "click" });
noDtEnv.els.pasteTextarea.value = "Some text";
noDtEnv.els.pasteTextarea.dispatchEvent({ type: "input" });
noDtEnv.els.pasteSubmitBtn.dispatchEvent({ type: "click" });
assert.equal(noDtEnv.els.pasteModal.classList.contains("hidden"), false);
assert.equal(noDtEnv.els.pasteError.classList.contains("hidden"), false);
assert.ok(noDtEnv.els.pasteError.textContent.includes("virtual file attachment"));

console.log("All paste modal DOM behavior assertions passed.");
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        ["node", str(harness_file), str(script_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"JS behavior test failed:\n{result.stderr}\n{result.stdout}"
