"""browser_vault fill into a cross-origin login iframe (Mia's BankID fix)."""

from __future__ import annotations

import json
from unittest.mock import patch

from tests.tools.test_browser_vault import _add_login, store  # pytest fixture


class TestCrossOriginFrameFill:
    """Mia's BankID case: the login form sits in a cross-origin iframe (csfe.bankid.no) of a page on
    another origin. Origin proof, inspection, write and read-back all run in that frame."""

    class _FrameSupervisor:
        FRAME = None  # set in __init__ (FrameTarget import is local to the test module's lazy imports)

        def __init__(self, child_href):
            from browser.supervisor_frames import FrameTarget
            type(self).FRAME = FrameTarget("oopif-B", 7)
            self.child_href, self.calls = child_href, []

        def current_page_session(self):
            return "page-A"

        def focus_page(self, origin, *, accept=None):
            wanted = (origin,) if isinstance(origin, str) else tuple(origin)
            if "https://csfe.bankid.no" in wanted or "" in wanted:
                return {"ok": True, "url": "https://csfe.bankid.no/login", "session_id": "page-A", "frame": self.FRAME}
            return {"ok": False, "error": "no open page"}

        def evaluate_runtime(self, expression, *, session_id=None, frame=None, **_kw):
            self.calls.append((frame, expression))
            if session_id is not None and session_id != "page-A":
                return {"ok": False, "error": "session changed", "code": "session_changed"}
            if frame != self.FRAME:
                return {"ok": True, "result": "https://login.bankid.no/" if "location.href" in expression else "[]"}
            if expression.strip() == "window.location.href":
                return {"ok": True, "result": self.child_href}
            if "reverted" in expression:
                return {"ok": True, "result": json.dumps({"landed": 1, "reverted": 0, "missing": []})}
            if "s3cret-pw" in expression:
                return {"ok": True, "result": json.dumps({"filled": 1})}
            if "expectedOrigin" in expression or "origin_changed" in expression:
                return {"ok": True, "result": json.dumps({"ok": True})}
            return {"ok": True, "result": json.dumps([{"autocomplete": "current-password", "formIndex": 0, "index": 0,
                                                       "label": "", "name": "pw", "type": "password"}])}

    def _fill(self, store, child_href):
        from tools import browser_vault_tool

        meta = _add_login(store, origin="https://csfe.bankid.no")
        sup = self._FrameSupervisor(child_href)
        with patch("agent.vault_store.get_vault_store", return_value=store), \
             patch.object(browser_vault_tool, "_page_backend", return_value=None), \
             patch.object(browser_vault_tool, "_ensure_supervisor", return_value=sup):
            raw = browser_vault_tool.browser_vault_fill(meta.id, with_identifier=False)
        return sup, raw

    def test_fill_targets_the_cross_origin_frame_bound_to_the_item(self, store):
        sup, raw = self._fill(store, "https://csfe.bankid.no/login")
        out = json.loads(raw)
        assert out["success"] is True and out["filled_fields"] == 1, out
        assert out["origin"] == "https://csfe.bankid.no"
        secret_calls = [f for f, e in sup.calls if "s3cret-pw" in e]
        assert secret_calls and all(f == self._FrameSupervisor.FRAME for f in secret_calls)
        assert "s3cret-pw" not in raw

    def test_frame_whose_live_origin_differs_is_refused_before_any_secret_eval(self, store):
        sup, raw = self._fill(store, "https://evil.example/login")
        out = json.loads(raw)
        assert out["error_type"] == "origin_mismatch", out
        assert not any("s3cret-pw" in e for _, e in sup.calls)
        assert "s3cret-pw" not in raw
