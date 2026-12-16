"""Battle-tested QuickJS helper prelude (`ui.*`) auto-injected into `run_script`.

Eliminates repetitive, bug-prone LLM boilerplate (window filtering, Chrome/Electron
ghost windows titled "Window", inverted z_index sorting, O(N) button re-query loops,
compact page inspection via `ui.pageOutline`, and modal dismissal) while keeping
LLM output tokens minimal.
"""

from __future__ import annotations

import re

JS_PRELUDE = r"""const ui = {
  text(el) {
    if (!el) return "";
    return String(el.label || el.title || el.value || el.description || el.text || "").trim();
  },
  async windows(appOrPid, opts) {
    const o = opts || {};
    const payload = typeof appOrPid === "number" ? { pid: appOrPid } : {};
    const res = await cua.call("list_windows", payload);
    const all = (res && res.windows) || [];
    const needle = typeof appOrPid === "string" ? appOrPid.trim().toLowerCase() : null;
    const excl = new Set(["save panel accessory view"].concat((o.excludeTitles || []).map(s => String(s).toLowerCase())));
    const ghostTitles = new Set(["window", "item-0", "statusindicator"]);
    const filtered = all.filter(w => {
      if (!w) return false;
      const b = w.bounds || {};
      if (!(b.width > 0 && b.height > 0)) return false;
      if (!o.includeOffscreen && !w.is_on_screen) return false;
      const tLow = String(w.title || "").trim().toLowerCase();
      if (excl.has(tLow)) return false;
      if (typeof appOrPid === "number" && w.pid !== appOrPid) return false;
      if (needle) {
        const an = String(w.app_name || "").trim().toLowerCase();
        if (an !== needle && !an.includes(needle)) return false;
      }
      return true;
    });
    const rank = (w) => {
      const onSpace = w.on_current_space === false ? 1 : 0;
      const layer = (w.layer || 0) === 0 ? 0 : 1;
      const t = String(w.title || "").trim().toLowerCase();
      const titleRank = !t ? 2 : (ghostTitles.has(t) ? 1 : 0);
      const b = w.bounds || {};
      const areaRank = (b.width >= 120 && b.height >= 80) ? 0 : 1;
      const z = typeof w.z_index === "number" ? -w.z_index : 999999;
      return [onSpace, layer, titleRank, areaRank, z];
    };
    filtered.sort((a, b) => {
      const ra = rank(a), rb = rank(b);
      for (let i = 0; i < ra.length; i++) {
        if (ra[i] !== rb[i]) return ra[i] - rb[i];
      }
      return 0;
    });
    return filtered;
  },
  async frontWindow(appOrPid, opts) {
    const ws = await this.windows(appOrPid, opts);
    return ws[0] || null;
  },
  async pageOutline(app, opts) {
    const o = opts || {};
    const maxH = o.maxHeadings || 8, maxI = o.maxInputs || 12, maxB = o.maxButtons || 15, maxL = o.maxLinks || 12;
    const trunc = (s, n) => {
      const t = String(s || "").replace(/\s+/g, " ").trim();
      return t.length > n ? (t.slice(0, n) + "...") : t;
    };
    const headings = [], seenH = new Set();
    try {
      for (const h of (await app.query({ role: "heading" })) || []) {
        const t = trunc(this.text(h), 100);
        if (t && !seenH.has(t)) {
          seenH.add(t); headings.push(t);
          if (headings.length >= maxH) break;
        }
      }
    } catch (_) {}
    const inputs = [], seenI = new Set();
    for (const role of ["textfield", "textarea", "checkbox"]) {
      try {
        for (const el of (await app.query({ role })) || []) {
          const lbl = trunc(el.label || el.title || el.description || el.placeholder || role, 60);
          const val = trunc(el.value || "", 60);
          const key = role + ":" + lbl + ":" + val;
          if (seenI.has(key)) continue;
          seenI.add(key);
          const item = { role: el.role || role, label: lbl };
          if (val && val !== lbl) item.value = val;
          if (el.element_token) item.token = el.element_token;
          inputs.push(item);
          if (inputs.length >= maxI) break;
        }
      } catch (_) {}
      if (inputs.length >= maxI) break;
    }
    const buttons = [], seenB = new Set();
    try {
      for (const b of (await app.query({ role: "button" })) || []) {
        const lbl = trunc(this.text(b), 60);
        if (lbl && !seenB.has(lbl)) {
          seenB.add(lbl); buttons.push(lbl);
          if (buttons.length >= maxB) break;
        }
      }
    } catch (_) {}
    const result = { headings, inputs, buttons };
    if (o.includeLinks) {
      const links = [], seenL = new Set();
      try {
        for (const l of (await app.query({ role: "link" })) || []) {
          const lbl = trunc(this.text(l), 60);
          if (lbl && !seenL.has(lbl)) {
            seenL.add(lbl); links.push(lbl);
            if (links.length >= maxL) break;
          }
        }
      } catch (_) {}
      result.links = links;
    }
    return result;
  },
  async open(bundleOrApp, urlOrPath, waitMs) {
    const args = bundleOrApp.includes(".") ? { bundle_id: bundleOrApp } : { app: bundleOrApp };
    if (urlOrPath) {
      const u = String(urlOrPath);
      args.urls = [u.startsWith("/") ? ("file://" + encodeURI(u)) : u];
    }
    await cua.call("launch_app", args);
    if (waitMs !== 0) await cua.sleep(waitMs || 300);
    return await cua.getApp(bundleOrApp);
  },
  async dismissDialogs(app, pattern, maxRounds) {
    const rx = pattern instanceof RegExp ? pattern : /^(don't save|spara inte|delete|radera|new document|nytt dokument|godkänn alla|accept all)$/i;
    const clicked = [];
    for (let r = 0; r < (maxRounds || 2); r++) {
      const btns = await app.query({ role: "button" });
      const hit = btns.find(b => rx.test(this.text(b)));
      if (!hit) break;
      await app.click(hit.element_token);
      clicked.push(this.text(hit));
      await cua.sleep(150);
    }
    return clicked;
  },
  async clickSeq(app, sequence, opts) {
    const o = opts || {};
    const aliases = {
      "ac": ["all clear", "ac", "c", "clear", "rensa allt", "rensa", "clear entry"],
      "c": ["all clear", "c", "ac", "clear", "rensa allt", "rensa", "clear entry"],
      "clear": ["all clear", "clear", "ac", "c", "rensa allt", "rensa"],
      "+": ["+", "add", "plus", "addera"],
      "-": ["-", "\u2212", "subtract", "minus", "subtrahera"],
      "*": ["*", "\u00d7", "x", "multiply", "multiplicera"],
      "/": ["/", "\u00f7", "divide", "dividera"],
      "=": ["=", "equals", "equal", "lika med"],
      ".": [".", ",", "point", "decimal", "decimaltecken"]
    };
    const refreshSet = new Set((o.refreshAfter || ["AC", "C", "All Clear", "Clear", "Clear Entry", "Rensa", "Rensa allt"]).map(s => String(s).toLowerCase()));
    let btns = await app.query({ role: "button" });
    const expand = (spec) => {
      const arr = Array.isArray(spec) ? spec : [spec];
      const out = [];
      for (const n of arr) {
        const low = String(n).trim().toLowerCase();
        out.push(low);
        if (aliases[low]) for (const a of aliases[low]) out.push(a);
      }
      return out;
    };
    const findBtn = (spec) => {
      const lowers = expand(spec);
      for (const b of btns) {
        const cands = [b.label, b.title, b.description].filter(Boolean).map(s => String(s).trim().toLowerCase());
        if (cands.some(c => lowers.includes(c))) return b;
      }
      return null;
    };
    for (const step of sequence) {
      let btn = findBtn(step);
      if (!btn) {
        btns = await app.query({ role: "button" });
        btn = findBtn(step);
      }
      if (!btn) throw new Error("Button not found: " + JSON.stringify(step));
      try {
        await app.click(btn.element_token);
      } catch (e) {
        btns = await app.query({ role: "button" });
        btn = findBtn(step);
        if (!btn) throw e;
        await app.click(btn.element_token);
      }
      const label = this.text(btn).toLowerCase();
      if (refreshSet.has(label)) {
        btns = await app.query({ role: "button" });
      }
    }
  },
  async setDocText(appOrBundle, text, opts) {
    const o = opts || {};
    let app = await cua.launch(appOrBundle);
    if (!app) app = await cua.getApp(appOrBundle);
    const appName = typeof appOrBundle === "string" && appOrBundle.includes(".") ? appOrBundle.split(".").pop() : appOrBundle;
    if (o.fresh !== false) {
      await this.dismissDialogs(app, /^(new document|nytt dokument|don't save|spara inte)$/i, 2);
      const oldWins = await this.windows(app.pid);
      try { await app.hotkey(["cmd", "n"]); } catch (e) {
        try { await cua.call("hotkey", { pid: app.pid, keys: ["cmd", "n"], delivery_mode: "foreground" }); } catch (_) {}
      }
      await cua.sleep(250);
      await this.dismissDialogs(app, /^(new document|nytt dokument)$/i, 1);
      const afterNew = await this.windows(app.pid);
      const newIds = new Set(afterNew.map(w => w.window_id));
      for (const w of oldWins) {
        if (!newIds.has(w.window_id)) continue;
        if (afterNew.length <= 1) break;
        try {
          const wApp = await cua.getApp({ pid: app.pid, windowId: w.window_id });
          const closeBtn = (await wApp.query({ role: "button" })).find(b => /close|stäng/i.test(this.text(b)));
          if (closeBtn) await wApp.click(closeBtn.element_token);
          else await cua.call("click", { pid: app.pid, window_id: w.window_id, button: "left", x: 14, y: 14 });
          await cua.sleep(180);
          await this.dismissDialogs(app, /^(don't save|spara inte|delete|radera)$/i, 1);
        } catch (_) {}
      }
    }
    const win = await this.frontWindow(app.pid) || await this.frontWindow(appName);
    const target = win ? await cua.getApp({ pid: app.pid, windowId: win.window_id }) : app;
    const tas = (await target.query({ role: "textarea" })).filter(el => el.role === "AXTextArea");
    let verified = false;
    if (tas.length > 0) {
      await target.setValue(tas[0].element_token, text);
      const check = (await target.query({ role: "textarea" })).filter(el => el.role === "AXTextArea");
      verified = check.length > 0 && String(check[0].value || "").includes(text);
      if (!verified) {
        const freshTok = (check[0] || tas[0]).element_token;
        await target.typeText(text, freshTok);
      }
    } else {
      await target.typeText(text);
    }
    const finalWin = await this.frontWindow(app.pid) || win || {};
    return { pid: app.pid, window_id: finalWin.window_id, window_title: finalWin.title || "", verified_ax: verified };
  },
  async webHeadings(app, opts) {
    const o = opts || {};
    const max = o.max || 10, minLen = o.minLen || 10;
    let cookieClicked = false;
    if (o.dismissCookie !== false) {
      const dismissed = await this.dismissDialogs(app, /godkänn alla|accept all|tillåt alla|acceptera alla/i, 1);
      cookieClicked = dismissed.length > 0;
      if (cookieClicked) await cua.sleep(300);
    }
    const raw = await app.query({ role: "heading" });
    const out = [], seen = new Set();
    for (const h of raw) {
      const t = this.text(h);
      if (t.length > minLen && !seen.has(t)) {
        seen.add(t); out.push(t);
        if (out.length >= max) break;
      }
    }
    return { cookieClicked, headings: out };
  },
  async finderItems(app, opts) {
    const o = opts || {};
    const max = o.max || 15;
    const skip = /^(macintosh hd|users|favourites|favorites|locations|tags|icloud|recents|airdrop|applications|desktop|documents|downloads|folder|document|alias|search|sök|--|today at|yesterday at|\d+\s*(bytes|kb|mb|gb)|.+ at \d{1,2}:\d{2})$/i;
    const out = [], seen = new Set();
    const collect = (els) => {
      for (const el of els) {
        const t = this.text(el);
        if (!t || seen.has(t) || skip.test(t) || (o.windowTitle && t === o.windowTitle)) continue;
        seen.add(t); out.push(t);
        if (out.length >= max) return true;
      }
      return false;
    };
    const fields = await app.query({ role: "textfield" });
    if (!collect(fields)) {
      const texts = await app.query({ role: "statictext" });
      collect(texts);
    }
    return out;
  }
};
"""

JS_PRELUDE_LINES = JS_PRELUDE.count("\n")

_LINE_ERR_RE = re.compile(r"\bline\s+(\d+)\b")


def inject_js_prelude(script: str, enabled: bool = True) -> tuple[str, int]:
    """Prepend `JS_PRELUDE` to `script` and return `(combined_script, line_offset)`."""
    if not enabled:
        return script, 0
    return JS_PRELUDE + script, JS_PRELUDE_LINES


def adjust_script_error_line(error_msg: str | None, line_offset: int) -> str | None:
    """Adjust QuickJS `line N` references back to the caller's script line numbers."""
    if not error_msg or line_offset <= 0:
        return error_msg

    def _sub(match: re.Match[str]) -> str:
        raw_line = int(match.group(1))
        if raw_line > line_offset:
            return f"line {raw_line - line_offset}"
        return f"prelude line {raw_line}"

    return _LINE_ERR_RE.sub(_sub, error_msg)
