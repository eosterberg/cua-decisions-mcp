"""Battle-tested QuickJS helper prelude (`ui.*`) auto-injected into `run_script`.

Eliminates repetitive, bug-prone LLM boilerplate (window filtering, Chrome/Electron
ghost windows titled "Window", sharing indicators, inverted z_index sorting, O(N)
button re-query loops, stale-token-safe form filling via `ui.fillForm`, compact
page inspection via `ui.pageOutline`, unlabeled macOS AXCloseButton / windowless
app quit / Document Restoration autosave traps, Chrome tab closing, and TextEdit
0-window / focus races) while keeping LLM output tokens minimal.
"""

from __future__ import annotations

import re

JS_PRELUDE = r"""if (typeof setTimeout === "undefined" && typeof cua !== "undefined" && typeof cua.sleep === "function") {
  globalThis.setTimeout = (fn, ms) => {
    Promise.resolve(cua.sleep(ms || 0)).then(() => { if (typeof fn === "function") fn(); });
    return 0;
  };
}
const _wrapEl = (app, el) => {
  if (!el || typeof el !== "object" || !el.element_token || typeof el.click === "function") return el;
  try {
    Object.defineProperties(el, {
      click: { value: () => app.click(el.element_token), enumerable: false },
      doubleClick: { value: () => app.doubleClick(el.element_token), enumerable: false },
      setValue: { value: (v) => app.setValue(el.element_token, String(v ?? "")), enumerable: false },
      typeText: { value: (v) => app.typeText(String(v ?? ""), el.element_token), enumerable: false },
    });
  } catch (_) {}
  return el;
};
const _wrapApp = (app) => {
  if (!app || typeof app !== "object" || app.__wrapped || typeof app.query !== "function") return app;
  return new Proxy(app, {
    get(target, prop) {
      if (prop === "__wrapped") return true;
      if (prop === "query") {
        return async (...args) => {
          const res = await target.query(...args);
          return Array.isArray(res) ? res.map(el => _wrapEl(target, el)) : res;
        };
      }
      const val = target[prop];
      return typeof val === "function" ? val.bind(target) : val;
    },
  });
};
if (typeof cua !== "undefined") {
  for (const fnName of ["getApp", "launch"]) {
    if (typeof cua[fnName] === "function") {
      try {
        const orig = cua[fnName].bind(cua);
        cua[fnName] = async (...args) => _wrapApp(await orig(...args));
      } catch (_) {}
    }
  }
}
const ui = {
  text(el) {
    if (!el) return "";
    return String(el.label || el.title || el.value || el.description || el.text || "").trim();
  },
  _isBundleId(s) {
    return typeof s === "string" && s.includes(".") && !s.endsWith(".app") && !s.startsWith("/");
  },
  async runningApps(nameOrPattern) {
    const apps = (await cua.listApps()) || [];
    const live = apps.filter(a => a && a.running && typeof a.pid === "number" && a.pid > 0);
    if (nameOrPattern === undefined || nameOrPattern === null) return live;
    if (typeof nameOrPattern === "number") return live.filter(a => a.pid === nameOrPattern);
    if (nameOrPattern instanceof RegExp) {
      return live.filter(a => nameOrPattern.test(String(a.name || "")) || nameOrPattern.test(String(a.bundle_id || "")));
    }
    const needle = String(nameOrPattern).trim().toLowerCase();
    if (!needle) return live;
    const exact = live.filter(a => String(a.name || "").trim().toLowerCase() === needle || String(a.bundle_id || "").trim().toLowerCase() === needle);
    if (exact.length > 0) return exact;
    return live.filter(a => String(a.name || "").trim().toLowerCase().includes(needle) || String(a.bundle_id || "").trim().toLowerCase().includes(needle));
  },
  async windows(appOrPid, opts) {
    const o = opts || {};
    const payload = typeof appOrPid === "number"
      ? { pid: appOrPid }
      : (typeof appOrPid === "string" && appOrPid.trim() ? { app: appOrPid.trim() } : {});
    const res = await cua.call("list_windows", payload);
    const all = (res && res.windows) || [];
    const needle = (typeof appOrPid === "string" && !this._isBundleId(appOrPid.trim())) ? appOrPid.trim().toLowerCase() : null;
    const excl = new Set(["save panel accessory view"].concat((o.excludeTitles || []).map(s => String(s).toLowerCase())));
    const ghostTitles = new Set(["window", "item-0", "statusindicator"]);
    const filtered = all.filter(w => {
      if (!w) return false;
      if (w.kind === "window_sharing_indicator") return false;
      const b = w.bounds || {};
      if (!(b.width > 0 && b.height > 0)) return false;
      if (!o.includeOffscreen && !w.is_on_screen) return false;
      const tLow = String(w.title || "").trim().toLowerCase();
      if (excl.has(tLow)) return false;
      if (typeof appOrPid === "number" && w.pid !== appOrPid) return false;
      if (needle && !payload.app) {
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
    const maxH = o.maxHeadings || 8, maxI = o.maxInputs || 12, maxB = o.maxButtons || 40, maxL = o.maxLinks || 12;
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
    const chromeChromeRx = /^(back|forward|reload|bookmark this tab|view site information|extensions|side panel|customize and control google chrome|search tabs|new tab|tab search|you)$/i;
    const buttons = [], seenB = new Set();
    try {
      for (const b of (await app.query({ role: "button" })) || []) {
        const lbl = trunc(this.text(b), 60);
        if (lbl && !chromeChromeRx.test(lbl) && !seenB.has(lbl)) {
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
  async fillForm(app, fields, opts) {
    const o = opts || {};
    const entries = Array.isArray(fields)
      ? fields
      : Object.keys(fields || {}).map(k => ({ match: k, value: fields[k] }));
    const labelOf = (el) => [el.label, el.title, el.description, el.placeholder].filter(Boolean).map(s => String(s).trim());
    const findMatch = (els, spec) => {
      if (spec instanceof RegExp) {
        return els.find(el => el && el.element_token && labelOf(el).some(s => spec.test(s))) || null;
      }
      const needle = String(spec || "").trim().toLowerCase();
      if (!needle) return null;
      let exact = els.find(el => el && el.element_token && labelOf(el).some(s => s.toLowerCase() === needle));
      if (exact) return exact;
      return els.find(el => el && el.element_token && labelOf(el).some(s => s.toLowerCase().includes(needle))) || null;
    };
    const findFresh = async (roles, spec) => {
      for (const role of roles) {
        try {
          const res = await app.query({ role });
          if (Array.isArray(res)) {
            const hit = findMatch(res, spec);
            if (hit) return hit;
          }
        } catch (_) {}
      }
      return null;
    };
    const filled = [], missing = [];
    for (const entry of entries) {
      const isBool = typeof entry.value === "boolean";
      const roles = entry.role
        ? [entry.role]
        : (isBool ? ["checkbox"] : ["textfield", "textarea"]);
      let ok = false;
      for (let attempt = 0; attempt < 2 && !ok; attempt++) {
        const hit = await findFresh(roles, entry.match);
        if (!hit) break;
        try {
          if (isBool) {
            const cur = hit.value === 1 || hit.value === true || String(hit.value || "").toLowerCase() === "true" || hit.checked === true;
            if (cur !== entry.value) await app.click(hit.element_token);
          } else {
            const valStr = String(entry.value ?? "");
            if (entry.typeText) {
              await app.typeText(valStr, hit.element_token);
            } else {
              try {
                await app.setValue(hit.element_token, valStr);
              } catch (e) {
                if (/stale/i.test(String(e))) throw e;
                await app.typeText(valStr, hit.element_token);
              }
            }
          }
          ok = true;
          filled.push(String(entry.match));
        } catch (e) {
          if (attempt === 1) throw e;
          await cua.sleep(80);
        }
      }
      if (!ok) missing.push(String(entry.match));
    }
    let submitted = null;
    if (o.submit) {
      const subBtn = await findFresh(["button"], o.submit);
      if (subBtn) {
        await app.click(subBtn.element_token);
        submitted = this.text(subBtn);
        if (o.postSubmitMs !== 0) await cua.sleep(o.postSubmitMs || 250);
      }
    }
    return { filled, missing, submitted };
  },
  async open(bundleOrApp, urlOrPath, waitMs) {
    const args = this._isBundleId(bundleOrApp) ? { bundle_id: bundleOrApp } : { name: bundleOrApp };
    if (urlOrPath) {
      const u = String(urlOrPath);
      args.urls = [u.startsWith("/") ? ("file://" + encodeURI(u)) : u];
    }
    await cua.call("launch_app", args);
    if (waitMs !== 0) await cua.sleep(waitMs || 350);
    return await cua.getApp(bundleOrApp);
  },
  async hotkey(target, keys, opts) {
    const o = opts || {};
    let pid = null, wid = null;
    if (typeof target === "number") {
      pid = target;
      const w = await this.frontWindow(pid);
      if (w) wid = w.window_id;
    } else if (typeof target === "string") {
      const w = await this.frontWindow(target);
      if (w) { pid = w.pid; wid = w.window_id; }
      else {
        const live = await this.runningApps(target);
        if (live.length > 0) pid = live[0].pid;
      }
    } else if (target && typeof target === "object") {
      pid = target.pid || null;
      wid = target.window_id || target.windowId || null;
      if (pid && !wid) {
        const w = await this.frontWindow(pid);
        if (w) wid = w.window_id;
      }
    }
    if (!pid) throw new Error("ui.hotkey: could not resolve target pid");
    const args = { pid, keys };
    if (wid) args.window_id = wid;
    if (o.delivery_mode) args.delivery_mode = o.delivery_mode;
    try {
      return await cua.call("hotkey", args);
    } catch (e) {
      if (o.foregroundFallback !== false && wid && args.delivery_mode !== "foreground") {
        return await cua.call("hotkey", { pid, window_id: wid, keys, delivery_mode: "foreground" });
      }
      throw e;
    }
  },
  async dismissDialogs(app, pattern, maxRounds) {
    const rx = pattern instanceof RegExp ? pattern : /^(don't save|spara inte|delete|radera|revert changes|discard|dismiss|avvisa|got it|jag förstår|new document|nytt dokument|godkänn alla|accept all)$/i;
    const clicked = [];
    for (let r = 0; r < (maxRounds || 2); r++) {
      const btns = await app.query({ role: "button" });
      const hit = btns.find(b => b && b.element_token && rx.test(this.text(b)));
      if (!hit) break;
      await app.click(hit.element_token);
      clicked.push(this.text(hit));
      await cua.sleep(180);
    }
    return clicked;
  },
  async closeWindow(winOrApp, opts) {
    const o = opts || {};
    let w = null;
    if (typeof winOrApp === "string" || typeof winOrApp === "number") {
      w = await this.frontWindow(winOrApp);
    } else if (winOrApp && typeof winOrApp === "object") {
      const pid = winOrApp.pid;
      const wid = winOrApp.window_id || winOrApp.windowId;
      if (pid && wid) w = { pid, window_id: wid, title: winOrApp.title || "" };
      else if (pid) w = await this.frontWindow(pid);
    }
    if (!w) return { closed: false, reason: "window_not_found" };
    const discardRx = o.dismissPattern instanceof RegExp
      ? o.dismissPattern
      : /^(don't save|spara inte|delete|radera|revert changes|discard)$/i;
    const wApp = await cua.getApp({ pid: w.pid, windowId: w.window_id });
    const dismissed = [];
    const sendClose = async (mode) => {
      const args = { pid: w.pid, window_id: w.window_id, keys: ["cmd", "w"] };
      if (mode) args.delivery_mode = mode;
      await cua.call("hotkey", args);
    };
    const handleSheet = async () => {
      if (!o.discard) return;
      try {
        const d = await this.dismissDialogs(wApp, discardRx, 2);
        for (const x of d) dismissed.push(x);
      } catch (_) {}
    };
    let usedForeground = false;
    try {
      await sendClose(o.delivery_mode || undefined);
    } catch (_) {
      usedForeground = true;
      try { await sendClose("foreground"); } catch (_) {}
    }
    await cua.sleep(220);
    await handleSheet();
    await cua.sleep(180);
    let stillOpen = (await this.windows(w.pid)).some(x => x.window_id === w.window_id);
    if (stillOpen && !usedForeground) {
      try {
        await sendClose("foreground");
        await cua.sleep(220);
        await handleSheet();
        await cua.sleep(180);
      } catch (_) {}
      stillOpen = (await this.windows(w.pid)).some(x => x.window_id === w.window_id);
    }
    return { closed: !stillOpen, window_id: w.window_id, title: w.title || "", dismissed };
  },
  async closeAllWindows(appOrPid, opts) {
    const o = opts || {};
    const maxWins = o.maxWindows || 20;
    const closed = [];
    const failedIds = new Set();
    for (let i = 0; i < maxWins; i++) {
      const ws = await this.windows(appOrPid);
      const next = ws.find(w => !failedIds.has(w.window_id));
      if (!next) break;
      const res = await this.closeWindow(next, o);
      if (res.closed) {
        closed.push({ window_id: next.window_id, title: next.title || "", dismissed: res.dismissed || [] });
      } else {
        failedIds.add(next.window_id);
      }
    }
    const remaining = await this.windows(appOrPid);
    return { closed, remainingCount: remaining.length, remaining: remaining.map(w => ({ window_id: w.window_id, title: w.title || "" })) };
  },
  async quitApp(appOrPid, opts) {
    const o = opts || {};
    const live = await this.runningApps(appOrPid);
    if (live.length === 0) {
      return { quit: true, alreadyClosed: true, app: appOrPid };
    }
    const info = live[0];
    const discard = Boolean(o.discardUnsaved || o.discard);
    let closedWindows = [];
    if (discard || o.closeWindowsFirst) {
      const cw = await this.closeAllWindows(info.pid, { discard, dismissPattern: o.dismissPattern });
      closedWindows = cw.closed;
      await cua.sleep(150);
    }
    let stillRunning = (await this.runningApps(info.pid)).length > 0;
    if (!stillRunning) {
      return { quit: true, pid: info.pid, name: info.name, closedWindows };
    }
    let w = await this.frontWindow(info.pid);
    if (!w) {
      try {
        await cua.call("launch_app", info.bundle_id ? { bundle_id: info.bundle_id } : { name: info.name });
        await cua.sleep(300);
        w = await this.frontWindow(info.pid);
      } catch (_) {}
    }
    if (w) {
      try {
        await cua.call("hotkey", { pid: info.pid, window_id: w.window_id, keys: ["cmd", "q"] });
      } catch (_) {
        try {
          await cua.call("hotkey", { pid: info.pid, window_id: w.window_id, keys: ["cmd", "q"], delivery_mode: "foreground" });
        } catch (_) {}
      }
      await cua.sleep(250);
      if (discard) {
        const postWins = await this.windows(info.pid);
        for (const pw of postWins) {
          try {
            const pApp = await cua.getApp({ pid: info.pid, windowId: pw.window_id });
            await this.dismissDialogs(pApp, o.dismissPattern || /^(don't save|spara inte|delete|radera|revert changes|discard|quit|avsluta)$/i, 2);
          } catch (_) {}
        }
      }
    }
    for (let k = 0; k < 3; k++) {
      stillRunning = (await this.runningApps(info.pid)).length > 0;
      if (!stillRunning) break;
      await cua.sleep(200);
    }
    return { quit: !stillRunning, pid: info.pid, name: info.name, closedWindows };
  },
  async chromeTabs(winOrApp) {
    const wins = (winOrApp && typeof winOrApp === "object" && (winOrApp.window_id || winOrApp.windowId))
      ? [{ pid: winOrApp.pid, window_id: winOrApp.window_id || winOrApp.windowId, title: winOrApp.title || "" }]
      : await this.windows(typeof winOrApp === "string" || typeof winOrApp === "number" ? winOrApp : "Google Chrome");
    const out = [];
    for (const w of wins) {
      const app = await cua.getApp({ pid: w.pid, windowId: w.window_id });
      const tabs = await app.query({ role: "radiobutton" });
      for (const t of tabs) {
        if (!t || !t.element_token) continue;
        const title = this.text(t);
        if (!title) continue;
        out.push({
          pid: w.pid,
          window_id: w.window_id,
          window_title: w.title || "",
          title,
          selected: Boolean(t.selected),
          pinned: /pinned/i.test(title) || Boolean(t.frame && t.frame.w > 0 && t.frame.w <= 48),
          element_token: t.element_token,
          frame: t.frame || null
        });
      }
    }
    return out;
  },
  async closeChromeTabs(match, opts) {
    const o = opts || {};
    const rx = match instanceof RegExp ? match : new RegExp(String(match).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "i");
    const maxClose = o.maxClose || 20;
    const appName = o.app || "Google Chrome";
    const wins = await this.windows(appName);
    const closed = [];
    const containsFrame = (outer, inner) => {
      if (!outer || !inner) return false;
      const cx = inner.x + (inner.w || 0) / 2, cy = inner.y + (inner.h || 0) / 2;
      return cx >= outer.x - 4 && cx <= outer.x + outer.w + 4 && cy >= outer.y - 4 && cy <= outer.y + outer.h + 4;
    };
    const findTabCloseBtn = async (app, tabFrame) => {
      let btns = await app.query({ role: "button", name: "Close" });
      if (!btns || btns.length === 0) btns = await app.query({ role: "button", name: "Stäng" });
      const exact = (btns || []).filter(b => b && b.element_token && /^(close|stäng)$/i.test(this.text(b)));
      if (tabFrame) {
        const inside = exact.find(b => containsFrame(tabFrame, b.frame));
        if (inside) return inside;
      }
      return exact.length === 1 ? exact[0] : null;
    };
    for (const w of wins) {
      let stuck = 0;
      for (let i = 0; i < maxClose && closed.length < maxClose; i++) {
        let app;
        try { app = await cua.getApp({ pid: w.pid, windowId: w.window_id }); } catch (_) { break; }
        let tabs;
        try { tabs = await app.query({ role: "radiobutton" }); } catch (_) { break; }
        const matches = (tabs || []).filter(t => {
          if (!t || !t.element_token) return false;
          const lbl = this.text(t);
          if (!lbl || !rx.test(lbl)) return false;
          const isPinned = /pinned/i.test(lbl) || Boolean(t.frame && t.frame.w > 0 && t.frame.w <= 48);
          if (isPinned && !o.includePinned) return false;
          return true;
        });
        if (matches.length === 0) break;
        let target = matches.find(t => t.selected) || matches[0];
        const title = this.text(target);
        if (!target.selected) {
          await app.click(target.element_token);
          await cua.sleep(140);
          try {
            const refreshed = await app.query({ role: "radiobutton" });
            const sel = (refreshed || []).find(t => t && t.selected && rx.test(this.text(t)));
            if (sel) target = sel;
          } catch (_) {}
        }
        const closeBtn = await findTabCloseBtn(app, target.frame);
        let method = "close_btn";
        if (closeBtn) {
          await app.click(closeBtn.element_token);
        } else {
          method = "hotkey_fg";
          await cua.call("hotkey", { pid: w.pid, window_id: w.window_id, keys: ["cmd", "w"], delivery_mode: "foreground" });
        }
        await cua.sleep(180);
        closed.push({ window_id: w.window_id, title, method });
        try {
          const afterTabs = await app.query({ role: "radiobutton" });
          const afterCount = (afterTabs || []).filter(t => t && rx.test(this.text(t))).length;
          if (afterCount >= matches.length) {
            stuck++;
            if (stuck >= 2) break;
          } else {
            stuck = 0;
          }
        } catch (_) {
          break;
        }
      }
    }
    const remainingTabs = (await this.chromeTabs(appName)).filter(t => rx.test(t.title) && (o.includePinned || !t.pinned));
    return { closed, remainingCount: remainingTabs.length, remaining: remainingTabs.map(t => ({ window_id: t.window_id, title: t.title })) };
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
          await this.closeWindow(w, { discard: true });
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


def add_script_error_hint(error_msg: str | None, script: str) -> str | None:
    """Append a concise 1-line API hint when a script hits common `cua.*` or stale-token errors."""
    if not error_msg:
        return error_msg

    hints: list[str] = []

    if "stale" in error_msg.lower():
        hints.append(
            "element_token becomes stale after click/setValue changes DOM or focus; "
            "re-query via `await app.query(...)` before the next action or use "
            "`await ui.fillForm(app, { 'Field Label': 'value' }, { submit: 'Submit' })` "
            "(also omit `open_url` on retries if the tab is already open)"
        )

    if "settimeout is not defined" in error_msg.lower():
        hints.append("QuickJS has no setTimeout; use `await cua.sleep(ms)` instead")

    err_low = error_msg.lower()
    if "no window for pid" in err_low:
        hints.append(
            "app has no open window yet; wait briefly (`await cua.sleep(300)`), "
            "use `await ui.open(appName)`, or for documents use `await ui.setDocText(appName, text, {fresh: true})`"
        )
    if "cannot read property 'pid' of null" in err_low or "cannot read properties of null" in err_low:
        hints.append(
            "ui.frontWindow(...) returned null (app may still be launching or have no visible window); "
            "sleep briefly and retry or check `await ui.runningApps()`"
        )

    if "not a live window" in err_low:
        hints.append(
            "window_id is closed/stale; fetch a fresh window via "
            "`const win = await ui.frontWindow('Google Chrome')`"
        )

    if "not a function" in error_msg:
        line_match = _LINE_ERR_RE.search(error_msg)
        target_snippet = script
        if line_match and "prelude line" not in error_msg:
            lines = script.splitlines()
            idx = int(line_match.group(1)) - 1
            if 0 <= idx < len(lines):
                target_snippet = lines[idx]

        if "cua.killApp" in target_snippet:
            hints.append("cua.killApp does not exist; use `await ui.quitApp(appName, {discardUnsaved: true})`")
        if "cua.hotkey" in target_snippet:
            hints.append("cua.hotkey does not exist; use `await ui.hotkey(winOrApp, ['cmd','w'])` or `await app.hotkey(['cmd','w'])`")
        if "cua.typeText" in target_snippet:
            hints.append("cua.typeText does not exist; use `await app.typeText(text, el.element_token)` or `await ui.fillForm(app, ...)`")
        if "bringToFront" in target_snippet:
            hints.append("bringToFront does not exist; use `await ui.open(appName)` to activate an app or pass `open_app`/`open_url`")
        if re.search(
            r"\b(?!app\b|target\b|wApp\b|pApp\b)[A-Za-z_$][\w$]*\.(query|click|doubleClick|setValue|typeText)\s*\(",
            target_snippet,
        ):
            hints.append(
                "elements from app.query() are plain objects; call `app.click(el.element_token)` and "
                "`app.query(...)` on the app handle (for Chrome tabs use `ui.closeChromeTabs(pattern)`)"
            )

    if not hints:
        return error_msg
    return f"{error_msg} | Hint: {'; '.join(hints)}."
