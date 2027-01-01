"""Self-polling live training monitor (dashboard + last 100 log lines + download log).

No ``gr.Timer``: in Gradio 6 every event, including a timer tick, runs the frontend's per-component
status bookkeeping, which on a page this size costs hundreds of milliseconds of browser time per
tick. Instead one ``gr.HTML`` component polls its own server function once per second while it is
on screen and patches its DOM directly. When nothing changed the reply is a few bytes: the dashboard
(a few KB) is sent when the run's state changed, the log tail only when new lines were committed
(a progress-bar redraw sends just that one line), and the elapsed clock ticks in the browser.
"""

from __future__ import annotations

import html
import time

import gradio as gr

from . import run_control as RC
from .dashboard import render_dashboard
from .downloads import DOWNLOADS
from .runner import RUNNER

LOG_LINES = 100


def monitor_poll(seen):
    """Server function called from the browser: ``seen`` = [run version, download version, log version, run-control key]."""
    try:
        seen_version, seen_download, seen_log = (list(seen) + [-1, -1, -1])[:3] if isinstance(seen, (list, tuple)) else (-1, -1, -1)
        seen_rc = str((list(seen) + [None] * 4)[3]) if isinstance(seen, (list, tuple)) else None
    except Exception:
        seen_version, seen_download, seen_log, seen_rc = -1, -1, -1, None
    snapshot = RUNNER.snapshot()
    download_version, download_status, download_text = DOWNLOADS.snapshot()
    active = bool(snapshot["active"])
    reply = {"v": snapshot["version"], "lv": snapshot["log_version"], "dv": download_version, "active": active, "now": time.time()}
    if snapshot["version"] != seen_version:
        reply["dash"] = render_dashboard(snapshot)
        reply["pl"] = snapshot["progress_line"]
    if snapshot["log_version"] != seen_log:
        reply["log"] = RUNNER.log_text(LOG_LINES)
    if download_version != seen_download:
        reply["dl"] = download_text if download_status != "idle" else ""
        reply["ds"] = download_status
    rc_key, rc_html = RC.panel(snapshot)  # run control: a few file stats per poll, the HTML only when it changed
    reply["rk"] = rc_key
    if rc_key != seen_rc:
        reply["rc"] = rc_html
    return reply


def run_control_send(args):
    """Server function of the run-control buttons: ``args`` = [command, run id shown on the page, Blocks to Swap box]."""
    try:
        command, run_id, blocks = (list(args) + [None, None, None])[:3] if isinstance(args, (list, tuple)) else (None, None, None)
        ok, message = RC.send_command(RUNNER.snapshot(), str(command or ""), str(run_id) if run_id else None, blocks)
    except Exception as exc:  # never let a button break the monitor
        ok, message = False, f"Could not send the command: {exc}"
    return {"ok": ok, "message": message}


def build_monitor(root_id: str) -> gr.HTML:
    snapshot = RUNNER.snapshot()
    initial = (
        '<div class="ud-monitor">'
        f'<div class="mon-dash">{render_dashboard(snapshot)}</div>'
        f'<div class="mon-rc">{RC.panel(snapshot)[1]}</div>'
        '<div class="mon-log-wrap">'
        '<div class="mon-log-head"><span>📟 Training Status · last 100 log lines</span>'
        '<button type="button" class="mon-copy" title="Copy the log">📋 Copy</button></div>'
        f'<pre class="mon-log" tabindex="0">{html.escape(RUNNER.log_tail(LOG_LINES))}</pre>'
        "</div></div>"
    )
    return gr.HTML(
        initial,
        js_on_load=MONITOR_JS.replace("__ROOT__", root_id),
        server_functions=[monitor_poll, run_control_send],
        elem_classes=["ws-monitor"],
    )


MONITOR_JS = r"""
const root = document.getElementById('__ROOT__');
const dash = element.querySelector('.mon-dash');
const log = element.querySelector('.mon-log');
const copy = element.querySelector('.mon-copy');
// run control (unified/run_control.py): the panel is replaced when its HTML changes; the last answer and an open
// "click again to stop" question are kept across replacements
const rcBox = element.querySelector('.mon-rc');
let rcKey = null, rcMessage = '', rcMessageAt = 0, rcConfirmUntil = 0;
const rcDecorate = () => {
  if (!rcBox) return;
  const message = rcBox.querySelector('.ud-rc-msg');
  const text = Date.now() - rcMessageAt < 12000 ? rcMessage : '';
  if (message && message.textContent !== text) message.textContent = text;
  const stop = rcBox.querySelector('.ud-rc-btn[data-rc="stop"]');
  if (stop) {
    if (!stop.dataset.label) stop.dataset.label = stop.textContent;
    const asking = Date.now() < rcConfirmUntil;
    const label = asking ? '⏹️ Click again: save and stop' : stop.dataset.label;
    if (stop.textContent !== label) stop.textContent = label;
    stop.classList.toggle('ud-rc-confirm', asking);
  }
};
if (rcBox) rcBox.addEventListener('click', async (event) => {
  const button = event.target.closest('.ud-rc-btn');
  if (!button || button.disabled) return;
  const command = button.dataset.rc;
  if (command === 'stop' && Date.now() >= rcConfirmUntil) {  // a graceful stop asks once more
    rcConfirmUntil = Date.now() + 5000;
    rcDecorate();
    setTimeout(rcDecorate, 5100);
    return;
  }
  rcConfirmUntil = 0;
  const panel = button.closest('.ud-rc');
  const box = command === 'resume' && panel ? panel.querySelector('.ud-rc-blocks') : null;
  const blocks = box ? (box.validity.badInput ? 'this text' : box.value) : null;  // the browser hides text that is no number
  button.disabled = true;
  try {
    const reply = await server.run_control_send([command, panel ? panel.dataset.run : null, blocks]);
    rcMessage = (reply && reply.message) || '';
  } catch (error) {
    rcMessage = '⚠️ The command could not be sent';
  }
  rcMessageAt = Date.now();
  rcDecorate();
  setTimeout(rcDecorate, 12100);
  tick(true);
  setTimeout(() => tick(true), 1500);
});
let version = -1, logVersion = -1, downloadVersion = -1, inflight = false, inflightAt = 0, request = 0, ticks = 0, offset = 0;
let lines = '', progress = '';  // committed log lines + the live progress-bar line, shown together
// The download log box sits in the Model Files section, which is not on the page while collapsed:
// keep the latest text and write it whenever the box is there.
let downloadText = null, downloadStatus = null;
// a finished download: the model-file chips ("— not found") are checked again (a hidden button of the workspace)
const refreshFiles = () => { const button = root ? root.querySelector('.ws-files-refresh') : null; if (button) button.click(); };
const showDownload = () => {
  const box = downloadText !== null && root ? root.querySelector('.dl-log') : null;
  if (!box || box.textContent === downloadText) return;
  box.textContent = downloadText;
  box.scrollTop = box.scrollHeight;
  box.classList.toggle('has-text', !!downloadText);
};

// Elapsed time and "… ago" texts tick here, so an unchanged run costs the server nothing to re-render.
const pad = (n) => String(n).padStart(2, '0');
const duration = (s) => {
  s = Math.max(0, Math.floor(s));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return d ? `${d}d ${pad(h)}:${pad(m)}:${pad(r)}` : `${h}:${pad(m)}:${pad(r)}`;
};
const ago = (s) => (s < 60 ? `${Math.floor(s)} s ago` : s < 3600 ? `${Math.floor(s / 60)} min ago` : `${(s / 3600).toFixed(1)} h ago`);
const clock = () => {
  const now = Date.now() / 1000 + offset;
  dash.querySelectorAll('[data-since]').forEach((el) => { const t = duration(now - Number(el.dataset.since)); if (el.textContent !== t) el.textContent = t; });
  dash.querySelectorAll('[data-ago]').forEach((el) => { const t = ago(Math.max(0, now - Number(el.dataset.ago))); if (el.textContent !== t) el.textContent = t; });
};

// Minimal DOM patch: keeps unchanged nodes (so CSS transitions such as the progress bar animate).
const morph = (target, html) => {
  const next = document.createElement('div');
  next.innerHTML = html;
  const patch = (a, b) => {
    if (a.nodeType !== b.nodeType || a.nodeName !== b.nodeName) { a.replaceWith(b.cloneNode(true)); return; }
    if (a.nodeType === 3) { if (a.nodeValue !== b.nodeValue) a.nodeValue = b.nodeValue; return; }
    if (a.nodeType !== 1) return;
    for (const attr of Array.from(a.attributes)) if (!b.hasAttribute(attr.name)) a.removeAttribute(attr.name);
    for (const attr of Array.from(b.attributes)) if (a.getAttribute(attr.name) !== attr.value) a.setAttribute(attr.name, attr.value);
    const ac = Array.from(a.childNodes), bc = Array.from(b.childNodes);
    for (let i = 0; i < bc.length; i++) { if (i < ac.length) patch(ac[i], bc[i]); else a.appendChild(bc[i].cloneNode(true)); }
    for (let i = ac.length - 1; i >= bc.length; i--) ac[i].remove();
  };
  const ac = Array.from(target.childNodes), bc = Array.from(next.childNodes);
  if (ac.length !== bc.length) { target.innerHTML = html; return; }
  for (let i = 0; i < bc.length; i++) patch(ac[i], bc[i]);
};

const tick = async (force) => {
  if (inflight && Date.now() - inflightAt < 20000) return;  // a request the network lost must not stop the monitor
  if (!force && (document.visibilityState !== 'visible' || element.offsetParent === null)) return;
  inflight = true;
  inflightAt = Date.now();
  const id = ++request;
  try {
    // every 15 s the dashboard is re-rendered anyway (stall warning, server-side "… ago" texts)
    const refresh = force || ++ticks % 15 === 0;
    const reply = await server.monitor_poll([refresh ? -1 : version, downloadVersion, logVersion, rcKey]);
    if (reply && id === request) {  // a late reply of an abandoned request is older than the current state
      if (typeof reply.now === 'number') offset = reply.now - Date.now() / 1000;
      if (reply.dash !== undefined) { morph(dash, reply.dash); clock(); }
      if (reply.log !== undefined || reply.pl !== undefined) {
        if (reply.log !== undefined) { lines = reply.log; logVersion = reply.lv; }
        if (reply.pl !== undefined) progress = reply.pl;
        const text = progress ? (lines ? lines + '\n' + progress : progress) : lines;
        if (log.textContent !== text) {
          const stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 12;
          log.textContent = text;
          if (stick) log.scrollTop = log.scrollHeight;
        }
      }
      version = reply.v;
      if (rcBox && reply.rc !== undefined) {
        morph(rcBox, reply.rc);  // in place: the buttons stay the same nodes while the step / answers change
        rcDecorate();
      }
      if (reply.rk !== undefined) rcKey = reply.rk;
      if (root) {
        root.setAttribute('data-running', reply.active ? '1' : '0');
        // a stop question left open when the run ended must not greet the next run
        if (!reply.active && root.getAttribute('data-stopask') === '1') root.setAttribute('data-stopask', '0');
      }
      if (reply.dl !== undefined) { downloadVersion = reply.dv; downloadText = reply.dl; }
      if (reply.ds !== undefined) {
        if (reply.ds === 'finished' && downloadStatus !== 'finished') refreshFiles();
        downloadStatus = reply.ds;
      }
      showDownload();
    }
  } catch (error) {
    // the server restarted or the page is closing: try again on the next tick
  } finally {
    if (id === request) inflight = false;
  }
};

if (copy) copy.addEventListener('click', async () => {
  const text = log.textContent || '';
  let done = false;
  try { if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); done = true; } } catch (e) {}
  if (!done) {  // plain http from another PC (LAN address): no clipboard API there, the selection copy still works
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    try { done = document.execCommand('copy'); } catch (e) {}
    area.remove();
  }
  copy.textContent = done ? '✅ Copied' : '⚠️ Copy failed';
  setTimeout(() => (copy.textContent = '📋 Copy'), 1500);
});
// 🏆 card: open the finder section and show its results (the section renders its content once opened)
dash.addEventListener('click', (event) => {
  if (!event.target.closest('.ud-best-show') || !root) return;
  const section = root.querySelector('.sec-bcf');
  if (!section) return;
  const header = section.querySelector('button.label-wrap');
  if (header && !header.classList.contains('open')) header.click();
  const reveal = (tries) => {  // the results are on the page once the server answered
    const result = section.querySelector('.bcf-result, .bcf-empty');
    if (result) result.scrollIntoView({ behavior: 'smooth', block: 'start' });
    else if (tries > 0) setTimeout(() => reveal(tries - 1), 200);
  };
  const press = (tries) => {
    const button = section.querySelector('.bcf-show-btn');
    if (button) { button.click(); section.scrollIntoView({ behavior: 'smooth', block: 'start' }); setTimeout(() => reveal(50), 300); }
    else if (tries > 0) setTimeout(() => press(tries - 1), 150);
  };
  press(20);
});
log.scrollTop = log.scrollHeight;
window.__udPoll = window.__udPoll || {};
window.__udPoll['__ROOT__'] = () => { tick(true); setTimeout(() => tick(true), 700); };
tick(true);
setInterval(() => tick(false), 1000);
setInterval(() => { if (document.visibilityState === 'visible' && element.offsetParent !== null) clock(); }, 1000);
"""
