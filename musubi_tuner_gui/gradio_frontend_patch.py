"""Serve three of Gradio's frontend functions in a faster form with the same results.

Gradio 6 does work here that grows with (components x events) - about 2300 x 1200, twice, on every page load:

* ``find_attached_events`` (core-*.js) scans every event for every component and reads the component's id through
  Svelte's proxy each time. The replacement indexes the events by component once per event list.
* ``set_event_args`` (Blocks-*.js) fetches the state of every event's component (a search of the component tree) before
  it finds that the event has no arguments to set. The replacement looks at the arguments first.
* ``get_state`` (core-*.js) searches the component tree for every input of an event, also when the component is on the
  page and answers for itself. The replacement searches only for the others.

Nothing in the Gradio install is changed: the middleware answers for those files with the replaced text, and only when
the exact original text is found once. After a Gradio update that changes them the original files are served;
``tests/test_gradio_frontend_patch.py`` then fails, as a reminder to look at them again (or to drop this module, if
Gradio has fixed them). ``MUSUBI_GRADIO_PATCH=0`` turns it off.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

REPLACEMENTS = (
    (
        "core-*.js",
        "find_attached_events(e,t){let n=t.filter(t=>t.targets.find(([t])=>t===e.id)).map(t=>{let n=t.targets.find(([t])=>t===e.id);"
        "return n?n[1]:null}).filter(Boolean);return e.props.shared_props.attached_events=n,e}",
        # an event counts once per component, with its first target that names it, in event order: as in the original
        "find_attached_events(e,t){let i=this.attached_index;if(!i||i.list!==t||i.size!==t.length){let r=new Map;for(let e of t){let t=new Set;"
        "for(let[n,i]of e.targets)if(!t.has(n)&&(t.add(n),i)){let e=r.get(n);e?e.push(i):r.set(n,[i])}}"
        "i=this.attached_index={list:t,size:t.length,by_id:r}}"
        "return e.props.shared_props.attached_events=[...i.by_id.get(e.id)||[]],e}",
    ),
    (
        "core-*.js",
        "async get_state(e){let t=this.#s.get(e),n=Z(this.root,e);return!t&&!n?null:t?await t():n?Promise.resolve({value:n.props.props.value}):null}",
        "async get_state(e){let t=this.#s.get(e);if(t)return await t();let n=Z(this.root,e);return n?{value:n.props.props.value}:null}",
    ),
    (
        "Blocks-*.js",
        "async set_event_args(e,t){let n={},r=await this.get_state_cb?.(e);",
        "async set_event_args(e,t){if(Object.keys(t).length===0)return()=>{};let n={},r=await this.get_state_cb?.(e);",
    ),
)


@functools.lru_cache(maxsize=1)
def patched_files() -> dict[str, tuple[bytes, str]]:
    """{file name: (replaced content, ETag)} of the installed Gradio; empty when its code is not the known one."""
    if os.environ.get("MUSUBI_GRADIO_PATCH", "1").strip() == "0":
        return {}
    import gradio

    folder = Path(gradio.__file__).parent / "templates" / "frontend" / "assets"
    texts: dict[str, str] = {}
    for pattern, original, replacement in REPLACEMENTS:
        for path in folder.glob(pattern):
            try:
                text = texts.get(path.name) or path.read_text("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if text.count(original) == 1:
                texts[path.name] = text.replace(original, replacement)
    files = {name: text.encode("utf-8") for name, text in texts.items()}
    return {name: (content, f'"{hashlib.sha256(content).hexdigest()[:32]}"') for name, content in files.items()}


class FrontendPatchMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("method") in ("GET", "HEAD"):
            folder, _, name = scope.get("path", "").rpartition("/")
            if folder.endswith("/assets") and name.endswith(".js") and name in patched_files():
                from starlette.responses import Response

                content, etag = patched_files()[name]
                # no-cache: the browser asks each time (a 304 when nothing changed), as the file name is Gradio's own
                headers = {"ETag": etag, "Cache-Control": "no-cache"}
                seen = dict(scope.get("headers", [])).get(b"if-none-match", b"").decode("latin-1")
                if etag.strip('"') in seen:
                    response = Response(status_code=304, headers=headers)
                else:
                    response = Response(content, media_type="text/javascript", headers=headers)
                return await response(scope, receive, send)
        return await self.app(scope, receive, send)
