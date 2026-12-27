"""Compress the app page and its config, which Gradio sends uncompressed.

Gradio's own BrotliMiddleware only compresses paths with a file extension (.js, .css, .json, ...), so the page itself
(``/``: 8.7 MB, the whole UI config inlined) and ``/config`` (2.6 MB) went out as they are on every page load. Over a
remote link (RunPod / Massed Compute proxies, Gradio share links) that is about 11 MB per load; Brotli at Gradio's own
quality 4 makes it 0.5 MB in about 35 ms of CPU (measured 2026-11-23, V39.3). This middleware applies Gradio's
Brotli responder (or Starlette's gzip one) to those GET routes only; event streams and uploads are untouched.
"""

from __future__ import annotations


class PageCompressionMiddleware:
    PATHS = ("", "/config", "/gradio_api/info", "/info")

    def __init__(self, app, quality: int = 4, minimum_size: int = 4096):
        self.app = app
        self.quality = quality
        self.minimum_size = minimum_size

    def _wanted(self, scope) -> bool:
        if scope.get("type") != "http" or scope.get("method") != "GET":
            return False
        path = scope.get("path", "")
        root = scope.get("root_path", "") or ""
        if root and path.startswith(root):
            path = path[len(root):]
        return path.rstrip("/") in self.PATHS

    async def __call__(self, scope, receive, send):
        if not self._wanted(scope):
            return await self.app(scope, receive, send)
        accept = ""
        for name, value in scope.get("headers", []):
            if name == b"accept-encoding":
                accept = value.decode("latin-1")
                break
        responder = None
        try:
            if "br" in accept:
                from gradio.brotli_middleware import BrotliResponder, Mode

                responder = BrotliResponder(self.app, self.quality, Mode.text, 22, 0, self.minimum_size)
            elif "gzip" in accept:
                from starlette.middleware.gzip import GZipResponder

                responder = GZipResponder(self.app, self.minimum_size, 6)
        except ImportError:  # an older Gradio / Starlette without these responders: send it as it is
            responder = None
        if responder is None:
            return await self.app(scope, receive, send)
        return await responder(scope, receive, send)


def app_kwargs() -> dict:
    """``launch(app_kwargs=...)`` adding the middleware to Gradio's FastAPI app."""
    from starlette.middleware import Middleware

    from .gradio_frontend_patch import FrontendPatchMiddleware

    return {"middleware": [Middleware(PageCompressionMiddleware), Middleware(FrontendPatchMiddleware)]}
