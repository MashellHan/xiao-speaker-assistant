"""Bundled static assets for the Nomi Web Control Console.

Source files live cleanly separated as `index.html`, `console.css`, `console.js`, and `favicon.svg`.
`load_console_html()` composes them into a single self-contained HTML document (including inline
data-URI favicon so remote console tunnels and older relays show the icon with zero extra round-trips).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

_WEB_DIR = Path(__file__).resolve().parent
_CSS_PLACEHOLDER = "/* INLINE_CSS_PLACEHOLDER */"
_JS_PLACEHOLDER = "// INLINE_JS_PLACEHOLDER"
_FAVICON_DATA_URI_PLACEHOLDER = "__FAVICON_DATA_URI__"


@lru_cache(maxsize=1)
def load_console_css() -> str:
    return (_WEB_DIR / "console.css").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_console_js() -> str:
    return (_WEB_DIR / "console.js").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_favicon_svg() -> str:
    return (_WEB_DIR / "favicon.svg").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_favicon_data_uri() -> str:
    svg = " ".join(load_favicon_svg().split())
    return "data:image/svg+xml," + quote(svg, safe="!#$&'()*+,/:;=?@[]")


@lru_cache(maxsize=1)
def load_console_html() -> str:
    template = (_WEB_DIR / "index.html").read_text(encoding="utf-8")
    return (
        template.replace(_FAVICON_DATA_URI_PLACEHOLDER, load_favicon_data_uri())
        .replace(_CSS_PLACEHOLDER, load_console_css(), 1)
        .replace(_JS_PLACEHOLDER, load_console_js(), 1)
    )
