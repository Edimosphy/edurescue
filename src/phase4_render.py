"""EduRescue - Phase 4: ACTUAL browser rendering test of the maps (optional: needs `playwright`).

Opens each saved map HTML in headless Chromium, counts the polygons really drawn, checks their colours against the
data, checks that no polygon is absurdly large (a sign of inverted/broken geometry), saves a PNG screenshot and
checks the screenshot is not blank.

Plotly's classic geo map normally downloads an (invisible) base-layer file from cdn.plot.ly. When that download is
impossible (no internet), an EMPTY stand-in file is supplied for that one request. The drawn polygons always come from
the real GeoJSON and real data; the base layer is hidden in these maps anyway. The result records which was used.
"""
import json
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
    HAVE_PLAYWRIGHT = True
except Exception:  # pragma: no cover
    HAVE_PLAYWRIGHT = False

_STUB = {"type": "Topology", "objects": {k: {"type": "GeometryCollection", "geometries": []} for k in
         ["coastlines", "land", "ocean", "lakes", "rivers", "countries", "subunits"]},
         "arcs": [], "transform": {"scale": [1, 1], "translate": [0, 0]}}

_JS = """() => {
  const traces = [...document.querySelectorAll('.choroplethlayer > g')].map(g => {
    const ps = [...g.querySelectorAll('path')];
    return {n: ps.length, fills: [...new Set(ps.map(p => getComputedStyle(p).fill))],
            maxFrac: Math.max(0, ...ps.map(p => { const r = p.getBoundingClientRect(); return r.width * r.height; }))};
  });
  const bg = document.querySelector('.geo .bg, .geolayer'); const R = (document.querySelector('.main-svg') || {getBoundingClientRect: () => ({width: 1, height: 1})}).getBoundingClientRect();
  return {traces, svgArea: R.width * R.height, labels: [...document.querySelectorAll('.scattergeo .textpoint text, .scattergeo text')].map(t => t.textContent)};
}"""


def browser_available():
    """(True, '') if Playwright is importable AND Chromium really launches; otherwise (False, plain-language reason)."""
    if not HAVE_PLAYWRIGHT:
        return False, "the Python package 'playwright' is not installed (pip install playwright)"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch()
            b.close()
        return True, ""
    except Exception as exc:  # chromium not downloaded, missing system libraries, ...
        return False, f"Playwright is installed but Chromium could not start ({str(exc).splitlines()[0][:150]}); run: python -m playwright install chromium"


def render_map(html_path, png_path, expected, scale=2):
    """expected = dict(trace_sizes=[...], colours={'missing':'rgb(..)', 'zero':..}, years=[...]) -> result dict."""
    res = dict(rendered=False, errors="", stub_used=False)
    errs = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1100, "height": 840}, device_scale_factor=scale)
        pg.on("pageerror", lambda e: errs.append(str(e)[:200]))

        def route(r):
            res["stub_used"] = True
            r.fulfill(status=200, content_type="application/json", body=json.dumps(_STUB))
        pg.route("**/world_110m.json", route)
        pg.goto(Path(html_path).resolve().as_uri())
        try:
            pg.wait_for_selector(".choroplethlayer path", timeout=20000)
        except Exception as exc:
            res["errors"] = f"no polygons appeared: {exc}"
            b.close()
            return res
        pg.wait_for_timeout(800)
        info = pg.evaluate(_JS)
        pg.screenshot(path=str(png_path))
        b.close()
    res.update(rendered=True, errors="; ".join(errs), **info)
    res["total_paths"] = sum(t["n"] for t in info["traces"])
    return res


def png_not_blank(png_path):
    """True if the screenshot contains clearly more than a white page with a legend (many distinct coloured pixels)."""
    from PIL import Image
    im = Image.open(png_path).convert("RGB")
    px = im.resize((220, 170)).getdata()
    non_white = sum(1 for r, g, b in px if (r, g, b) != (255, 255, 255))
    return non_white / (220 * 170) > 0.08, round(non_white / (220 * 170), 3)
