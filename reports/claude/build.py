#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the monograph (dist/index.html) and the explorer (dist/explorer.html).

    python3 build.py            # both pages
    python3 build.py --check    # also fail on unresolved references
    python3 build.py --only ml      # one chapter, to dist/preview_ml.html
    python3 build.py --explorer me  # explorer only, to dist/explorer_me.html

Chapters are HTML fragments in src/chapters/NN_key.html. Each starts with a
<!--meta {...}--> header. Inside a fragment:

    <h3 id="ml-attn">Title</h3>          numbered 2.1, 2.2 ... and listed in the rail
    <figure id="fig-ml-x" class="wide">  numbered "Figure 2.1"; put {{chart:x}}, {{diagram:x}} or {{svg:x}} inside
    <div class="tbl" id="tab-ml-x">      numbered "Table 2.1"; put {{table:x}} inside, after <p class="cap">
    <div class="eq" id="eq-ml-x">        numbered "(2.1)"
    {ref:ID}                             "Figure 2.1", "Table 2.1", "Section 2.3", "Eq. 2.1"
    {via:ID|label}                       a cross-level link chip to another section
    {x:anchor|label}                     a link that opens the explorer at that anchor
    \\( latex \\)  and  \\[ latex \\]         maths, rendered to MathML at build time

Chart and table specs for chapter NN_key live in src/chapters/NN_key.charts.json.
"""
import html
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC, DIST = ROOT / "src", ROOT / "dist"
sys.path.insert(0, str(ROOT))
from lib import charts, diagram  # noqa: E402

KATEX_DIR = pathlib.Path("/tmp/claude-1000/s/559868898725/scratchpad/node")
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500'
         '&amp;family=IBM+Plex+Sans+Condensed:wght@400;500;600&amp;family=STIX+Two+Text:ital,wght@0,400;0,600;1,400;1,600&amp;display=swap">')
LEVEL_NAME = {"ml": "ML architecture", "cir": "Circuits", "uarch": "Microarchitecture", "arch": "Computer architecture", "meth": ""}
KIND_WORD = {"fig": "Figure", "tab": "Table", "sec": "Section", "eq": "Eq.", "ch": "Chapter", "app": "Appendix"}

problems = []
CITES = {}


def cite_registry():
    """Reference keys in the order of the reference list (<li id="ref-KEY"> inside <ol class="refs">), numbered from 1.
    Any chapter may cite with {cite:key} or {cite:key1,key2}."""
    out = {}
    for f in sorted((SRC / "chapters").glob("*.html")):
        raw = f.read_text()
        for lst in re.findall(r'<ol class="refs"[^>]*>(.*?)</ol>', raw, re.S):
            for k in re.findall(r'<li id="ref-([\w-]+)"', lst):
                if k in out:
                    warn(f"{f.name}: duplicate reference key '{k}'")
                out.setdefault(k, len(out) + 1)
    return out


def warn(msg):
    problems.append(msg)


# ------------------------------------------------------------------ maths
MATH_CACHE_TAG = "all"


def render_math(snippets):
    """snippets: list of (latex, display). Returns list of MathML strings, cached on disk."""
    cache_file = ROOT / f".mathcache.{MATH_CACHE_TAG}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [s for s in dict.fromkeys(snippets) if f"{int(s[1])}|{s[0]}" not in cache]
    if todo:
        script = ("const k=require('katex');const inp=JSON.parse(require('fs').readFileSync(0,'utf8'));"
                  "const out=inp.map(([t,d])=>{try{return k.renderToString(t,{output:'mathml',displayMode:d,throwOnError:true})}"
                  "catch(e){return 'ERR:'+e.message}});process.stdout.write(JSON.stringify(out));")
        res = subprocess.run(["node", "-e", script], input=json.dumps(todo), capture_output=True, text=True, cwd=KATEX_DIR)
        if res.returncode != 0:
            raise SystemExit("KaTeX failed: " + res.stderr[:2000])
        for (tex, disp), out in zip(todo, json.loads(res.stdout)):
            if out.startswith("ERR:"):
                warn(f"math error in {tex!r}: {out[4:]}")
                out = f'<code>{html.escape(tex)}</code>'
            cache[f"{int(disp)}|{tex}"] = out
        tmp = cache_file.with_suffix(f".tmp{__import__('os').getpid()}")
        tmp.write_text(json.dumps(cache))
        tmp.replace(cache_file)
    return [cache[f"{int(d)}|{t}"] for t, d in snippets]


_UNARY = re.compile(r"(\\\{|\(|,|=|\\in\b|\\le\b|\\ge\b|\\leq\b|\\geq\b|\\approx\b|\\to\b)(\s*)([-+])(?=\s*(?:\d|\\|[A-Za-z]))")


def _unary(tex):
    """A sign that follows an opening bracket, comma or relation is unary. MathML renderers space every
    <mo> in a flat row as a binary operator, so wrap such signs in braces, which KaTeX turns into zero spacing."""
    return _UNARY.sub(lambda m: f"{m.group(1)}{m.group(2)}{{{m.group(3)}}}", tex)


def expand_math(text):
    found = []
    pat = re.compile(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)
    for m in pat.finditer(text):
        found.append((_unary(html.unescape((m.group(1) or m.group(2)).strip())), m.group(1) is not None))
    if not found:
        return text
    rendered = iter(render_math(found))
    return pat.sub(lambda m: next(rendered), text)


# ------------------------------------------------------------------ chapter loading
class Chapter:
    def __init__(self, path):
        raw = path.read_text()
        m = re.match(r"\s*<!--meta\s*(\{.*?\})\s*-->", raw, re.S)
        if not m:
            raise SystemExit(f"{path.name}: missing <!--meta {{...}}--> header")
        self.meta = json.loads(m.group(1))
        self.body = raw[m.end():]
        self.path = path
        self.key = self.meta["key"]
        self.num = str(self.meta.get("num", ""))
        self.kind = self.meta.get("kind", "chapter")
        self.level = self.meta.get("level", "meth")
        spec_file = path.with_suffix(".charts.json")
        self.specs = json.loads(spec_file.read_text()) if spec_file.exists() else {}
        self.toc = []


def expand_blocks(ch, diagrams):
    def chart(m):
        name = m.group(1)
        if name not in ch.specs:
            warn(f"{ch.path.name}: no chart spec '{name}'")
            return f'<div class="fig-body">[missing chart {name}]</div>'
        try:
            return charts.render(ch.specs[name])
        except Exception as e:  # keep building; report every broken spec at once
            warn(f"{ch.path.name}: chart '{name}' failed: {type(e).__name__}: {e}")
            return f'<div class="fig-body">[chart {name} failed]</div>'

    def table(m):
        name = m.group(1)
        if name not in ch.specs:
            warn(f"{ch.path.name}: no table spec '{name}'")
            return ""
        return charts.html_table(ch.specs[name])

    def dg(m):
        name = m.group(1)
        if name not in diagrams:
            warn(f"{ch.path.name}: no diagram '{name}'")
            return f'<div class="fig-body">[missing diagram {name}]</div>'
        return f'<div class="fig-body">{diagrams[name].svg(mode="page")}</div>'

    def svgfile(m):
        f = SRC / "figures" / (m.group(1) + ".svg")
        if not f.exists():
            warn(f"{ch.path.name}: no figure file '{f.name}'")
            return ""
        return f'<div class="fig-body">{f.read_text()}</div>'

    b = ch.body
    b = re.sub(r"\{\{chart:([\w-]+)\}\}", chart, b)
    b = re.sub(r"\{\{table:([\w-]+)\}\}", table, b)
    b = re.sub(r"\{\{diagram:([\w-]+)\}\}", dg, b)
    b = re.sub(r"\{\{svg:([\w-]+)\}\}", svgfile, b)
    ch.body = b


def number(ch, reg):
    """Number headings, figures, tables and equations; fill the reference registry."""
    n = ch.num
    c = {"h3": 0, "h4": 0, "fig": 0, "tab": 0, "eq": 0}

    def put(id_, kind, label, title=""):
        if id_ in reg:
            warn(f"duplicate id '{id_}' ({ch.path.name})")
        reg[id_] = dict(kind=kind, label=label, title=title, ch=ch.key, level=ch.level)

    def heading(m):
        tag, attrs, title = m.group(1), m.group(2), m.group(3)
        idm = re.search(r'id="([^"]+)"', attrs)
        if tag == "h3":
            c["h3"] += 1
            c["h4"] = 0
            label = f"{n}.{c['h3']}" if n else ""
        else:
            c["h4"] += 1
            label = f"{n}.{c['h3']}.{c['h4']}" if n else ""
        plain = re.sub(r"<[^>]+>", "", title).strip()
        if idm:
            put(idm.group(1), "sec", label, plain)
            if tag == "h3":
                ch.toc.append((idm.group(1), label, plain))
        elif tag == "h3":
            warn(f"{ch.path.name}: h3 without id: {plain!r}")
        sn = f'<span class="sn">{label}</span>' if label else ""
        return f"<{tag}{attrs}>{sn}{title}</{tag}>"

    b = re.sub(r"<(h3|h4)((?:\s[^>]*)?)>(.*?)</\1>", heading, ch.body, flags=re.S)

    def figure(m):
        attrs, inner = m.group(1), m.group(2)
        idm = re.search(r'id="([^"]+)"', attrs)
        c["fig"] += 1
        label = f"{n}.{c['fig']}" if n else str(c["fig"])
        cap = re.search(r"<figcaption>(.*?)</figcaption>", inner, re.S)
        if idm:
            put(idm.group(1), "fig", label, re.sub(r"<[^>]+>|\{[^}]*\}", "", cap.group(1)).strip()[:90] if cap else "")
        else:
            warn(f"{ch.path.name}: figure without id")
        inner = inner.replace("<figcaption>", f'<figcaption><b class="fn">Figure {label}.</b>', 1)
        return f"<figure{attrs}>{inner}</figure>"

    b = re.sub(r"<figure((?:\s[^>]*)?)>(.*?)</figure>", figure, b, flags=re.S)

    def tbl(m):
        attrs = m.group(1)
        idm = re.search(r'id="([^"]+)"', attrs)
        if not idm:
            return m.group(0)
        c["tab"] += 1
        label = f"{n}.{c['tab']}" if n else str(c["tab"])
        put(idm.group(1), "tab", label)
        return f'<div{attrs}><p class="cap"><b class="fn">Table {label}.</b>'

    b = re.sub(r'<div((?:\s[^>]*)?class="tbl[^"]*"[^>]*)>\s*<p class="cap">', tbl, b)

    def eq(m):
        attrs, inner = m.group(1), m.group(2)
        idm = re.search(r'id="([^"]+)"', attrs)
        c["eq"] += 1
        label = f"{n}.{c['eq']}" if n else str(c["eq"])
        if idm:
            put(idm.group(1), "eq", label)
        return f'<div{attrs}><div class="eqb">{inner}</div><span class="eqn">({label})</span></div>'

    b = re.sub(r'<div((?:\s[^>]*)?class="eq"[^>]*)>(.*?)</div>', eq, b, flags=re.S)
    ch.body = b


def resolve(ch, reg, anchors):
    def ref(m):
        id_ = m.group(1)
        text = m.group(2)
        if id_ not in reg:
            warn(f"{ch.path.name}: unresolved ref '{id_}'")
            return f'<span class="bad">[{id_}]</span>'
        r = reg[id_]
        word = KIND_WORD[r["kind"]]
        label = f'{word}&nbsp;{r["label"]}' if r["label"] else html.escape(r["title"])
        return f'<a class="xr" href="#{id_}">{text or label}</a>'

    def via(m):
        id_ = m.group(1)
        text = m.group(2)
        if id_ not in reg:
            warn(f"{ch.path.name}: unresolved via '{id_}'")
            return f'<span class="bad">[{id_}]</span>'
        r = reg[id_]
        tail = f' <span class="sx">{"§" if r["kind"] == "sec" else KIND_WORD[r["kind"]] + " "}{r["label"]}</span>' if r["label"] else ""
        return (f'<a class="via" href="#{id_}" title="{LEVEL_NAME.get(r["level"], "")}"><i class="lv lv-{r["level"]}"></i>'
                f'{text or html.escape(r["title"])}{tail}</a>')

    def xl(m):
        a = m.group(1)
        text = m.group(2)
        base = re.sub(r"^nc[1-5](-|$)", "", a)
        base = re.sub(r"^v0\d\d(-|$)", "", base)
        base = re.sub(r"(^layout-|-layout$|^layout$)", "", base) or "dp"
        if anchors is not None and base not in anchors:
            warn(f"{ch.path.name}: unknown explorer anchor '{a}'")
        label = text or (anchors or {}).get(base, {}).get("title", a)
        return f'<a class="go" href="explorer.html#{a}" data-x="{a}">{label}</a>'

    def cite(m):
        out = []
        for k in re.split(r"\s*,\s*", m.group(1).strip()):
            n = CITES.get(k)
            if n is None:
                warn(f"{ch.path.name}: unknown citation '{k}'")
                out.append(f'<span class="bad">{k}</span>')
            else:
                out.append(f'<a class="ct" href="#ref-{k}">{n}</a>')
        return "[" + ", ".join(out) + "]"

    b = ch.body
    b = re.sub(r"\{cite:([\w, -]+)\}", cite, b)
    b = re.sub(r"\{ref:([\w-]+)(?:\|([^}]*))?\}", ref, b)
    b = re.sub(r"\{via:([\w-]+)(?:\|([^}]*))?\}", via, b)
    b = re.sub(r"\{x:([\w-]+)(?:\|([^}]*))?\}", xl, b)
    # an opening parenthesis stays on the line of the chip that follows it
    b = re.sub(r'\((<a class="(?:via|go)"[^>]*>.*?</a>)', r'<span class="nb">(\1</span>', b, flags=re.S)
    ch.body = b


# ------------------------------------------------------------------ page assembly
def chapter_html(ch):
    m = ch.meta
    if ch.kind == "front":
        return ch.body
    head = ""
    if ch.kind in ("chapter", "appendix"):
        num = f'<div class="ch-num">{ch.num}</div>' if ch.num else "<div></div>"
        kicker = f'<p class="ch-kicker">{m.get("kicker", "")}</p>' if m.get("kicker") else ""
        summ = f'<p class="ch-sum">{m["summary"]}</p>' if m.get("summary") else ""
        head = (f'<div class="ch-head"><div class="ch-band lv-{ch.level}"></div>{num}'
                f'<div>{kicker}<h2>{m["title"]}</h2>{summ}</div></div>')
    return f'<section class="chapter" id="{ch.key}" data-level="{ch.level}">{head}{ch.body}</section>'


def rail_html(chs):
    items = []
    for ch in chs:
        if ch.kind == "front" or ch.meta.get("nav") is False:
            continue
        sub = "".join(f'<li><a href="#{i}">{html.escape(t)}</a></li>' for i, _, t in ch.toc)
        sub = f"<ol>{sub}</ol>" if sub else ""
        items.append(f'<li data-ch="{ch.key}"><a href="#{ch.key}"><i class="lv lv-{ch.level}"></i><span class="n">{ch.num}</span>'
                     f'<span>{ch.meta.get("nav") or ch.meta["title"]}</span></a>{sub}</li>')
    return "".join(items)


def outline_registry(skip_key):
    """Ids promised by the outline, so a single-chapter preview can resolve links into chapters not built yet."""
    reg = {}
    for c in json.loads((SRC / "outline.json").read_text())["chapters"]:
        if c["key"] == skip_key:
            continue
        reg[c["key"]] = dict(kind="app" if c.get("kind") == "appendix" else "ch", label=c["num"], title=c["title"], ch=c["key"], level=c["level"])
        for i, (sid, title) in enumerate(c["sections"], 1):
            reg[sid] = dict(kind="sec", label=f'{c["num"]}.{i}', title=title, ch=c["key"], level=c["level"])
    return reg


def build_monograph(anchors, diagrams, check=False, only=None):
    files = sorted((SRC / "chapters").glob("[0-9]*.html"))
    chs = [Chapter(f) for f in files]
    reg = {}
    if only:
        chs = [c for c in chs if c.key in (only, "front")]
        if not any(c.key == only for c in chs):
            raise SystemExit(f"no chapter with key '{only}'")
        reg = outline_registry(only)
    for ch in chs:
        if ch.kind != "front":
            reg[ch.key] = dict(kind="app" if ch.kind == "appendix" else "ch", label=ch.num, title=ch.meta["title"], ch=ch.key, level=ch.level)
        expand_blocks(ch, diagrams)
        number(ch, reg)
    for ch in chs:
        resolve(ch, reg, anchors)
    body = "".join(chapter_html(ch) for ch in chs)
    body = expand_math(body)
    site = json.loads((SRC / "site.json").read_text())
    css = "\n".join((SRC / f).read_text() for f in ("tokens.css", "figures.css", "monograph.css"))
    js = (SRC / "monograph.js").read_text()
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(site["title"])}</title>
{FONTS}
<style>
{css}
</style>
</head>
<body>
{diagram.MARKERS}
<div class="page">
<nav class="rail" aria-label="Contents">
<p class="rail-title">{html.escape(site["rail_title"])}</p>
<ol>{rail_html(chs)}</ol>
<div class="rail-tools">
<a class="btn primary" href="explorer.html" data-x="home">Open the explorer <span aria-hidden="true">&rarr;</span></a>
</div>
<p class="rail-note">{site["rail_note"]}</p>
</nav>
<main>
{body}
</main>
</div>
<div id="tip" role="status" aria-live="polite"></div>
<div id="xo" role="dialog" aria-modal="true" aria-label="Interactive explorer">
<div class="xo-bar"><div><strong>Explorer</strong> <span id="xo-where"></span></div>
<button class="btn" id="xo-close" type="button">Back to the text <span aria-hidden="true">&times;</span></button></div>
<iframe id="xo-frame" title="Interactive explorer"></iframe>
</div>
<script>
{js}
</script>
</body>
</html>
"""
    DIST.mkdir(exist_ok=True)
    if only:
        (DIST / f"preview_{only}.html").write_text(page)
    else:
        (DIST / "index.html").write_text(page)
        (ROOT / ".registry.json").write_text(json.dumps(reg, indent=1))
    return len(page), reg


def load_diagrams(only=None):
    """Every src/diagrams_*.py exposes build() -> {name: Dg}. A broken module is reported, not fatal."""
    import importlib.util
    out = {}
    for f in sorted(SRC.glob("diagrams_*.py")) + sorted((SRC / "explorer").glob("diagrams_*.py")):
        try:
            spec = importlib.util.spec_from_file_location(f.stem, f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for k, v in mod.build().items():
                if k in out:
                    warn(f"duplicate diagram name '{k}' in {f.name}")
                out[k] = v
        except Exception as e:
            warn(f"{f.name}: {type(e).__name__}: {e}")
    return out


def main():
    global MATH_CACHE_TAG
    check = "--check" in sys.argv
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    if only:
        MATH_CACHE_TAG = only
    diagrams = load_diagrams()
    CITES.update(cite_registry())
    anchors = None
    afile = SRC / "explorer" / "anchors.json"
    if afile.exists():
        anchors = json.loads(afile.read_text())
    xfile = SRC / "explorer" / "build_explorer.py"
    if "--explorer" in sys.argv:          # explorer only, to dist/explorer_<tag>.html (safe for parallel authors)
        tag = sys.argv[sys.argv.index("--explorer") + 1]
        MATH_CACHE_TAG = "x-" + tag
        sys.path.insert(0, str(SRC / "explorer"))
        import build_explorer
        build_explorer.build(DIST, diagrams, {"warn": warn, "expand_math": expand_math}, out_name=f"explorer_{tag}.html", write_anchors=False)
        for p in problems:
            print("  ! " + p)
        return
    if xfile.exists() and not only:
        sys.path.insert(0, str(SRC / "explorer"))
        import build_explorer
        anchors = build_explorer.build(DIST, diagrams, {"warn": warn, "expand_math": expand_math})
    size, reg = build_monograph(anchors, diagrams, check, only)
    name = f"preview_{only}.html" if only else "index.html"
    print(f"{name} {size / 1024:.0f} KB, {len(reg)} referenceable ids"
          + (f", explorer anchors {len(anchors)}" if anchors else ", explorer anchors not defined yet"))
    for p in problems:
        print("  ! " + p)
    if check and problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
