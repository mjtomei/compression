# -*- coding: utf-8 -*-
"""Assemble dist/explorer.html from the node records in content_*.py."""
import html
import importlib.util
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import xlib  # noqa: E402
from lib import diagram  # noqa: E402

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500'
         '&amp;family=IBM+Plex+Sans+Condensed:wght@400;500;600&amp;family=STIX+Two+Text:ital,wght@0,400;0,600;1,400&amp;display=swap">')
ALL = "nc1 nc2 nc3 nc4 nc5"


def load_content(warn):
    nodes, ann, facts, alias = [], {}, {}, {}
    for f in sorted(HERE.glob("content_*.py")):
        try:
            spec = importlib.util.spec_from_file_location(f.stem, f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            nodes += mod.nodes()
            for name, target in (("ANN", ann), ("FACTS", facts), ("ALIAS", alias)):
                for k, v in getattr(mod, name, {}).items():
                    if isinstance(v, dict) and isinstance(target.get(k), dict):
                        target[k].update(v)
                    else:
                        target[k] = v
        except Exception as e:
            import traceback
            warn(f"explorer {f.name}: {type(e).__name__}: {e} | {traceback.format_exc().splitlines()[-3].strip()}")
    return nodes, ann, facts, alias


def variants(obj, kind):
    """Normalise a per-design-point field to [(dps, html)], merging design points that share identical output."""
    if obj is None:
        return []
    out = {}
    if callable(obj):
        for dp in xlib.DPS:
            r = obj(dp)
            if r is None:
                continue
            r = r.svg(mode="explorer") if hasattr(r, "svg") else r
            out.setdefault(r, []).append(dp)
        return [(" ".join(dps), h) for h, dps in out.items()]
    if isinstance(obj, dict):
        return [(dps, (d.svg(mode="explorer") if hasattr(d, "svg") else d)) for dps, d in obj.items()]
    return [("*", obj.svg(mode="explorer") if hasattr(obj, "svg") else obj)]


def missing_notice(node, have, what):
    covered = set()
    for dps, _ in have:
        covered |= set(xlib.DPS) if dps == "*" else set(dps.split())
    miss = [d for d in xlib.DPS if d not in covered]
    if not miss:
        return ""
    names = ", ".join(xlib.DPS[d]["name"] for d in miss)
    return (f'<div class="variant" data-dp="{" ".join(miss)}"><div class="notin"><strong>No {what} for {names}.</strong> '
            f'{node.missing.get(what, "This block is not part of that design point, or no data exists for it.")}</div></div>')


LIBRARY_ONLY = {"cell-compressor-42", "cell-ppgen", "cell-power-gate"}
_COVERED = {}


def covered_dps(n):
    """Design points for which a node has an architecture drawing (all of them when it has one drawing for all, or none)."""
    if n.id not in _COVERED:
        cov = set()
        for dps, _ in variants(n.diagram, "arch"):
            cov |= set(xlib.DPS) if dps == "*" else set(dps.split())
        _COVERED[n.id] = cov or set(xlib.DPS)
    return _COVERED[n.id]


def stage_html(n, children):
    lvl = f'<p class="lvl"><i class="lv lv-{n.level}"></i>{xlib.LEVEL_NAME.get(n.level, "")}</p>'
    if getattr(n, "stage_html", None):
        return (f'<section class="node" data-node="{n.id}" hidden><div class="node-head"><div>{lvl}'
                f'<h2>{getattr(n, "stage_title", None) or n.title}</h2></div></div>{n.stage_html}</section>')
    arch = variants(n.diagram, "arch")
    lay = variants(n.layout, "layout")
    tabs = ""
    if arch and lay:
        tabs = ('<div class="tabs" role="tablist"><button type="button" role="tab" data-view="arch">Architecture</button>'
                '<button type="button" role="tab" data-view="layout">Layout</button></div>')
    views = ""
    if arch:
        body = "".join(f'<div class="variant" data-dp="{dps}"><div class="canvas">{h}</div></div>' for dps, h in arch)
        body += missing_notice(n, arch, "diagram")
        hint = '<p class="hint">Blocks with a copper outline on hover open the next level down. The breadcrumb, the Out button and Esc go back up.</p>' if children else ""
        views += f'<div class="view" data-view="arch">{body}{hint}{n.stage_extra}</div>'
    if lay:
        body = "".join(f'<div class="variant" data-dp="{dps}">{h}</div>' for dps, h in lay)
        body += missing_notice(n, lay, "layout")
        views += f'<div class="view" data-view="layout">{body}</div>'
    if not arch and not lay:
        views = f'<div class="view" data-view="arch">{n.stage_extra}</div>'
    inside = ""
    if children:
        def chip(c):
            cov = covered_dps(c)
            dps = f' data-dps="{" ".join(d for d in xlib.DPS if d in cov)}"' if len(cov) < len(xlib.DPS) else ""
            if c.id in LIBRARY_ONLY:
                return (f'<li{dps} class="lib"><button type="button" data-go="{c.id}" '
                        f'data-tip="In the cell library; not used in the placed blocks of the codec.">{c.crumb}</button></li>')
            return f'<li{dps}><button type="button" data-go="{c.id}">{c.crumb}</button></li>'
        items = "".join(chip(c) for c in children)
        note = ('<p class="hint lib-note">A dashed entry is in the cell library and is not used in the placed blocks of the codec.</p>'
                if any(c.id in LIBRARY_ONLY for c in children) else "")
        inside = f'<div class="inside"><h3>Inside this block</h3><ul>{items}</ul>{note}</div>'
    return (f'<section class="node" data-node="{n.id}" hidden><div class="node-head"><div>{lvl}<h2>{n.title}</h2></div>{tabs}</div>'
            f'{views}{inside}</section>')


def pane_html(n):
    parts = [f'<h3>{n.title}</h3>']
    if n.lede:
        parts.append(f'<p class="lede">{n.lede}</p>')
    if n.facts:
        rows = ""
        for row in n.facts:
            label, path = row[0], row[1]
            note = f"<small>{row[2]}</small>" if len(row) > 2 and row[2] else ""
            rows += f'<tr><th>{label}</th><td><span data-fill="{path}"></span>{note}</td></tr>'
        cap = "For <span data-dpname></span>" + (" at <span data-vname></span>" if n.v_dependent else "")
        parts.append(f'<div class="facts"><table><caption>{cap}</caption>{rows}</table></div>')
    first = True
    for head, body in (("In plain words", n.plain), ("Mathematics", n.math), ("Logic", n.logic), ("Circuit", n.circuit),
                       ("Measured or modelled", n.notes)):
        if not body:
            continue
        parts.append(f'<details{" open" if first else ""}><summary>{head}</summary><div class="body">{body}</div></details>')
        first = False
    if n.mono:
        monos = n.mono if isinstance(n.mono, list) else [(n.mono, None)]
        monos = [(i, MONO_HEADS.get(i, lab)) for i, lab in monos]  # link text is the monograph's own heading
        links = " · ".join(f'<a href="index.html#{i}" data-mono="{i}">{lab or "Read this in the monograph"}</a>' for i, lab in monos)
        parts.append(f'<p class="more">{links}</p>')
    return f'<div class="pane" data-node="{n.id}" hidden>{"".join(parts)}</div>'


def _mono_heads():
    """Heading text of every monograph section, so explorer links carry the outline's names."""
    import html as _h
    import re as _re
    from pathlib import Path as _P
    out = {}
    for f in sorted((_P(__file__).resolve().parent.parent / "chapters").glob("*.html")):
        for m in _re.finditer(r'<h([2-4])[^>]*\bid="([^"]+)"[^>]*>(.*?)</h\1>', f.read_text(), _re.S):
            out[m.group(2)] = _h.unescape(_re.sub(r"<[^>]+>", "", m.group(3))).replace("\xa0", " ").strip()
    return out


MONO_HEADS = _mono_heads()


def build(DIST, diagrams, ctx, out_name="explorer.html", write_anchors=True):
    warn, expand_math = ctx["warn"], ctx["expand_math"]
    nodes, ann, facts, alias = load_content(warn)
    by_id = {}
    for n in nodes:
        if n.id in by_id:
            warn(f"explorer: duplicate node id '{n.id}'")
        by_id[n.id] = n
        if not hasattr(n, "missing"):
            n.missing = {}
    kids = {}
    for n in nodes:
        if n.parent:
            if n.parent not in by_id:
                warn(f"explorer: node '{n.id}' has unknown parent '{n.parent}'")
            kids.setdefault(n.parent, []).append(n)
    stage = "".join(stage_html(n, kids.get(n.id, [])) for n in nodes)
    panes = "".join(pane_html(n) for n in nodes)
    body = expand_math(stage + '\n<!--SPLIT-->\n' + panes)
    stage, panes = body.split('\n<!--SPLIT-->\n')
    site = json.loads((SRC / "site.json").read_text())
    X = {
        "title": site["explorer_title"],
        "dps": {k: {"name": v["name"]} for k, v in xlib.DPS.items()},
        "voltages": xlib.VOLTS, "vnames": xlib.VNAMES, "default_dp": "nc1", "default_v": "070",
        "nodes": {n.id: {"crumb": n.crumb, "parent": n.parent, "has_arch": bool(n.diagram) or bool(getattr(n, "stage_html", None)) or not n.layout,
                         "has_layout": bool(n.layout), "dp_dependent": n.dp_dependent, "v_dependent": n.v_dependent} for n in nodes},
        "alias": alias, "ann": ann, "facts": facts,
    }
    dp_btns = "".join(f'<button type="button" data-dp="{k}"><i class="b-{v["color"]}"></i>{v["name"]}</button>' for k, v in xlib.DPS.items())
    v_btns = "".join(f'<button type="button" data-v="{k}">{xlib.VNAMES[k]}</button>' for k in xlib.VOLTS)
    css = "\n".join((SRC / f).read_text() for f in ("tokens.css", "figures.css", "explorer.css"))
    js = (SRC / "explorer.js").read_text() + "\n" + (SRC / "explorer_home.js").read_text()
    data = json.dumps(X, separators=(",", ":")).replace("</", "<\\/")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(site["explorer_title"])}</title>
{FONTS}
<style>
{css}
</style>
</head>
<body>
{diagram.MARKERS}
<header class="xbar">
<div class="xb-title"><h1><a href="#" data-go="home">{html.escape(site["explorer_title"])}</a></h1><span class="flag">Draft · not yet reviewed by a human</span></div>
<div class="xb-ctl">
<fieldset class="seg" id="ctl-dp"><legend>Design point</legend><div class="opts">{dp_btns}</div></fieldset>
<fieldset class="seg" id="ctl-v"><legend>Supply voltage</legend><div class="opts">{v_btns}</div></fieldset>
<fieldset class="seg" id="ctl-ann"><legend>Annotate blocks with</legend><div class="opts">
<button type="button" data-ann="area">Area %</button><button type="button" data-ann="power">Power %</button><button type="button" data-ann="lat">Latency</button><button type="button" data-ann="none">Off</button></div></fieldset>
</div>
</header>
<nav class="crumbs" id="crumbs" aria-label="Where you are"></nav>
<main class="xmain">
<div class="stage">{stage}</div>
<aside class="panel" aria-label="Explanation">{panes}</aside>
</main>
<div id="tip" role="status" aria-live="polite"></div>
<script type="application/json" id="x-data">{data}</script>
<script>
{js}
</script>
</body>
</html>
"""
    DIST.mkdir(exist_ok=True)
    import os
    tmp = DIST / f".{out_name}.{os.getpid()}"
    tmp.write_text(page)
    tmp.replace(DIST / out_name)
    anchors = {n.id: {"title": n.title} for n in nodes}
    for a, t in alias.items():
        anchors[a] = {"title": by_id[t].title if t in by_id else a}
    if write_anchors:
        tmp = HERE / f".anchors.{os.getpid()}"
        tmp.write_text(json.dumps(anchors, indent=1, sort_keys=True))
        tmp.replace(HERE / "anchors.json")
    print(f"{out_name} {len(page) / 1024:.0f} KB, {len(nodes)} nodes")
    return anchors
