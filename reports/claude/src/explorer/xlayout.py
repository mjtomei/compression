# -*- coding: utf-8 -*-
"""Layout views: chip, bank, tile, lane, super-tiles and macro footprints, drawn from layout_data.json."""
from xlib import LAYOUT, DPS, layout_svg, provenance, clean_status, long_name, esc


def resolve(t):
    tl = t.lower()
    if tl.startswith("pc_bank"):
        return "bank"
    if "lane_tile" in tl:
        return "lane"
    if "quad_4lane" in tl or "dual_2lane" in tl:
        return "tile"
    if tl == "bitpar_matvec_48x_tile":
        return "matvec-stack"
    if tl == "bitpar_matvec_12x_tile":
        return "matvec-tile"
    if tl.startswith("wg_w1") or tl.startswith("wg_head"):
        return "ternary-matvec"
    if tl.startswith("blk_exactnorm"):
        return "exactnorm"
    if tl.startswith("blk_nibble_softmax"):
        return "nibble-softmax"
    if tl.startswith("blk_tans"):
        return "entropy-coder"
    if tl.startswith("sram_copy"):
        return "direct-copy"
    if tl.startswith("sram_hfv3") or tl.startswith("sram_rec"):
        return "state-memory"
    if tl.startswith("rom"):
        return "embedding"
    if tl.startswith("pc_hbm3e_ctrl"):
        return "controller"
    if tl.startswith("sram_mtc"):
        return "mtc"
    if tl.startswith("sram_beatbuf"):
        return "beat-buffer"
    if tl.startswith("blk_avfs"):
        return "variation"
    return None


# The placement record predates the blocks now built. Say so under every level drawing.
EARLIER = ('<p class="prov"><b>Drawing</b> The earlier placement of this level: first controller, 6T memory outlines and a replica '
           'placeholder, before the second controller, the compiled 8T memories and the weight-generated matrix-vector macros. '
           'The placement of the blocks now built is not drawn; their sizes are in the status line.</p>')

LEVEL_WORD = {"chip": "top-level die", "bank": "pseudo-channel bank", "tile": "multi-lane tile", "lane": "lane"}


def level_view(lvl):
    def f(dp):
        L = LAYOUT[DPS[dp]["key"]].get(lvl)
        name = DPS[dp]["name"]
        if not L:
            if lvl == "tile":
                return (f'<div class="notin"><strong>{name} has no tile level.</strong> Its eight lanes are placed directly in the bank.</div>')
            return None
        status = clean_status(L.get("status") or L.get("note") or "")
        if not L.get("outline_um"):
            return (f'<div class="notin"><strong>No {LEVEL_WORD[lvl]} layout exists for {name}.</strong> {esc(status)}</div>')
        if not L.get("instances"):
            w, h = L["outline_um"]
            return (f'<div class="notin"><strong>{name}: outline of the earlier floorplan only, {w:g} × {h:g} µm.</strong> '
                    f'No placement exists for this level. {esc(status)}</div>')
        svg = layout_svg(L, resolve, f"{name} {LEVEL_WORD[lvl]}, earlier placement, {L['outline_um'][0]:g} by {L['outline_um'][1]:g} micrometres")
        return f'<div class="canvas lay">{svg}</div>{EARLIER}{provenance(L)}'
    return f


def macro_view(types):
    """Layout view for a super-tile that has recorded internal placement."""
    def f(dp):
        macros = LAYOUT[DPS[dp]["key"]]["macros"]
        for t in types:
            m = macros.get(t)
            if m and m.get("instances"):
                svg = layout_svg(m, resolve, f"{long_name(t)} placement")
                return f'<div class="canvas lay">{svg}</div>{provenance(m)}'
        return None
    return f


def footprint_table(dp, types):
    """Footprints and cell counts of leaf macros: the internal placement is not available locally, so no picture."""
    macros = LAYOUT[DPS[dp]["key"]]["macros"]
    rows = []
    has_mem = False
    for t in types:
        matches = [k for k in macros if k == t or (t.endswith("*") and k.startswith(t[:-1]))]
        for k in matches:
            has_mem = has_mem or k.lower().startswith("sram")
            m = macros[k]
            w, h = m["outline_um"]
            cls = (m.get("class") or "").split("(")[0].replace("_", " ").strip()
            cells = m.get("cells_total")
            rows.append(f'<tr><th>{esc(long_name(k))}</th><td class="n">{w:g} × {h:g}</td>'
                        f'<td class="n">{w * h:,.0f}</td><td class="n">{f"{cells:,}" if cells else "–"}</td><td>{esc(cls)}</td></tr>')
    if not rows:
        return None
    return ('<div class="dp-table"><table><thead><tr><th>Macro</th><th class="n">Footprint<small>µm</small></th><th class="n">Area<small>µm²</small></th>'
            '<th class="n">Cells</th><th>Kind</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
            '<p class="prov"><b>Note</b> Leaf macros are placed and routed. Their internal placement is not drawn here: '
            'the explorer shows footprints and cell counts.'
            + (' Memory rows are the 6T outlines of the earlier layout; the lanes now built use compiled 8T macros.' if has_mem else '')
            + '</p>')


def cells_table(dp, t):
    m = LAYOUT[DPS[dp]["key"]]["macros"].get(t)
    if not m or not m.get("cells_by_type"):
        return ""
    rows = "".join(f"<tr><th><code>{esc(k)}</code></th><td class=n>{v:,}</td></tr>" for k, v in m["cells_by_type"].items())
    return (f'<div class="dp-table" style="max-width:26rem"><table><thead><tr><th>Cell type in the routed netlist</th><th class="n">Count</th></tr></thead>'
            f'<tbody>{rows}<tr><th>Total</th><td class="n">{m["cells_total"]:,}</td></tr></tbody></table></div>')
