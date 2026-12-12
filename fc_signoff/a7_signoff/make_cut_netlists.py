import re, sys, time

def parse_and_cut(in_v, out_v):
    t0 = time.time()
    with open(in_v) as f:
        txt = f.read()

    # Find module header: module pc_hbm3e_ctrl_rev2 ( ... );
    m_hdr = re.search(r'(module\s+pc_hbm3e_ctrl_rev2\s*\()(.*?)(\)\s*;)', txt, re.S)
    assert m_hdr, "module header not found"

    # Parse all DFFHQN* and ICGx* instances
    # Pattern matches: CELLTYPE inst_name ( .PIN(net), ... );
    inst_re = re.compile(
        r'(?P<type>(?:DFFHQN|DFFLQN|ICG)\w*)\s+(?P<inst>\\\S+|\S+)\s*\((?P<pins>[^;]*?)\)\s*;',
        re.S
    )
    pin_re = re.compile(r'\.(\w+)\s*\(\s*([^)]*?)\s*\)')

    def clean_inst(name):
        s = name.strip()
        if s.startswith('\\'):
            s = s[1:]
        return re.sub(r'[^A-Za-z0-9_]', '_', s)

    extra_ports = []
    extra_decls = []
    ff_cnt = 0
    icg_cnt = 0
    inst_names = []

    def repl(m):
        nonlocal ff_cnt, icg_cnt
        ctype = m.group('type')
        cname = clean_inst(m.group('inst'))
        pins = {k: (v.strip() + ' ' if v.strip().startswith('\\') else v.strip()) for k, v in pin_re.findall(m.group('pins'))}
        inst_names.append((ctype[:3], cname))
        lines = []
        if ctype.startswith('DFF'):
            ff_cnt += 1
            p_qn = f"KP_FF_{cname}_QN"
            p_d  = f"KP_FF_{cname}_D"
            p_c  = f"KP_FF_{cname}_CLK"
            extra_ports.extend([p_qn, p_d, p_c])
            extra_decls.append(f"  input {p_qn};")
            extra_decls.append(f"  output {p_d};")
            extra_decls.append(f"  output {p_c};")
            if 'QN' in pins and pins['QN']:
                lines.append(f"  assign {pins['QN']} = {p_qn};")
            lines.append(f"  assign {p_d} = {pins['D']};")
            lines.append(f"  assign {p_c} = {pins['CLK']};")
        elif ctype.startswith('ICG'):
            icg_cnt += 1
            p_g = f"KP_ICG_{cname}_GCLK"
            p_c = f"KP_ICG_{cname}_CLK"
            p_e = f"KP_ICG_{cname}_ENA"
            p_s = f"KP_ICG_{cname}_SE"
            extra_ports.extend([p_g, p_c, p_e, p_s])
            extra_decls.append(f"  input {p_g};")
            extra_decls.append(f"  output {p_c};")
            extra_decls.append(f"  output {p_e};")
            extra_decls.append(f"  output {p_s};")
            if 'GCLK' in pins and pins['GCLK']:
                lines.append(f"  assign {pins['GCLK']} = {p_g};")
            lines.append(f"  assign {p_c} = {pins['CLK']};")
            lines.append(f"  assign {p_e} = {pins['ENA']};")
            lines.append(f"  assign {p_s} = {pins['SE']};")
        return "\n".join(lines)

    body_start = m_hdr.end()
    body_new = inst_re.sub(repl, txt[body_start:])

    new_hdr = (
        txt[:m_hdr.start(2)]
        + m_hdr.group(2)
        + ",\n  "
        + ", ".join(extra_ports)
        + m_hdr.group(3)
        + "\n"
        + "\n".join(extra_decls)
        + "\n"
    )
    with open(out_v, 'w') as f:
        f.write(new_hdr + body_new)
    print(f"{in_v} -> {out_v}: ff={ff_cnt}, icg={icg_cnt}, extra_ports={len(extra_ports)}, dt={time.time()-t0:.2f}s")
    return set(inst_names)

base = "/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2"
outd = "/home/matt/eda/fc_signoff/a7_signoff_rev2/lec"
s1 = parse_and_cut(f"{base}/pc_hbm3e_ctrl_rev2_mapped.v", f"{outd}/mapped_cut.v")
s2 = parse_and_cut(f"{base}/pc_hbm3e_ctrl_rev2_routed.v", f"{outd}/routed_cut.v")
print(f"Exact instance set match: {s1 == s2} (only_mapped={len(s1-s2)}, only_routed={len(s2-s1)})")
