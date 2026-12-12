#!/usr/bin/env bash
# Ready-to-run one-command Monograph A7 Open-Source Signoff wrapper for pc_hbm3e_ctrl_rev2
# Usage: bash /home/matt/compression/fc_signoff/a7_signoff/run_a7_on_rev2.sh
set -euo pipefail

WIN_DIR="/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2"
LEG_DIR="/home/matt/eda/fc_signoff/a7_signoff/inputs/pc_hbm3e_ctrl_rev2"
SCRIPTS="/home/matt/eda/fc_signoff/a7_signoff/scripts"

echo "=== Checking pc_hbm3e_ctrl_rev2 artifacts on windows-wsl ==="
ssh windows-wsl <<EOF
ls -lh "$WIN_DIR"/pc_hbm3e_ctrl_rev2_routed.v "$WIN_DIR"/pc_hbm3e_ctrl_rev2.spef "$WIN_DIR"/pc_hbm3e_ctrl_rev2.def
EOF

echo "=== Staging pc_hbm3e_ctrl_rev2 to legion-wsl ==="
STAGE=/tmp/rev2_stage.tgz
ssh windows-wsl <<EOF | tr -d '\r' | awk '/^===END_B64===/{f=0} f{print} /^===BEGIN_B64===/{f=1}' | base64 -d > "$STAGE"
echo "===BEGIN_B64==="
tar -cf - -C "$WIN_DIR" pc_hbm3e_ctrl_rev2_routed.v pc_hbm3e_ctrl_rev2.spef pc_hbm3e_ctrl_rev2.def pc_hbm3e_ctrl_rev2.lef pc_hbm3e_ctrl_rev2.drc | gzip -1 | base64
echo "===END_B64==="
EOF
{
  echo "set -euo pipefail"
  echo "mkdir -p '$LEG_DIR'"
  echo "base64 -d <<'B64EOF' | tar -xzf - -C '$LEG_DIR'"
  base64 "$STAGE"
  echo "B64EOF"
} | ssh legion-wsl

echo "=== Running Pillar 1 (Yosys 0.33 Formal LEC) + Pillar 2 (4-Corner SS OpenSTA) on pc_hbm3e_ctrl_rev2 ==="
ssh legion-wsl <<EOF
set -euo pipefail
python3 "$SCRIPTS/pillar1_lec.py" --resume --extra "pc_hbm3e_ctrl_rev2:pc_hbm3e_ctrl_rev2:$LEG_DIR/pc_hbm3e_ctrl_rev2_rtl.v:$LEG_DIR/pc_hbm3e_ctrl_rev2_routed.v"
python3 "$SCRIPTS/pillar2_ss_sta.py" --extra "pc_hbm3e_ctrl_rev2:pc_hbm3e_ctrl_rev2:$LEG_DIR/pc_hbm3e_ctrl_rev2_routed.v:$LEG_DIR/pc_hbm3e_ctrl_rev2.spef:clk:100.0"
EOF
echo "=== pc_hbm3e_ctrl_rev2 A7 signoff complete! ==="
