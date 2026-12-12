// =============================================================================
// trit5_unpack_lut.sv
// Combinational 5-trit/byte base-3 ROM unpacker (256 x 10b).
// Encoding per trit (2-bit signed): 2'b00 = 0, 2'b01 = +1, 2'b11 = -1.
// Synthesizes to ~32 LUT6s per byte on Xilinx 7-Series (XC7Z020).
// =============================================================================
`timescale 1ns/1ps

module trit5_unpack_lut #(
    parameter string MEM_DIR = "zybo_v3_export/mem"
) (
    input  logic [7:0]        packed_byte,
    output logic signed [1:0] trits [0:4]
);
    // Pure 256 x 10-bit LUT ROM (zero /3 dividers, zero CARRY4!)
    logic [9:0] lut [0:255];
    initial begin
        $readmemh($sformatf("%s/lut_trit5_256x10b.mem", MEM_DIR), lut);
    end

    logic [9:0] word;
    assign word     = lut[packed_byte];
    assign trits[0] = $signed(word[1:0]);
    assign trits[1] = $signed(word[3:2]);
    assign trits[2] = $signed(word[5:4]);
    assign trits[3] = $signed(word[7:6]);
    assign trits[4] = $signed(word[9:8]);
endmodule
