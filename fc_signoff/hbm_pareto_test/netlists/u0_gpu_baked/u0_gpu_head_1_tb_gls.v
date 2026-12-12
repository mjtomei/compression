`timescale 1ps/1ps
module tb;
  reg clk=0; reg [287:0] x_in=0; wire [311:0] y_out; integer errs=0;
  u0_gpu_head_1 dut(.clk(clk),.x_in(x_in),.y_out(y_out));
  task step; begin #1000; clk=1; #1000; clk=0; end endtask
  initial begin
    x_in = 288'h0; step;
    x_in = 288'hffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff; step;
    x_in = 288'ha00140028005000a00140028005000a00140028005000a00140028005000a00140028005; step;
    x_in = 288'h400080000140000140000a08080000000000000038140208000000000030000e00018000; step;
    if (y_out !== 312'h0) begin $display("ERR %0d", 0); errs=errs+1; end
    x_in = 288'h30188000c0020000000005400e00001000690034e00048000000018000000005028; step;
    if (y_out !== 312'h7df38aca48208328208208208208208208208208208208208209f28208209208208208202a0820) begin $display("ERR %0d", 1); errs=errs+1; end
    x_in = 288'h1ed0051c1000a00000000028203000000005000001c860000001800060061c0070140000; step;
    if (y_out !== 312'h1caf3ef79e36d3ee76d39e76df8e79e79e7ef00f7be78db7db7e78df7db8ef4db9d37e79074d34) begin $display("ERR %0d", 2); errs=errs+1; end
    x_in = 288'h15000901c000000030006003001143140c00028800022030000000040000005002800010; step;
    if (y_out !== 312'hf8103eef8e3cdfdefbe3bebaeb8e7ff3cfbff7df7ef7eebcf3cf3ee79e79efaefae79e7703df38) begin $display("ERR %0d", 3); errs=errs+1; end
    x_in = 288'h180c00040006184006a0000742801d0808000000030c0200000008d58001000400040000; step;
    if (y_out !== 312'h8507f07cefcf00ebcebbefbfbff81ef7efdfc0f3be38ebcefbf3eef8e39ef9f3aef8e3c0fbeb9) begin $display("ERR %0d", 4); errs=errs+1; end
    x_in = 288'h6028000a280001c22030004280000020030000c8400000a070190001d80100020e0200; step;
    if (y_out !== 312'hc7042f3edb7d7ddb6d35d76d7bd75f38dfae37fbbdf9ebceb903ddb8e39dfae7ce38df9fbbef7) begin $display("ERR %0d", 5); errs=errs+1; end
    x_in = 288'ha000010000000000280000000400000801a8000000000000000000940a0000002a028; step;
    if (y_out !== 312'h2c81c403ef38fffeb7ebcd3aebcef9f3ef7aefdef9e78ebbe7cf7fe79ebdff9ebbebcebfffbefc) begin $display("ERR %0d", 6); errs=errs+1; end
    x_in = 288'h7a20004100e000000c0000000a000200241c71a00201c2180085019000c0014001a0c8; step;
    if (y_out !== 312'h147042ebaf39dbdd38cf3d73d80e39efbf7df7be39df9e3ae3be3fe38e7c039e3aeb9e7e0fdeb8) begin $display("ERR %0d", 7); errs=errs+1; end
    x_in = 288'h28031000000140400000000000000001000040400000007e22018000000000c00003000; step;
    if (y_out !== 312'h1840c2ffbef6ebdf35e37db8d7edb8f7ae3be78e3ef3cf7eeba03de38e76efdfb9e37df903efba) begin $display("ERR %0d", 8); errs=errs+1; end
    x_in = 288'h148a00000000e02000e10000000003000000000a30146000000000000a00018213000010; step;
    if (y_out !== 312'h10510403eefdfbdf7cf39ebce80efcf3cf3be7cf3ef3cf3ff7df7eeb9e7cfbbf7ce79ebe0bbf3a) begin $display("ERR %0d", 9); errs=errs+1; end
    x_in = 288'h1c002800000840000000203f000000400018000000e30000000080000d581c80050c0; step;
    if (y_out !== 312'h209ffe100df8df8e77e33df4d7adb9db2cf4df1dfcf7bdfadf803dcf6df5eb7df2c75cba0f7df3) begin $display("ERR %0d", 10); errs=errs+1; end
    x_in = 288'h804632080540000e38000000002e0701800600000000000000002a040040e00e00800020; step;
    if (y_out !== 312'h1010c00fef7de7fe79ebaebcebfefce38e3bfbdf40fc003fefcf7cefbf7dffdefdf7cf3f07ffba) begin $display("ERR %0d", 11); errs=errs+1; end
    x_in = 288'h40004000503800603a400006a28e000840070be0000001808004000008b0018000; step;
    if (y_out !== 312'h83004f3ddf9df9e3aeb7ef8ebae38fbbef9e78efeefcf3df3df41e38e3afbaeb7e78e390b9e34) begin $display("ERR %0d", 12); errs=errs+1; end
    x_in = 288'h187006001000e00019c00000000180000040018042000020400c00002056180008010; step;
    if (y_out !== 312'h1880810bbe38e81f39dfaeb8e7befee7aebdf00f3cef9efdefbe38dfbebcff5e7adfaebd0b7e38) begin $display("ERR %0d", 13); errs=errs+1; end
    x_in = 288'h4000300000020180002001a83220260240000000001000800000000300086100061c0800; step;
    if (y_out !== 312'h1060c103cefae81eb7ef8df7efcefee73cf1d72d7cf38e36d79fbedb4db7f37e36d78d7b079e38) begin $display("ERR %0d", 14); errs=errs+1; end
    x_in = 288'h28038180038e00000000810010000000020000000010004000800019000010b40; step;
    if (y_out !== 312'h30d18203eeb6e82e75db4cb4dfeef6f3efbcf3be77d75db6d39ebff36e7cf78e79f3ae7a179e3a) begin $display("ERR %0d", 15); errs=errs+1; end
    x_in = 288'hc000000000000016000002002e0820000c0007000010128000010218000600600000400; step;
    if (y_out !== 312'h105100f3ef78e42e3ae79ef6ebce3edfce7effe07efbbdfbdb8efce39e39f39efbdb8e7b07be77) begin $display("ERR %0d", 16); errs=errs+1; end
    x_in = 288'h4000070000002180000000004c04010690000000000000200c0040900140000000400000; step;
    if (y_out !== 312'h1440c3f7befae01ef9e77ef6e39dfaf3bebdef7e3df3bef9e7de7ce7befce3cefaebbefa1bbefa) begin $display("ERR %0d", 17); errs=errs+1; end
    x_in = 288'h284030000006080008000c0000180001038000000202000028080000000080000000; step;
    if (y_out !== 312'h84f7feb9e75e40e37ebbe39e37df8efdfbcf3be7af39dfaebcf41ef9e77f37e36efae7aff8e79) begin $display("ERR %0d", 18); errs=errs+1; end
    x_in = 288'h19ed90800000002087000800087000008000204000000030000000000400001003018680; step;
    if (y_out !== 312'h1c704003ef39f7ff78df7df7dbee7ffbef7cefdefdf3cfbdfc1040efdf40f3df7cefef3effff7c) begin $display("ERR %0d", 19); errs=errs+1; end
    x_in = 288'h400c01c0000038000000c80a000000000180c0400000010003000000006006010000000; step;
    if (y_out !== 312'hc414403ff3bec0f7dfbbf3af3af3df7df3d03bf7bf3df3bf3df7df3df3d07bf7cf3cf7e07defc) begin $display("ERR %0d", 20); errs=errs+1; end
    x_in = 288'h43b1400000830c04384000000000000040201380000000001c4015000144610168005; step;
    if (y_out !== 312'h1850c103dfbdf43ffbf7ff3ef7af7cf7debd000fbefbdf7cefcfbcf3ef7dfbdf7ef7df7e0c1f7d) begin $display("ERR %0d", 21); errs=errs+1; end
    x_in = 288'h80000008000000002001820000000000040000001000000005c0000000100000041002; step;
    if (y_out !== 312'h1450400bce39e3bdf5cf5df5cfcdfae7defbf39e3ef3cf3cf3cf3ad79e00fbbebadb7dfd0bbe37) begin $display("ERR %0d", 22); errs=errs+1; end
    x_in = 288'h2801083f000a0000003c0300000000070c6298606000e38000000000044200100000a18; step;
    if (y_out !== 312'h10ffefcebcefdf3cefbe7be7befaf0303be78f3be79e3ae36e7fdb9df9f78e7adf6dfafbce3a) begin $display("ERR %0d", 23); errs=errs+1; end
    x_in = 288'hc0a20408000005002000078000100001000000001c00000a00805000000000e00000004; step;
    if (y_out !== 312'hf01fbaf3bef8c39d76d75d37dbad7ad76dfae76e79db6cf7db5f3ccf3cf6d75db5d34d78f76df4) begin $display("ERR %0d", 24); errs=errs+1; end
    x_in = 288'h68000002000000e1063800000040002801f007000000000a00b40100bc8042041000000; step;
    if (y_out !== 312'hfc303ff80fbbe81f7ef3df7efbff80f7a00207df7cefaefbef9f3cf3cefaf7befbf7cebc03defc) begin $display("ERR %0d", 25); errs=errs+1; end
    x_in = 288'h600000006000006008158000038a09000038000008000000028002018000000c050c0000; step;
    if (y_out !== 312'h187102fb6c74efde78e77e39db4e39f7ad78db9e36df8e7bdfd0c0d75d3cdf5ef9cf6dbcf79db9) begin $display("ERR %0d", 26); errs=errs+1; end
    x_in = 288'h28007e3c02808002c0000001001006000001050000071402000000c00000001c0000007; step;
    if (y_out !== 312'h82f7effcefadfad38d35db7d7fe3def8e3ceb9e7ef7cfbdf3bffce38ebff7eebaebaebd0bdf36) begin $display("ERR %0d", 27); errs=errs+1; end
    x_in = 288'h2000008000000390040000ea0000001c000f000000000040030000042000000000000000; step;
    if (y_out !== 312'h1c71c7000f38e41ebae78e7aefcfbbeb8e7df38eb9e37df8db8f7bef6df8f77eb8eb8dfb079e78) begin $display("ERR %0d", 28); errs=errs+1; end
    x_in = 288'h0; step;
    if (y_out !== 312'h41ffdfbdfbbefeebaf38efae80f3cefbebaebbefeffdebbebd000f3aefbefbf39efcf3cffaf39) begin $display("ERR %0d", 29); errs=errs+1; end
    x_in = 288'h0; step;
    if (y_out !== 312'h2cd14613ce35e41e74d76df2c7ad7befceff03ddf5d34db7d39fc1e37e3c079d76df8dba177d75) begin $display("ERR %0d", 30); errs=errs+1; end
    x_in = 288'h0; step;
    if (y_out !== 312'h105ffbefdf7befff3cebde7bf3cf39f7f07df7bebcebcebaebb03ef3af3defcebdf3cebcf3defe) begin $display("ERR %0d", 31); errs=errs+1; end
    x_in = 288'h0; step;
    $display("IVERILOG_ERRS=%0d", errs); $finish;
  end
endmodule
