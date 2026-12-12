`timescale 1ps/1ps
module tb;
  reg clk=0; reg [287:0] x_in=0; wire [311:0] y_out; integer errs=0;
  u0_gpu_head_0 dut(.clk(clk),.x_in(x_in),.y_out(y_out));
  task step; begin #1000; clk=1; #1000; clk=0; end endtask
  initial begin
    x_in = 288'h0; step;
    x_in = 288'hffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff; step;
    x_in = 288'ha00140028005000a00140028005000a00140028005000a00140028005000a00140028005; step;
    x_in = 288'h906000a000004c00074001c0c28000000c02004000e05000140600000010201000000; step;
    if (y_out !== 312'h0) begin $display("ERR %0d", 0); errs=errs+1; end
    x_in = 288'he00800000e00000a001408000000200100070c00010001001c0005800000000002; step;
    if (y_out !== 312'h7dfe40820820824ba0820820820820ae08208209e48208209ebd7282e9f29f2f35cb5f35e6ee6b) begin $display("ERR %0d", 1); errs=errs+1; end
    x_in = 288'h40000000038180bc0000000400000000100020010a00000003e00000018000161; step;
    if (y_out !== 312'h1c8fbeefdef4f7de79e3be38f77ef7e3ce7cdb8e7ed38df9080f82e39e7cf3e002e38f7ef3bfbd) begin $display("ERR %0d", 2); errs=errs+1; end
    x_in = 288'h300000080000070000000010c00000050000000030c00008004000000002001000c2022; step;
    if (y_out !== 312'h83003ebadf8e3effaebbe78f38f39f7cebbe3cf3afb8ef9efc03bf3ef3aefdf010c0fbcf3afbb) begin $display("ERR %0d", 3); errs=errs+1; end
    x_in = 288'he0603f0000000180b0038100000000c001b0001b80600c0002f018000000070000040000; step;
    if (y_out !== 312'h1fbfe78f3fe4103eefdf7df7bffdfbbf3aebbe77f7aeb7fbdefdebbebbe7af7cebbefaff8ebb) begin $display("ERR %0d", 4); errs=errs+1; end
    x_in = 288'h21701d000600000003a20600000000000006000000100038180607000005000005000; step;
    if (y_out !== 312'h44000ebdef9efaebaffcf78f7af3903dfbffbb0c0f0103af83ffef03081fc203dfff08103dfbe) begin $display("ERR %0d", 5); errs=errs+1; end
    x_in = 288'h5001000403000c00600a00000000002002800000000000180a00000e04dc0000000600; step;
    if (y_out !== 312'h82ffeeb8efdf41fbbefbefaebaefbfbdf02f3df7ef80f7effef81f7ef7f0bf0fffbdfbefff043) begin $display("ERR %0d", 6); errs=errs+1; end
    x_in = 288'h18100003400300000000000000003c0001800000400000c10c0dc00000201c2c00058005; step;
    if (y_out !== 312'h8803fe3bdb603ef39e7adf9ef9e78df8db5d3febbe3aebaffdebfe3de7dec1105efcffe0010c0) begin $display("ERR %0d", 7); errs=errs+1; end
    x_in = 288'h30000380000000000000070000020001c0000000207000000080000000000c00100000; step;
    if (y_out !== 312'h103001f7ee7be7d03ce7aefafbbefaeb7dbadc1ebff7ef3effbe7cebff7af3df7c03fe7cfbdffa) begin $display("ERR %0d", 8); errs=errs+1; end
    x_in = 288'he003c0026207140100000000007000085606100000140000000c30000000020000000340; step;
    if (y_out !== 312'hf43001f3debaeb8039e7be7bebaeb9040f7d00007df7cefcffeffbf81081f7defe04313ffbaefc) begin $display("ERR %0d", 9); errs=errs+1; end
    x_in = 288'hc05003004802000006ec6000020000181006a00004000028000000000000000c000c0000; step;
    if (y_out !== 312'h40c3f3ee34e38e76d75eb8e76df5f40f3bf7ef7df3febdefd03de3efc1f80006fc314307cffc) begin $display("ERR %0d", 10); errs=errs+1; end
    x_in = 288'ha1580b8000000800000180000e00007007028000000000; step;
    if (y_out !== 312'hc5fc2001fbcf40f3cefaf3cfbcfbc0bffbef80000fc0f7dffd03df3cf82083002f7efc208007f) begin $display("ERR %0d", 11); errs=errs+1; end
    x_in = 288'h70000000000048000100031800000000000000c80000000000180c0000c00002000028; step;
    if (y_out !== 312'h184efae79eb4fbff36db7dbaef8e76f3ff78eb8dfbefcf3bf40ffcf3ae7eebd0beebcefff40041) begin $display("ERR %0d", 12); errs=errs+1; end
    x_in = 288'h85438186000c0060000000003001800000000000000000000000000722ec20ec0200; step;
    if (y_out !== 312'h105042fbdeb6eb7ef9fb9ef9ebbe3af3bdf8e7cefcebce79ec2ffdfc003fe3bf7c001080f79ebb) begin $display("ERR %0d", 13); errs=errs+1; end
    x_in = 288'h10f0a00000004001010000198000000000000000600004000010000000e38e12c00008; step;
    if (y_out !== 312'h145040efbe7cfc0fb9e38ebae3aefaf80f3df3cfc0f3febefbefc1f3cefe001fc1f3f00008013e) begin $display("ERR %0d", 14); errs=errs+1; end
    x_in = 288'h6028000010080000000802140040180180000028000007024010010a00100600004180; step;
    if (y_out !== 312'hfc1042f7cf7df8007cf3bfbbfbcfbdffff7cf3fefbf3befbfbcf7cebaf7fefeffdfbf03ff7effd) begin $display("ERR %0d", 15); errs=errs+1; end
    x_in = 288'h280050001c1000000e9801a03c000080000000002001860000cc0000000000002140000; step;
    if (y_out !== 312'h1f7de7aeb6e7cf38d74df5d72eb6f7defdec1f01f7ee7eec00c1efde81f8200313f04110103e) begin $display("ERR %0d", 16); errs=errs+1; end
    x_in = 288'h2600500100000001000000200b000c00001000000000030100000000c073c0a00e06; step;
    if (y_out !== 312'hc2f7de39f3aebdef9e7af39e35ebaf3cf7defeefdefcefbfbef44ebef41000082f40fc20bf180) begin $display("ERR %0d", 17); errs=errs+1; end
    x_in = 288'h2080060063800003f000000c00000200000003110028000002068002000018030028028; step;
    if (y_out !== 312'h109000e38e39e3cf7aebdf7bdfadfaf79e36ebef7cebaef9f3aefbe01f80f3ff42f4103df3cff9) begin $display("ERR %0d", 18); errs=errs+1; end
    x_in = 288'h10060000004028000000000140ec00001c0003a00000000e00005c02c3000003c000000; step;
    if (y_out !== 312'h1c6fc2f3ce7aebff79f38df8eb8eb9effe7de7cfbef3eefaffef81ebff80f3effefff0fefffffb) begin $display("ERR %0d", 19); errs=errs+1; end
    x_in = 288'h280000c0000000000000640140000020050040000002000140000200022003000002000; step;
    if (y_out !== 312'h106081fbfe3ae7ef39eb7eb5f38ebaefae3ae00e7ef7aebaf79f81e7cefaf7b0010baebaefdffd) begin $display("ERR %0d", 20); errs=errs+1; end
    x_in = 288'hc00185c05f00003000000038003001140007100000140030c00000005000000c00000000; step;
    if (y_out !== 312'h84083e78e3af39f38ff9ef7e35df5efdffef79efdefff3af40fbce80f41044ffcfbcfc0081fba) begin $display("ERR %0d", 21); errs=errs+1; end
    x_in = 288'h8000180000000002001c0000005100003001010600000000000000019800007000020; step;
    if (y_out !== 312'h105f7eefadbcf3cfbceb9e75eb9e7cf76f36e35f7ae78e78eb9001e7ae7aebcf82080fff03df82) begin $display("ERR %0d", 22); errs=errs+1; end
    x_in = 288'h18000042001900402ac850000080001d4000800000000200000605140000003600000000; step;
    if (y_out !== 312'h104042f7cf3ff010bef3cffcefdf7eefbefbefaefaf7be7be39f41f7ef3cf3ffbf040fc003dfff) begin $display("ERR %0d", 23); errs=errs+1; end
    x_in = 288'he30c800000400300856000386250000001b8000400180000000005000006d00000; step;
    if (y_out !== 312'hc1f3bd76df7efaefbef8d79e35e7703aefbe7bf7cf7ef3bffffbbf7cf00f4103cefce8013c03d) begin $display("ERR %0d", 24); errs=errs+1; end
    x_in = 288'h1000cea0000c00c0038620c000000000000000001804000c06000000010280061c0006; step;
    if (y_out !== 312'hc4000ffcf3bfffffb03cf7bf7aefc03dff9ef9f3eefcfbbf7ef7ef3dfbdefdefcf4100003ffbc) begin $display("ERR %0d", 25); errs=errs+1; end
    x_in = 288'he800205801c0000180e02005007000601000000407002c01007000000080; step;
    if (y_out !== 312'h85f7cef8eb8df8e77f38eb9dfae37f3ff7f000ffcf03f3ffc303cf800bff3c03d0c30fff3ef7b) begin $display("ERR %0d", 26); errs=errs+1; end
    x_in = 288'h9b00001c0942008000600000e000040000004020001c40000c4000018024000003; step;
    if (y_out !== 312'h3ebae39db4ebc033df5db6db6f3708013ffbbf3defbff7ffb07bf7ef81f8203effd07e13cfbc) begin $display("ERR %0d", 27); errs=errs+1; end
    x_in = 288'h4800040004390180000c0a00018020003020c0000000021c000000000007008028028000; step;
    if (y_out !== 312'h83f3ce37e36f7bf3adbce7aef6ef80410fdffff3df7e0380fdf7dfbdfbf07c03cf7cffd17ef79) begin $display("ERR %0d", 28); errs=errs+1; end
    x_in = 288'h0; step;
    if (y_out !== 312'h106000f3aeb8ebafb7ef8ef9ebcef8ff7e39ebb03de7eef8ec1040efef3ae7cebafbdfbcf7afbe) begin $display("ERR %0d", 29); errs=errs+1; end
    x_in = 288'h0; step;
    if (y_out !== 312'h1f7debae74f3df3acfcf39f37e78fbdf7bfb9effefbefa001001f3cf3dfbd07ff3cf811bd07c) begin $display("ERR %0d", 30); errs=errs+1; end
    x_in = 288'h0; step;
    if (y_out !== 312'h43f3ce39df6e38ef6eb8d38df6e76efdebdf7bfc0f3df7cf800fef43044000040003143001ffb) begin $display("ERR %0d", 31); errs=errs+1; end
    x_in = 288'h0; step;
    $display("IVERILOG_ERRS=%0d", errs); $finish;
  end
endmodule
