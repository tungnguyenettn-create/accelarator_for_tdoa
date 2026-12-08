// =============================================================================
// clamp_i32.v : Combinational signed 48-bit -> signed 32-bit saturation
// Latency     : 0 clock cycles (combinational)
// =============================================================================
module clamp_i32 (
    input  wire signed [47:0] x,
    output reg  signed [31:0] y
);
    always @(*) begin
        if (x < -48'sd2147483648)
            y = -32'sd2147483648;
        else if (x > 48'sd2147483647)
            y = 32'sd2147483647;
        else
            y = x[31:0];
    end
endmodule
