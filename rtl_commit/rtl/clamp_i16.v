// =============================================================================
// clamp_i16.v : Combinational signed 33-bit -> signed 16-bit saturation
// Latency     : 0 clock cycles (combinational)
// =============================================================================
module clamp_i16 (
    input  wire signed [32:0] x,
    output reg  signed [15:0] y
);
    always @(*) begin
        if (x < -33'sd32768)
            y = -16'sd32768;
        else if (x > 33'sd32767)
            y = 16'sd32767;
        else
            y = x[15:0];
    end
endmodule
