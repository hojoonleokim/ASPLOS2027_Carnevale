// Field widths of the 128-bit counters. Streamed: {1, SM, sub-partition, counter}; indexed: {0, site, sequence, element}.
package pkg_carnevale;
  localparam int SM_ID_W       = 10;
  localparam int ENGINE_W      = 2;
  localparam int STREAM_CTR_W  = 115;
  localparam int SITE_W        = 16;
  localparam int SEQ_W         = 64;
  localparam int ELEM_W        = 47;   // a larger element raises the range fault
endpackage
