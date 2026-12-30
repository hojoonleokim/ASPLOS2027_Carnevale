# Synthesis of one RTL unit with Design Compiler. Called by run_dc.sh.
foreach v {DESIGN RTL_FILES PARAMS LIBS DONT_USE CLOCK_PS TRANSITION_PS LOAD_FF AREA_RECOVERY DC_CORES} { set $v $::env($v) }

set target_library $LIBS
set synthetic_library dw_foundation.sldb
set link_library [concat "*" $LIBS $synthetic_library]
set_app_var alib_library_analysis_path ..
set_host_options -max_cores $DC_CORES
define_design_lib WORK -path WORK

analyze -format sverilog $RTL_FILES
if {$PARAMS eq ""} { elaborate $DESIGN } else { elaborate $DESIGN -parameters $PARAMS }
if {[get_object_name [current_design]] ne $DESIGN} { rename_design [current_design] $DESIGN }
current_design $DESIGN
link
foreach pattern $DONT_USE { set_dont_use [get_lib_cells $pattern] }

# time unit (ps) and capacitance unit (fF) of the library
foreach_in_collection lib [get_libs *] {
  if {[lsearch {gtech standard.sldb dw_foundation.sldb} [get_object_name $lib]] < 0} {
    set ps [expr {[get_attribute $lib time_scale] * ([get_attribute $lib time_unit_name] eq "ps" ? 1.0 : 1000.0)}]
    set ff [get_attribute $lib capacitive_load_units]
  }
}

set_wire_load_mode top
set high_fanout_net_threshold 2000
set clock [expr {$CLOCK_PS / $ps}]
create_clock -name clk -period $clock [get_ports clk]
set_clock_uncertainty [expr {0.06 * $clock}] [get_clocks clk]
set_clock_transition [expr {0.04 * $clock}] [get_clocks clk]
set inputs [remove_from_collection [all_inputs] [get_ports -quiet {clk rst rst_n}]]
set zeroize [get_ports -quiet zeroize]
set_input_transition [expr {$TRANSITION_PS / $ps}] $inputs
set_input_delay [expr {0.15 * $clock}] -clock clk $inputs
if {[sizeof_collection $zeroize] > 0} { set_input_delay [expr {0.35 * $clock}] -clock clk $zeroize }
set_output_delay [expr {0.04 * $clock}] -clock clk [all_outputs]
set_load [expr {$LOAD_FF / $ff}] [all_outputs]
set_max_fanout 24 [current_design]
set resets [get_ports -quiet {rst rst_n zeroize}]
if {[sizeof_collection $resets] > 0} {
  set_false_path -from $resets
  set_ideal_network $resets
}

if {![string match pini_* $DESIGN]} {
  foreach pattern {aes_sbox* aes_round* aes_keyexp_step*} {
    set d [get_designs -quiet $pattern]
    if {[sizeof_collection $d] > 0} { set_ungroup $d true }
  }
  compile_ultra -gate_clock -no_autoungroup
} else {
  # masking: no retiming, no merged, removed or inverted registers, no clock gating, no optimization across lanes
  set_dont_retime [current_design] true
  foreach v {compile_enable_register_merging compile_seqmap_enable_output_inversion compile_seqmap_propagate_constants
             compile_seqmap_propagate_high_effort compile_delete_unloaded_sequential_cells} { set_app_var $v false }
  set_register_merging [current_design] false
  set_boundary_optimization [current_design] false
  set lanes [get_cells -quiet -hierarchical {*u_logic_lane* *u_arith_lane*}]
  if {[sizeof_collection $lanes] > 0} { set_ungroup $lanes false }
  compile_ultra -no_autoungroup -no_boundary_optimization -no_seq_output_inversion
  set names {s_cross_r p_loc_r a_loc_r bypass_r w_cross_r p_bypass_r2 res_o x_loc_s1_r y_loc_m_s1_r y_rem_m_s1_r r_pm_s1_r
             m0_pp_ll_r_s2_r m0_pp_cross_s2_r m1_pp_ll_s2_r m1_pp_cross_s2_r m0_s3_r m1_s3_r m_loc_s1_r m_rem_s1_r rA_loc_s1_r
             shifted_s1_r carry_s2_r sh_signed_s2_r carry_sh_s3_r sh_signed_s3_r}
  set stages [get_cells -hierarchical -regexp ".*([join $names |])_reg.*" -filter "is_sequential==true"]
  set_size_only $stages true
  set_dont_retime $stages true
}
if {$AREA_RECOVERY} {
  set_max_area 0
  optimize_netlist -area
}

redirect area.rpt { report_area -hierarchy }
redirect timing.rpt { report_timing -max_paths 12 -nworst 4 }
redirect qor.rpt { report_qor }
change_names -rules verilog -hierarchy
write -format verilog -hierarchy -output netlist.v
set f [open slack_ps.txt w]
puts $f [expr {$ps * [get_attribute [get_timing_paths -max_paths 1] slack]}]
close $f
exit
