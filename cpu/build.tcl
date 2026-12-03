set here [file normalize [file dirname [info script]]]
source $here/create_project.tcl
launch_runs synth_1 -jobs 4
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
file mkdir $here/reports
report_utilization -file $here/reports/utilization.txt
report_timing_summary -file $here/reports/timing.txt
report_power -file $here/reports/power.txt
file copy -force [get_property DIRECTORY [get_runs impl_1]]/TopLevel.bit $here/LS_L1.bit
