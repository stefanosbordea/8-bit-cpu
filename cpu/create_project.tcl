set here [file normalize [file dirname [info script]]]
create_project LS_L1 $here/vivado_project -part xc7a100tcsg324-1 -force
set design {ALU ClockEnableSelector InputChain InstructionRegister RegisterFile Requantiser ResultFlags MACUnit DisplayDriver ProgramCounter ProgramMemory Decoder PointerUnit DataMemory Normaliser RandomUnit ByteFifo UartTransmitter UartReceiver CycleCounter ControlFSM LSCore TopLevel}
foreach f $design { add_files -norecurse $here/$f.vhd }
set_property file_type {VHDL 2008} [get_files -of_objects [get_filesets sources_1] *.vhd]
add_files -fileset constrs_1 -norecurse $here/Constraints.xdc
add_files -fileset sim_1 -norecurse $here/tb_L1.vhd
set_property file_type {VHDL 2008} [get_files -of_objects [get_filesets sim_1] tb_L1.vhd]
set_property top TopLevel [get_filesets sources_1]
set_property generic "programFile=\"$here/program.hex\" dataFile=\"$here/data.hex\"" [get_filesets sources_1]
set_property top tb_L1 [get_filesets sim_1]
