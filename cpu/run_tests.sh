#!/bin/bash
cd "$(dirname "$0")"
C=../ls-llm/export/conformance
nvc --std=2008 -a ALU.vhd ClockEnableSelector.vhd InputChain.vhd InstructionRegister.vhd RegisterFile.vhd Requantiser.vhd ResultFlags.vhd MACUnit.vhd DisplayDriver.vhd ProgramCounter.vhd ProgramMemory.vhd Decoder.vhd PointerUnit.vhd DataMemory.vhd Normaliser.vhd RandomUnit.vhd ByteFifo.vhd UartTransmitter.vhd UartReceiver.vhd CycleCounter.vhd ControlFSM.vhd LSCore.vhd tb_L1.vhd || exit 1
check() {
    nvc --std=2008 -e -gtestName=$1 -gprogramFile=$2 -gdataFile=$3 -gexpectedCycles=$4 -gexpectedOut=$5 -gexpectedSent=$6 -greceiveBytes=$7 -gcheckOut=$8 -gmaxClocks=$9 tb_L1 -r --ieee-warnings=off 2>&1 | grep -E "PASS|FAIL|rror"
}
while read n cyc out sent rx; do
    check $n $C/$n/program.hex $C/$n/data.hex $cyc $((16#$out)) $sent $rx true 2000000
done <<'LIST'
pointers 52 5C - -
store_load 96 E0 - -
mac_stream 76 A3 - -
macl 352 17 - -
lut 48 0D - -
nrm_rqv 84 A6 - -
tx 40 CB 418ACB45 -
rx_echo 28 46 1246 1234
rnd 52 F3 83316E2F -
matrix_row_loop 236 5E - -
LIST
if [ "$1" = "model" ]; then
    check model_prompt program.hex data.hex 10525550 0 800480328043812483618002FF 80018035807E8337800C833280198341801B8005801880698039822F832E8055804381078341833F8018FF false 20000000
fi
