<p align="center">
  <img src="assets/ls-logo.svg" alt="LS Architecture" width="100%">
</p>

<p align="center">
  An 8-bit CPU of our own design that runs a small language model<br>and writes Python, one token at a time, on a Nexys A7-100T.
</p>

<p align="center">
  <sub>CSEN 203L DIGITAL SYSTEMS LAB&nbsp;&nbsp;&nbsp;AUB MEDITERRANEO&nbsp;&nbsp;&nbsp;FALL 2026&nbsp;&nbsp;&nbsp;LOUCAS LOUKA AND STEFANOS BORDEA</sub>
</p>

<br>

## The idea

A neural network spends almost all of its time multiplying two numbers and adding the product to a running total. A classic CPU pays a full fetch and decode for every one of those steps. The LS Architecture pays once. `MAC #n` is fetched and decoded once, then the datapath streams `n` multiply-accumulates at one per clock, so `n` products cost `n + 4` cycles instead of `4n`.

Every instruction we added beyond the base CPU is one piece of a transformer.

| Instruction | What it does | Where the model needs it |
|---|---|---|
| `MAC #n` | stream of `n` products, one per clock | every matrix row |
| `MACL` | stream whose length sits in `LEN` | attention over a context that grows |
| `LUT` | `Rd` becomes `D[256 t + Rd]` | activations and softmax as tables |
| `NRM` | counts the significant bits of `ACC` | finding the scale before a division |
| `RQV` | requantise with a shift taken from a register | division by a power of two chosen at run time |
| `LD2` `ST2` `CPP` | a third pointer `P2` for stores | writing the key and value cache without touching the stream |
| `MVH` | upper 8 bits of a 20-bit pointer | reaching all 512 KB of data |
| `RX` `TX` | bytes from and to the laptop | the prompt in, the generated tokens out |

76% of the model's cycles run on the multiply-accumulate unit of the base CPU, unchanged.

<br>

## The state machine

<p align="center">
  <img src="assets/ls-states.svg" alt="LS control FSM" width="100%">
</p>

An ordinary instruction takes four clocks. `MAC #n` leaves `DECODE` for `STREAM` and stays there for `n` clocks. `RX` with nothing to read, or `TX` with a full queue, waits in `WAITIO`, and the cycle counter does not count those clocks.

<br>

## The system

<p align="center">
  <img src="assets/ls-system.svg" alt="LS system" width="100%">
</p>

Everything the board says comes from the model. The laptop sends the prompt as token ids over USB-UART, the CPU computes every token itself and sends it back, and the laptop prints it as Python.

<br>

## Verified

| Check | Result |
|---|---|
| Ten instruction tests, one per new instruction group | 10 of 10: every cycle count, `OUT` byte and UART byte as predicted |
| The language model on the CPU, 21-token prompt | the same 13 bytes as the reference model, in 10,525,548 cycles |

The model run counts 2 cycles more on the CPU (10,525,550): the fetch and decode of the `RX` that then waits for the next prompt.

<br>

## Get it running

**Simulate**

```bash
./run_tests.sh
./run_tests.sh model
```

The first line runs the ten instruction tests, the second adds the language model (about a minute with nvc).

**Build for the board**

```bash
vivado -mode batch -source build.tcl
```

It creates the project, runs synthesis and implementation, writes `LS_L1.bit`, and saves the utilisation, timing and power reports in `reports/`.

<br>

## On the board

| Control | Does |
|---|---|
| `BTNC` | start, or one step in a step mode |
| `BTNU` | reset |
| `SW12` `SW11` | run mode: run, instruction step, cycle step, 4 Hz |
| `SW10` to `SW8` | display view |
| `SW7` to `SW0` | input byte, and the seed of `RND` |

| Display view | Shows |
|---|---|
| `000` | program counter, state, instruction |
| `001` | `R0` to `R3` |
| `010` | `ACC` and the output byte |
| `011` | stream counter and `P0` |
| `100` | cycle counter |
| `101` | instructions done |
| `110` | product and flags |
| `111` | `LEN` and `P1` |

<br>

## Inside the folder

```
LSCore.vhd            the CPU: every unit wired together
ControlFSM.vhd        the 10-state control
Decoder.vhd           instruction fields and one flag per instruction
ProgramMemory.vhd     4,096 words in block RAM, read one clock ahead
ProgramCounter.vhd    the next address is what the block RAM reads
DataMemory.vhd        512 KB in block RAM, port A reads and writes, port B reads
PointerUnit.vhd       P0, P1 and P2 of 20 bits, and LEN
MACUnit.vhd           8 x 8 multiply, 24-bit accumulator, the stream pipeline
Requantiser.vhd       24 bits back to 8, with ReLU
Normaliser.vhd        significant bits of ACC
RandomUnit.vhd        32-bit LFSR, eight steps per RND
UartReceiver.vhd      115,200 baud in
UartTransmitter.vhd   115,200 baud out
ByteFifo.vhd          16-byte queue, one for each direction
ALU.vhd  RegisterFile.vhd  ResultFlags.vhd  InstructionRegister.vhd  CycleCounter.vhd
InputChain.vhd  ClockEnableSelector.vhd  DisplayDriver.vhd  TopLevel.vhd
tb_L1.vhd             runs a program, feeds the UART, checks cycles and bytes
Constraints.xdc       Nexys A7-100T pins, USB-UART on C4 and D4
program.hex data.hex  the model, as the memories start
```

<br>

<p align="center"><sub>Designed and verified for the Digilent Nexys A7-100T.</sub></p>
