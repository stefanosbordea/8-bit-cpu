library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity LSCore is
    generic(
        programFile     : string := "program.hex";
        dataFile        : string := "data.hex";
        clocksPerBit    : positive := 868
    );
    port(
        clock               : in std_logic;
        reset               : in std_logic;
        clockEnable         : in std_logic;
        go                  : in std_logic;
        stepByInstruction   : in std_logic;
        inputSwitches       : in std_logic_vector(7 downto 0);
        serialIn            : in std_logic;
        serialOut           : out std_logic;
        outputByte          : out std_logic_vector(7 downto 0);
        cycleCount          : out std_logic_vector(31 downto 0);
        instructionCount    : out std_logic_vector(31 downto 0);
        programCounter      : out std_logic_vector(11 downto 0);
        instructionNow      : out std_logic_vector(15 downto 0);
        stateCode           : out std_logic_vector(3 downto 0);
        registersAll        : out std_logic_vector(31 downto 0);
        accumulator         : out std_logic_vector(23 downto 0);
        product             : out std_logic_vector(15 downto 0);
        pointer0            : out std_logic_vector(19 downto 0);
        pointer1            : out std_logic_vector(19 downto 0);
        pointer2            : out std_logic_vector(19 downto 0);
        lengthNow           : out std_logic_vector(11 downto 0);
        streamCounter       : out std_logic_vector(11 downto 0);
        valid1              : out std_logic;
        valid2              : out std_logic;
        zeroFlag            : out std_logic;
        negativeFlag        : out std_logic;
        stateLeds           : out std_logic_vector(5 downto 0);
        waiting             : out std_logic;
        halted              : out std_logic
    );
end entity LSCore;

architecture Behavioural of LSCore is
    signal pc                   : std_logic_vector(11 downto 0);
    signal pcNext               : std_logic_vector(11 downto 0);
    signal romWord              : std_logic_vector(15 downto 0);
    signal irWord               : std_logic_vector(15 downto 0);

    signal opcode               : std_logic_vector(3 downto 0);
    signal firstSelect          : std_logic_vector(1 downto 0);
    signal secondSelect         : std_logic_vector(1 downto 0);
    signal functionCode         : std_logic_vector(3 downto 0);
    signal smallNumber          : std_logic_vector(7 downto 0);
    signal bigNumber            : std_logic_vector(11 downto 0);
    signal tableNumber          : std_logic_vector(5 downto 0);
    signal pointerSelect        : std_logic;
    signal incrementPointer     : std_logic;
    signal useStorePointer      : std_logic;
    signal lengthMode           : std_logic;
    signal variableShift        : std_logic;
    signal haltRequested        : std_logic;
    signal isInput              : std_logic;
    signal isOutput             : std_logic;
    signal isLookup             : std_logic;
    signal isTransmit           : std_logic;
    signal isRandom             : std_logic;
    signal isNormalise          : std_logic;
    signal isReceive            : std_logic;
    signal isLoadNumber         : std_logic;
    signal isALUJob             : std_logic;
    signal isMovePointer        : std_logic;
    signal isLoadMemory         : std_logic;
    signal isStoreMemory        : std_logic;
    signal isMultiply           : std_logic;
    signal isAccumulatorJob     : std_logic;
    signal isMac                : std_logic;
    signal isRequantise         : std_logic;
    signal isSetPointer0        : std_logic;
    signal isSetPointer1        : std_logic;
    signal isJump               : std_logic;
    signal isBranchIfZero       : std_logic;
    signal isBranchIfNotZero    : std_logic;
    signal isDecrementJump      : std_logic;
    signal writesRegister       : std_logic;

    signal isIdle               : std_logic;
    signal isFetch              : std_logic;
    signal isDecode             : std_logic;
    signal isExecute            : std_logic;
    signal isWriteBack          : std_logic;
    signal isStream             : std_logic;
    signal isDrain1             : std_logic;
    signal isDrain2             : std_logic;
    signal isWaiting            : std_logic;
    signal isHalted             : std_logic;

    signal readSelectA          : std_logic_vector(1 downto 0);
    signal readSelectB          : std_logic_vector(1 downto 0);
    signal firstValue           : std_logic_vector(7 downto 0);
    signal secondValue          : std_logic_vector(7 downto 0);
    signal registerWrite        : std_logic;
    signal registerValue        : std_logic_vector(7 downto 0);

    signal aluResult            : std_logic_vector(7 downto 0);
    signal aluZero              : std_logic;
    signal aluNegative          : std_logic;
    signal shiftAmount          : std_logic_vector(4 downto 0);
    signal rqResult             : std_logic_vector(7 downto 0);
    signal bitCount             : std_logic_vector(7 downto 0);
    signal randomByte           : std_logic_vector(7 downto 0);
    signal decremented          : std_logic_vector(7 downto 0);
    signal newResult            : std_logic_vector(7 downto 0);
    signal resultT              : std_logic_vector(7 downto 0);
    signal flagZ                : std_logic;
    signal flagN                : std_logic;

    signal accumulatorNow       : std_logic_vector(23 downto 0);
    signal heldPointer0         : std_logic_vector(19 downto 0);
    signal heldPointer1         : std_logic_vector(19 downto 0);
    signal heldPointer2         : std_logic_vector(19 downto 0);
    signal heldLength           : std_logic_vector(11 downto 0);
    signal whichPointer         : std_logic_vector(1 downto 0);
    signal lookupAddress        : std_logic_vector(19 downto 0);
    signal memoryAddressA       : std_logic_vector(19 downto 0);
    signal memoryReadA          : std_logic_vector(7 downto 0);
    signal memoryReadB          : std_logic_vector(7 downto 0);

    signal streamLength         : std_logic_vector(11 downto 0);
    signal classicMac           : std_logic;
    signal startStream          : std_logic;
    signal takeBranch           : std_logic;

    signal receivedByte         : std_logic_vector(7 downto 0);
    signal receivedReady        : std_logic;
    signal receiveHead          : std_logic_vector(7 downto 0);
    signal receiveEmpty         : std_logic;
    signal receivePop           : std_logic;
    signal sendPush             : std_logic;
    signal sendHead             : std_logic_vector(7 downto 0);
    signal sendEmpty            : std_logic;
    signal sendFull             : std_logic;
    signal sendTake             : std_logic;
    signal hasByteToSend        : std_logic;
    signal mustWait             : std_logic;

    signal freshStart           : std_logic := '1';
    signal startRequest         : std_logic := '0';
    signal goNow                : std_logic;
    signal pcJump               : std_logic;
    signal pcTarget             : std_logic_vector(11 downto 0);
    signal heldOutput           : std_logic_vector(7 downto 0) := (others => '0');
    signal heldInstructions     : unsigned(31 downto 0) := (others => '0');
    signal heldValid1           : std_logic;
    signal heldValid2           : std_logic;
begin
    streamLength <= heldLength when lengthMode = '1' else x"0" & smallNumber;
    classicMac   <= '1' when isMac = '1' and lengthMode = '0' and smallNumber = x"00" else '0';
    startStream  <= '1' when isMac = '1' and unsigned(streamLength) /= 0 else '0';

    takeBranch  <= '1' when isJump = '1'
                         or (isBranchIfZero = '1' and flagZ = '1')
                         or (isBranchIfNotZero = '1' and flagZ = '0')
                         or (isDecrementJump = '1' and resultT /= x"00")
                         else '0';

    goNow <= go or startRequest;

    startControl : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                freshStart   <= '1';
                startRequest <= '0';
            else
                if clockEnable = '1' and isIdle = '1' and goNow = '1' then
                    startRequest <= '0';
                elsif go = '1' and isIdle = '1' then
                    startRequest <= '1';
                end if;
                if clockEnable = '1' and isFetch = '1' then
                    freshStart <= '0';
                end if;
            end if;
        end if;
    end process startControl;

    pcJump   <= '1' when (isIdle = '1' and freshStart = '1') or (isWriteBack = '1' and takeBranch = '1') else '0';
    pcTarget <= x"000" when isIdle = '1' else bigNumber;

    counterUnit : entity work.ProgramCounter
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            goToNextLine => isFetch, jump => pcJump, jumpTarget => pcTarget,
            currentLine => pc, nextLine => pcNext
        );

    romUnit : entity work.ProgramMemory
        generic map(programFile => programFile)
        port map(clock => clock, clockEnable => clockEnable, lineNumber => pcNext, instruction => romWord);

    irUnit : entity work.InstructionRegister
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            loadInstruction => isFetch, newInstruction => romWord,
            currentInstruction => irWord
        );

    decoderUnit : entity work.Decoder
        port map(
            instruction => irWord, opcode => opcode,
            firstRegisterSelect => firstSelect, secondRegisterSelect => secondSelect,
            functionCode => functionCode, smallNumber => smallNumber, bigNumber => bigNumber,
            tableNumber => tableNumber, pointerSelect => pointerSelect,
            incrementPointer => incrementPointer, useStorePointer => useStorePointer,
            lengthMode => lengthMode, variableShift => variableShift,
            haltRequested => haltRequested, isInput => isInput, isOutput => isOutput,
            isLookup => isLookup, isTransmit => isTransmit, isRandom => isRandom,
            isNormalise => isNormalise, isReceive => isReceive,
            isLoadNumber => isLoadNumber, isALUJob => isALUJob, isMovePointer => isMovePointer,
            isLoadMemory => isLoadMemory, isStoreMemory => isStoreMemory, isMultiply => isMultiply,
            isAccumulatorJob => isAccumulatorJob, isMac => isMac, isRequantise => isRequantise,
            isSetPointer0 => isSetPointer0, isSetPointer1 => isSetPointer1, isJump => isJump,
            isBranchIfZero => isBranchIfZero, isBranchIfNotZero => isBranchIfNotZero,
            isDecrementJump => isDecrementJump, writesRegister => writesRegister
        );

    mustWait <= '1' when (isReceive = '1' and receiveEmpty = '1') or (isTransmit = '1' and sendFull = '1') else '0';

    fsmUnit : entity work.ControlFSM
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            go => goNow, stepByInstruction => stepByInstruction,
            haltRequested => haltRequested, startStream => startStream, streamLength => streamLength,
            mustWait => mustWait,
            isIdle => isIdle, isFetch => isFetch, isDecode => isDecode, isExecute => isExecute,
            isWriteBack => isWriteBack, isStream => isStream, isDrain1 => isDrain1,
            isDrain2 => isDrain2, isWaiting => isWaiting, isHalted => isHalted,
            streamCounter => streamCounter
        );

    readSelectA   <= "11" when isDecrementJump = '1' else firstSelect;
    readSelectB   <= irWord(1 downto 0) when isRequantise = '1' and variableShift = '1' else secondSelect;
    registerWrite <= isWriteBack and (writesRegister or isDecrementJump);
    registerValue <= smallNumber   when isLoadNumber = '1' else
                     memoryReadA   when isLoadMemory = '1' else
                     inputSwitches when isInput = '1' else
                     receiveHead   when isReceive = '1' else
                     resultT;

    registerUnit : entity work.RegisterFile
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            firstRegisterSelect => readSelectA, secondRegisterSelect => readSelectB,
            firstRegisterValue => firstValue, secondRegisterValue => secondValue,
            writeEnable => registerWrite, targetRegisterSelect => readSelectA,
            valueToWrite => registerValue, allRegisters => registersAll
        );

    aluUnit : entity work.ALU
        port map(
            mode => functionCode, operandA => firstValue, operandB => secondValue,
            ALUResult => aluResult, isZero => aluZero, isNegative => aluNegative
        );

    shiftAmount <= secondValue(4 downto 0) when variableShift = '1' else smallNumber(4 downto 0);

    rqUnit : entity work.Requantiser
        port map(
            accumulator => accumulatorNow, shiftAmount => shiftAmount,
            reluEnable => pointerSelect, result => rqResult
        );

    normaliseUnit : entity work.Normaliser
        port map(accumulator => accumulatorNow, bitCount => bitCount);

    randomUnit : entity work.RandomUnit
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            seed => inputSwitches, advance => isExecute and isRandom, nextByte => randomByte
        );

    decremented <= std_logic_vector(unsigned(firstValue) - 1);
    newResult   <= rqResult    when isRequantise = '1' else
                   decremented when isDecrementJump = '1' else
                   bitCount    when isNormalise = '1' else
                   memoryReadA when isLookup = '1' else
                   randomByte  when isRandom = '1' else
                   aluResult;

    flagsUnit : entity work.ResultFlags
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            saveResult => isExecute and (isALUJob or isRequantise or isDecrementJump or isNormalise or isLookup or isRandom),
            newResult => newResult,
            saveFlags => isWriteBack and (isALUJob or isLookup),
            resultT => resultT, zeroFlag => flagZ, negativeFlag => flagN
        );

    whichPointer <= "10" when useStorePointer = '1' else '0' & pointerSelect;

    pointerUnit : entity work.PointerUnit
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            doMove => isWriteBack and isMovePointer, functionCode => functionCode,
            highByte => firstValue, lowByte => secondValue,
            setPointer0 => isWriteBack and isSetPointer0, setPointer1 => isWriteBack and isSetPointer1,
            bigNumber => bigNumber,
            stepStream => isStream or (isWriteBack and classicMac),
            stepOne => isWriteBack and (isLoadMemory or isStoreMemory) and incrementPointer,
            whichPointer => whichPointer,
            pointer0 => heldPointer0, pointer1 => heldPointer1, pointer2 => heldPointer2,
            lengthValue => heldLength
        );

    lookupAddress  <= "000000" & tableNumber & firstValue;
    memoryAddressA <= lookupAddress when isLookup = '1' else
                      heldPointer2  when (isLoadMemory = '1' or isStoreMemory = '1') and useStorePointer = '1' else
                      heldPointer1  when (isLoadMemory = '1' or isStoreMemory = '1') and pointerSelect = '1' else
                      heldPointer0;

    memoryUnit : entity work.DataMemory
        generic map(dataFile => dataFile)
        port map(
            clock => clock, clockEnable => clockEnable,
            addressA => memoryAddressA, writeA => isWriteBack and isStoreMemory, valueA => firstValue,
            readA => memoryReadA, addressB => heldPointer1, readB => memoryReadB
        );

    macUnit : entity work.MACUnit
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            streamActive => isStream,
            multiplyMemory => isExecute and classicMac,
            multiplyRegisters => isExecute and isMultiply,
            addProduct => isWriteBack and ((isAccumulatorJob and not functionCode(0)) or classicMac),
            loadBias => isWriteBack and isAccumulatorJob and functionCode(0),
            xRead => memoryReadA, wRead => memoryReadB, firstValue => firstValue, secondValue => secondValue,
            product => product, accumulator => accumulatorNow, valid1 => heldValid1, valid2 => heldValid2
        );

    receiverUnit : entity work.UartReceiver
        generic map(clocksPerBit => clocksPerBit)
        port map(clock => clock, reset => reset, serialIn => serialIn, byteReady => receivedReady, byteValue => receivedByte);

    receivePop <= clockEnable and isWriteBack and isReceive;

    receiveQueue : entity work.ByteFifo
        port map(
            clock => clock, reset => reset, push => receivedReady, valueIn => receivedByte,
            pop => receivePop, valueOut => receiveHead, isEmpty => receiveEmpty, isFull => open
        );

    sendPush <= clockEnable and isWriteBack and isTransmit;

    sendQueue : entity work.ByteFifo
        port map(
            clock => clock, reset => reset, push => sendPush, valueIn => firstValue,
            pop => sendTake, valueOut => sendHead, isEmpty => sendEmpty, isFull => sendFull
        );

    hasByteToSend <= not sendEmpty;

    transmitterUnit : entity work.UartTransmitter
        generic map(clocksPerBit => clocksPerBit)
        port map(
            clock => clock, reset => reset, hasByte => hasByteToSend, byteToSend => sendHead,
            takeByte => sendTake, serialOut => serialOut
        );

    cycleUnit : entity work.CycleCounter
        port map(
            clock => clock, reset => reset, clockEnable => clockEnable,
            isIdle => isIdle, isHalted => isHalted, isWaiting => isWaiting, cycleCount => cycleCount
        );

    keepOutputs : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                heldOutput       <= (others => '0');
                heldInstructions <= (others => '0');
            elsif clockEnable = '1' then
                if isWriteBack = '1' and isOutput = '1' then
                    heldOutput <= firstValue;
                end if;
                if isFetch = '1' then
                    heldInstructions <= heldInstructions + 1;
                end if;
            end if;
        end if;
    end process keepOutputs;

    stateCode <= x"1" when isFetch = '1' else
                 x"2" when isDecode = '1' else
                 x"3" when isExecute = '1' else
                 x"4" when isWriteBack = '1' else
                 x"5" when isStream = '1' else
                 x"6" when isDrain1 = '1' else
                 x"7" when isDrain2 = '1' else
                 x"8" when isHalted = '1' else
                 x"9" when isWaiting = '1' else
                 x"0";

    outputByte       <= heldOutput;
    instructionCount <= std_logic_vector(heldInstructions);
    programCounter   <= pc;
    instructionNow   <= irWord;
    accumulator      <= accumulatorNow;
    pointer0         <= heldPointer0;
    pointer1         <= heldPointer1;
    pointer2         <= heldPointer2;
    lengthNow        <= heldLength;
    valid1           <= heldValid1;
    valid2           <= heldValid2;
    zeroFlag         <= flagZ;
    negativeFlag     <= flagN;
    stateLeds        <= isFetch & isDecode & isExecute & isWriteBack & isStream & (isDrain1 or isDrain2);
    waiting          <= isWaiting;
    halted           <= isHalted;
end architecture Behavioural;
