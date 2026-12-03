library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity TopLevel is
    generic(
        programFile : string := "program.hex";
        dataFile    : string := "data.hex"
    );
    port(
        clk         : in std_logic;
        btnU        : in std_logic;
        btnC        : in std_logic;
        sw          : in std_logic_vector(15 downto 0);
        uartRxdIn   : in std_logic;
        uartTxdOut  : out std_logic;
        led         : out std_logic_vector(15 downto 0);
        seg         : out std_logic_vector(6 downto 0);
        dp          : out std_logic;
        an          : out std_logic_vector(7 downto 0)
    );
end entity TopLevel;

architecture Behavioural of TopLevel is
    signal cleanReset       : std_logic;
    signal pressPulse       : std_logic;
    signal cleanSwitches    : std_logic_vector(15 downto 0);
    signal clockEnable      : std_logic;
    signal stepByInstr      : std_logic;

    signal outputByte       : std_logic_vector(7 downto 0);
    signal cycleCount       : std_logic_vector(31 downto 0);
    signal instructionCount : std_logic_vector(31 downto 0);
    signal programCounter   : std_logic_vector(11 downto 0);
    signal instructionNow   : std_logic_vector(15 downto 0);
    signal stateCode        : std_logic_vector(3 downto 0);
    signal registersAll     : std_logic_vector(31 downto 0);
    signal accumulator      : std_logic_vector(23 downto 0);
    signal product          : std_logic_vector(15 downto 0);
    signal pointer0         : std_logic_vector(19 downto 0);
    signal pointer1         : std_logic_vector(19 downto 0);
    signal lengthNow        : std_logic_vector(11 downto 0);
    signal streamCounter    : std_logic_vector(11 downto 0);
    signal valid1           : std_logic;
    signal valid2           : std_logic;
    signal zeroFlag         : std_logic;
    signal negativeFlag     : std_logic;
    signal stateLeds        : std_logic_vector(5 downto 0);

    signal valueToShow      : std_logic_vector(31 downto 0);
begin
    inputUnit : entity work.InputChain
        port map(
            clock => clk, rawReset => btnU, rawButton => btnC, rawSwitches => sw,
            cleanReset => cleanReset, pressPulse => pressPulse, cleanSwitches => cleanSwitches
        );

    enableUnit : entity work.ClockEnableSelector
        port map(
            clock => clk, reset => cleanReset, runMode => cleanSwitches(12 downto 11),
            stepPulse => pressPulse, clockEnable => clockEnable
        );

    stepByInstr <= '1' when cleanSwitches(12 downto 11) = "01" else '0';

    coreUnit : entity work.LSCore
        generic map(programFile => programFile, dataFile => dataFile, clocksPerBit => 868)
        port map(
            clock => clk, reset => cleanReset, clockEnable => clockEnable, go => pressPulse,
            stepByInstruction => stepByInstr, inputSwitches => cleanSwitches(7 downto 0),
            serialIn => uartRxdIn, serialOut => uartTxdOut,
            outputByte => outputByte, cycleCount => cycleCount, instructionCount => instructionCount,
            programCounter => programCounter, instructionNow => instructionNow, stateCode => stateCode,
            registersAll => registersAll, accumulator => accumulator, product => product,
            pointer0 => pointer0, pointer1 => pointer1, pointer2 => open, lengthNow => lengthNow,
            streamCounter => streamCounter, valid1 => valid1, valid2 => valid2,
            zeroFlag => zeroFlag, negativeFlag => negativeFlag, stateLeds => stateLeds,
            waiting => open, halted => open
        );

    with cleanSwitches(10 downto 8) select valueToShow <=
        programCounter & stateCode & instructionNow                     when "000",
        registersAll                                                    when "001",
        accumulator & outputByte                                        when "010",
        streamCounter & pointer0                                        when "011",
        cycleCount                                                      when "100",
        instructionCount                                                when "101",
        product & "000" & valid1 & "000" & valid2 & "000" & zeroFlag & "000" & negativeFlag when "110",
        lengthNow & pointer1                                            when others;

    displayUnit : entity work.DisplayDriver
        port map(
            clock => clk, reset => cleanReset, valueToShow => valueToShow,
            segments => seg, anodes => an
        );

    dp  <= '1';
    led <= stateLeds & valid1 & valid2 & outputByte;
end architecture Behavioural;
