library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ControlFSM is
    port(
        clock               : in std_logic;
        reset               : in std_logic;
        clockEnable         : in std_logic;
        go                  : in std_logic;
        stepByInstruction   : in std_logic;
        haltRequested       : in std_logic;
        startStream         : in std_logic;
        streamLength        : in std_logic_vector(11 downto 0);
        mustWait            : in std_logic;
        isIdle              : out std_logic;
        isFetch             : out std_logic;
        isDecode            : out std_logic;
        isExecute           : out std_logic;
        isWriteBack         : out std_logic;
        isStream            : out std_logic;
        isDrain1            : out std_logic;
        isDrain2            : out std_logic;
        isWaiting           : out std_logic;
        isHalted            : out std_logic;
        streamCounter       : out std_logic_vector(11 downto 0)
    );
end entity ControlFSM;

architecture Behavioural of ControlFSM is
    type cpuStep is (IDLE, FETCH, DECODE, WAITIO, EXECUTE, WRITEBACK, STREAM, DRAIN1, DRAIN2, HALTED);
    signal currentStep  : cpuStep := IDLE;
    signal nextStep     : cpuStep;
    signal counter      : unsigned(11 downto 0) := (others => '0');
begin
    stepRegister : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                currentStep <= IDLE;
                counter     <= (others => '0');
            elsif clockEnable = '1' then
                currentStep <= nextStep;
                if currentStep = DECODE then
                    counter <= unsigned(streamLength);
                elsif currentStep = STREAM then
                    counter <= counter - 1;
                end if;
            end if;
        end if;
    end process stepRegister;

    chooseNextStep : process (currentStep, go, stepByInstruction, haltRequested, startStream, mustWait, counter)
    begin
        case currentStep is
            when IDLE =>
                if go = '1' then
                    nextStep <= FETCH;
                else
                    nextStep <= IDLE;
                end if;
            when FETCH =>
                nextStep <= DECODE;
            when DECODE =>
                if mustWait = '1' then
                    nextStep <= WAITIO;
                elsif startStream = '1' then
                    nextStep <= STREAM;
                else
                    nextStep <= EXECUTE;
                end if;
            when WAITIO =>
                if mustWait = '1' then
                    nextStep <= WAITIO;
                else
                    nextStep <= EXECUTE;
                end if;
            when EXECUTE =>
                nextStep <= WRITEBACK;
            when WRITEBACK =>
                if haltRequested = '1' then
                    nextStep <= HALTED;
                elsif stepByInstruction = '1' then
                    nextStep <= IDLE;
                else
                    nextStep <= FETCH;
                end if;
            when STREAM =>
                if counter = 1 then
                    nextStep <= DRAIN1;
                else
                    nextStep <= STREAM;
                end if;
            when DRAIN1 =>
                nextStep <= DRAIN2;
            when DRAIN2 =>
                if stepByInstruction = '1' then
                    nextStep <= IDLE;
                else
                    nextStep <= FETCH;
                end if;
            when HALTED =>
                nextStep <= HALTED;
        end case;
    end process chooseNextStep;

    isIdle          <= '1' when currentStep = IDLE      else '0';
    isFetch         <= '1' when currentStep = FETCH     else '0';
    isDecode        <= '1' when currentStep = DECODE    else '0';
    isExecute       <= '1' when currentStep = EXECUTE   else '0';
    isWriteBack     <= '1' when currentStep = WRITEBACK else '0';
    isStream        <= '1' when currentStep = STREAM    else '0';
    isDrain1        <= '1' when currentStep = DRAIN1    else '0';
    isDrain2        <= '1' when currentStep = DRAIN2    else '0';
    isWaiting       <= '1' when currentStep = WAITIO    else '0';
    isHalted        <= '1' when currentStep = HALTED    else '0';
    streamCounter   <= std_logic_vector(counter);
end architecture Behavioural;
