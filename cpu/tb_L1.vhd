library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tb_L1 is
    generic(
        testName        : string := "test";
        programFile     : string := "program.hex";
        dataFile        : string := "data.hex";
        receiveBytes    : string := "-";
        expectedSent    : string := "-";
        expectedCycles  : natural := 0;
        expectedOut     : natural := 0;
        checkOut        : boolean := true;
        clocksPerBit    : positive := 16;
        maxClocks       : natural := 2000000
    );
end entity tb_L1;

architecture Simulation of tb_L1 is
    type byteList is array (0 to 4095) of std_logic_vector(7 downto 0);

    function hexDigit(c : character) return natural is
    begin
        case c is
            when '0' to '9' => return character'pos(c) - character'pos('0');
            when 'a' to 'f' => return character'pos(c) - character'pos('a') + 10;
            when 'A' to 'F' => return character'pos(c) - character'pos('A') + 10;
            when others     => return 0;
        end case;
    end function;

    function byteCount(s : string) return natural is
    begin
        if s = "-" then
            return 0;
        end if;
        return s'length / 2;
    end function;

    function byteAt(s : string; k : natural) return std_logic_vector is
    begin
        return std_logic_vector(to_unsigned(hexDigit(s(s'low + 2 * k)) * 16 + hexDigit(s(s'low + 2 * k + 1)), 8));
    end function;

    function toHex(v : std_logic_vector(7 downto 0)) return string is
        constant digits : string(1 to 16) := "0123456789ABCDEF";
    begin
        return digits(to_integer(unsigned(v(7 downto 4))) + 1) & digits(to_integer(unsigned(v(3 downto 0))) + 1);
    end function;

    signal clock        : std_logic := '0';
    signal reset        : std_logic := '1';
    signal go           : std_logic := '0';
    signal serialToCpu  : std_logic := '1';
    signal serialFromCpu: std_logic;
    signal outputByte   : std_logic_vector(7 downto 0);
    signal cycleCount   : std_logic_vector(31 downto 0);
    signal waiting      : std_logic;
    signal halted       : std_logic;
    signal stopClock    : boolean := false;
    signal sendingDone  : boolean := false;
    signal sentBytes    : byteList := (others => (others => '0'));
    signal sentCount    : natural := 0;
begin
    clock <= not clock after 5 ns when not stopClock else '0';

    dut : entity work.LSCore
        generic map(programFile => programFile, dataFile => dataFile, clocksPerBit => clocksPerBit)
        port map(
            clock => clock, reset => reset, clockEnable => '1', go => go, stepByInstruction => '0',
            inputSwitches => x"00", serialIn => serialToCpu, serialOut => serialFromCpu,
            outputByte => outputByte, cycleCount => cycleCount, instructionCount => open,
            programCounter => open, instructionNow => open, stateCode => open, registersAll => open,
            accumulator => open, product => open, pointer0 => open, pointer1 => open, pointer2 => open,
            lengthNow => open, streamCounter => open, valid1 => open, valid2 => open,
            zeroFlag => open, negativeFlag => open, stateLeds => open, waiting => waiting, halted => halted
        );

    sender : process
        variable value : std_logic_vector(7 downto 0);
    begin
        wait until reset = '0';
        wait for 200 ns;
        for k in 0 to byteCount(receiveBytes) - 1 loop
            value := byteAt(receiveBytes, k);
            serialToCpu <= '0';
            wait for clocksPerBit * 10 ns;
            for b in 0 to 7 loop
                serialToCpu <= value(b);
                wait for clocksPerBit * 10 ns;
            end loop;
            serialToCpu <= '1';
            wait for clocksPerBit * 10 ns;
        end loop;
        sendingDone <= true;
        wait;
    end process sender;

    listener : process
        variable value : std_logic_vector(7 downto 0);
    begin
        wait until falling_edge(serialFromCpu);
        wait for clocksPerBit * 15 ns;
        for b in 0 to 7 loop
            value(b) := serialFromCpu;
            wait for clocksPerBit * 10 ns;
        end loop;
        sentBytes(sentCount) <= value;
        sentCount <= sentCount + 1;
    end process listener;

    control : process
        variable quietClocks    : natural := 0;
        variable good           : boolean := true;
        variable sentText       : string(1 to 8192);
        variable sentLength     : natural := 0;
    begin
        wait for 50 ns;
        reset <= '0';
        wait until rising_edge(clock);
        go <= '1';
        wait until rising_edge(clock);
        go <= '0';
        for c in 1 to maxClocks loop
            wait until rising_edge(clock);
            exit when halted = '1';
            if waiting = '1' and sendingDone and serialFromCpu = '1' then
                quietClocks := quietClocks + 1;
            else
                quietClocks := 0;
            end if;
            exit when quietClocks > 40 * clocksPerBit;
        end loop;
        quietClocks := 0;
        while quietClocks < 12 * clocksPerBit loop
            wait until rising_edge(clock);
            if serialFromCpu = '1' then
                quietClocks := quietClocks + 1;
            else
                quietClocks := 0;
            end if;
        end loop;
        wait for 2 * clocksPerBit * 10 ns;

        for k in 0 to sentCount - 1 loop
            sentText(2 * k + 1 to 2 * k + 2) := toHex(sentBytes(k));
        end loop;
        sentLength := 2 * sentCount;

        if to_integer(unsigned(cycleCount)) /= expectedCycles then
            good := false;
        end if;
        if checkOut and to_integer(unsigned(outputByte)) /= expectedOut then
            good := false;
        end if;
        if expectedSent = "-" then
            if sentCount /= 0 then
                good := false;
            end if;
        elsif sentLength /= expectedSent'length or sentText(1 to sentLength) /= expectedSent then
            good := false;
        end if;

        if good then
            report "PASS " & testName & "  cycles " & integer'image(to_integer(unsigned(cycleCount)))
                 & "  out " & toHex(outputByte) & "  sent " & sentText(1 to sentLength);
        else
            report "FAIL " & testName & "  cycles " & integer'image(to_integer(unsigned(cycleCount)))
                 & " (expected " & integer'image(expectedCycles) & ")  out " & toHex(outputByte)
                 & "  sent " & sentText(1 to sentLength) & " (expected " & expectedSent & ")" severity error;
        end if;
        stopClock <= true;
        wait;
    end process control;
end architecture Simulation;
