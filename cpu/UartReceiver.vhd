library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity UartReceiver is
    generic(clocksPerBit : positive := 868);
    port(
        clock       : in std_logic;
        reset       : in std_logic;
        serialIn    : in std_logic;
        byteReady   : out std_logic;
        byteValue   : out std_logic_vector(7 downto 0)
    );
end entity UartReceiver;

architecture Behavioural of UartReceiver is
    type receiveStep is (WAITING, STARTBIT, DATABITS, STOPBIT);
    signal step         : receiveStep := WAITING;
    signal stage1       : std_logic := '1';
    signal stage2       : std_logic := '1';
    signal clocksLeft   : natural range 0 to clocksPerBit := 0;
    signal bitsLeft     : natural range 0 to 8 := 0;
    signal shifter      : std_logic_vector(7 downto 0) := (others => '0');
    signal ready        : std_logic := '0';
begin
    receiveBits : process (clock)
    begin
        if rising_edge(clock) then
            stage1 <= serialIn;
            stage2 <= stage1;
            ready  <= '0';
            if reset = '1' then
                step <= WAITING;
            else
                case step is
                    when WAITING =>
                        if stage2 = '0' then
                            step       <= STARTBIT;
                            clocksLeft <= clocksPerBit / 2;
                        end if;
                    when STARTBIT =>
                        if clocksLeft = 0 then
                            if stage2 = '0' then
                                step       <= DATABITS;
                                clocksLeft <= clocksPerBit - 1;
                                bitsLeft   <= 8;
                            else
                                step <= WAITING;
                            end if;
                        else
                            clocksLeft <= clocksLeft - 1;
                        end if;
                    when DATABITS =>
                        if clocksLeft = 0 then
                            shifter    <= stage2 & shifter(7 downto 1);
                            clocksLeft <= clocksPerBit - 1;
                            if bitsLeft = 1 then
                                step <= STOPBIT;
                            else
                                bitsLeft <= bitsLeft - 1;
                            end if;
                        else
                            clocksLeft <= clocksLeft - 1;
                        end if;
                    when STOPBIT =>
                        if clocksLeft = 0 then
                            if stage2 = '1' then
                                ready <= '1';
                            end if;
                            step <= WAITING;
                        else
                            clocksLeft <= clocksLeft - 1;
                        end if;
                end case;
            end if;
        end if;
    end process receiveBits;

    byteReady <= ready;
    byteValue <= shifter;
end architecture Behavioural;
