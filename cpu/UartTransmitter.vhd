library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity UartTransmitter is
    generic(clocksPerBit : positive := 868);
    port(
        clock       : in std_logic;
        reset       : in std_logic;
        hasByte     : in std_logic;
        byteToSend  : in std_logic_vector(7 downto 0);
        takeByte    : out std_logic;
        serialOut   : out std_logic
    );
end entity UartTransmitter;

architecture Behavioural of UartTransmitter is
    signal frame        : std_logic_vector(9 downto 0) := (others => '1');
    signal bitsLeft     : natural range 0 to 10 := 0;
    signal clocksLeft   : natural range 0 to clocksPerBit := 0;
    signal startNow     : std_logic;
begin
    startNow <= '1' when bitsLeft = 0 and hasByte = '1' else '0';

    sendBits : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                frame      <= (others => '1');
                bitsLeft   <= 0;
                clocksLeft <= 0;
            elsif startNow = '1' then
                frame      <= '1' & byteToSend & '0';
                bitsLeft   <= 10;
                clocksLeft <= clocksPerBit - 1;
            elsif bitsLeft /= 0 then
                if clocksLeft = 0 then
                    frame      <= '1' & frame(9 downto 1);
                    bitsLeft   <= bitsLeft - 1;
                    clocksLeft <= clocksPerBit - 1;
                else
                    clocksLeft <= clocksLeft - 1;
                end if;
            end if;
        end if;
    end process sendBits;

    takeByte  <= startNow;
    serialOut <= frame(0) when bitsLeft /= 0 else '1';
end architecture Behavioural;
