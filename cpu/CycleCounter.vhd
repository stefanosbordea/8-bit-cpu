library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity CycleCounter is
    port(
        clock       : in std_logic;
        reset       : in std_logic;
        clockEnable : in std_logic;
        isIdle      : in std_logic;
        isHalted    : in std_logic;
        isWaiting   : in std_logic;
        cycleCount  : out std_logic_vector(31 downto 0)
    );
end entity CycleCounter;

architecture Behavioural of CycleCounter is
    signal count : unsigned(31 downto 0) := (others => '0');
begin
    countCycles : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                count <= (others => '0');
            elsif clockEnable = '1' and isIdle = '0' and isHalted = '0' and isWaiting = '0' then
                count <= count + 1;
            end if;
        end if;
    end process countCycles;

    cycleCount <= std_logic_vector(count);
end architecture Behavioural;
