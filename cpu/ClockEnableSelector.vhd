library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ClockEnableSelector is
    port (
        -- 100 MHz clock:
        clock               :       in std_logic;
        -- Restart the counter:
        reset               :       in std_logic;
        -- 00 RUN, 01 INSTR, 10 CYCLE, 11 SLOW:
        runMode             :       in std_logic_vector(1 downto 0);
        -- BTNC pulse:
        stepPulse           :       in std_logic;
        -- CPU may take a step:
        clockEnable         :       out std_logic
    );
end entity ClockEnableSelector;

architecture Behavioural of ClockEnableSelector is
    -- 4 Hz
    constant slowCountMax       :   unsigned(24 downto 0) := to_unsigned(24_999_999, 25);
    -- Clock counter:
    signal slowCounter          :   unsigned(24 downto 0) := (others => '0');
    -- Slow pulse:
    signal slowTick             :   std_logic := '0';
begin
    -- Never gated
    countSlowTicks  :   process (clock)
    begin
        if rising_edge(clock)   then
            if reset = '1' then
                slowCounter <= (others => '0');
                slowTick <= '0';
            elsif slowCounter = slowCountMax then
                slowCounter <= (others => '0');
                slowTick    <= '1';
            else
                slowCounter <= slowCounter + 1;
                slowTick    <= '0';
            end if;
        end if;
    end process countSlowTicks;

    -- We pick by mode:
    clockEnable <=  stepPulse    when runMode = "10" else
                    slowTick     when runMode = "11" else
                    '1';

end architecture;