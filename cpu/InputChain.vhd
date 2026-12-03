library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity InputChain is
    port(
        clock           :   in std_logic;
        rawReset        :   in std_logic;
        rawButton       :   in std_logic;
        rawSwitches     :   in std_logic_vector(15 downto 0);
        cleanReset      :   out std_logic;
        -- One clock per press:
        pressPulse      :   out std_logic;
        -- Safe switches:
        cleanSwitches   :   out std_logic_vector(15 downto 0)
    );
end entity InputChain;

architecture Behavioural of InputChain is
    -- 10 ms at 100 MHz:
    constant debounceMax    :   unsigned(19 downto 0) := to_unsigned(999_999, 20);
    -- Two flip flops is the answer:
    signal resetSync1       :   std_logic := '0';
    signal resetSync2       :   std_logic := '0';
    signal buttonSync1      :   std_logic := '0';
    signal buttonSync2      :   std_logic := '0';
    signal switchSync1      :   std_logic_vector(15 downto 0) := (others => '0');
    signal switchSync2      :   std_logic_vector(15 downto 0) := (others => '0');
    -- Debounce:
    signal debounceCounter  :   unsigned(19 downto 0) := (others => '0');
    signal stableButton     :   std_logic := '0';
    -- Last clock's value:
    signal lastStable       :   std_logic := '0';
begin
    -- Never gated, no reset:
    cleanInputs : process (clock)
    begin
        if rising_edge(clock) then
            -- Synchronisers:
            resetSync1  <= rawReset;
            resetSync2  <= resetSync1;
            buttonSync1 <= rawButton;
            buttonSync2 <= buttonSync1;
            switchSync1 <= rawSwitches;
            switchSync2 <= switchSync1;

            -- Accept only after 10 ms steady:
            if buttonSync2 = stableButton then
                debounceCounter <= (others => '0');
            elsif debounceCounter = debounceMax then
                stableButton    <= buttonSync2;
                debounceCounter <= (others => '0');
            else
                debounceCounter <= debounceCounter + 1;
            end if;

            -- Remember for edge:
            lastStable <= stableButton;
        end if;
    end process cleanInputs;

    -- Outputs:
    cleanReset      <= resetSync2;
    cleanSwitches   <= switchSync2;
    pressPulse      <= stableButton and not lastStable;

end architecture Behavioural;