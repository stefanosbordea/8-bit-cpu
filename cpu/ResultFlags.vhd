library ieee;
use ieee.std_logic_1164.all;

entity ResultFlags is
    port(
        clock           :   in std_logic;
        reset           :   in std_logic;
        clockEnable     :   in std_logic;
        saveResult      :   in std_logic;
        newResult       :   in std_logic_vector(7 downto 0);
        saveFlags       :   in std_logic;
        resultT         :   out std_logic_vector(7 downto 0);
        zeroFlag        :   out std_logic;
        negativeFlag    :   out std_logic
    );
end entity ResultFlags;

architecture Behavioural of ResultFlags is
    -- The three registers:
    signal heldT        :   std_logic_vector(7 downto 0) := (others => '0');
    signal heldZ        :   std_logic := '0';
    signal heldN        :   std_logic := '0';
begin
    -- T in EXECUTE, flags in WRITEBACK:
    saveAll : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                heldT <= (others => '0');
                heldZ <= '0';
                heldN <= '0';
            elsif clockEnable = '1' then
                if saveResult = '1' then
                    heldT <= newResult;
                end if;
                if saveFlags = '1' then
                    if heldT = "00000000" then
                        heldZ <= '1';
                    else
                        heldZ <= '0';
                    end if;
                    heldN <= heldT(7);
                end if;
            end if;
        end if;
    end process saveAll;

    -- Outputs:
    resultT         <= heldT;
    zeroFlag        <= heldZ;
    negativeFlag    <= heldN;

end architecture Behavioural;