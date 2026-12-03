library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity DisplayDriver is
    port(
        clock           :   in std_logic;
        reset           :   in std_logic;
        -- 8 hex digits to show:
        valueToShow     :   in std_logic_vector(31 downto 0);
        -- CG..CA, '0' = on - ACTIVE LOW:
        segments        :   out std_logic_vector(6 downto 0);
        -- AN7..AN0, '0' = on:
        anodes          :   out std_logic_vector(7 downto 0)
    );
end entity DisplayDriver;

architecture Behavioural of DisplayDriver is
    signal refreshCounter   :   unsigned(16 downto 0) := (others => '0');
    signal digitSelect      :   unsigned(2 downto 0);
    signal hexDigit         :   std_logic_vector(3 downto 0);
begin
    scanDigits : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                refreshCounter <= (others => '0');
            else
                refreshCounter <= refreshCounter + 1;
            end if;
        end if;
    end process scanDigits;

    digitSelect <= refreshCounter(16 downto 14);

    pickDigit : process (digitSelect, valueToShow)
    begin
        case digitSelect is
            when "000"  =>  anodes <= "11111110";   hexDigit <= valueToShow(3 downto 0);
            when "001"  =>  anodes <= "11111101";   hexDigit <= valueToShow(7 downto 4);
            when "010"  =>  anodes <= "11111011";   hexDigit <= valueToShow(11 downto 8);
            when "011"  =>  anodes <= "11110111";   hexDigit <= valueToShow(15 downto 12);
            when "100"  =>  anodes <= "11101111";   hexDigit <= valueToShow(19 downto 16);
            when "101"  =>  anodes <= "11011111";   hexDigit <= valueToShow(23 downto 20);
            when "110"  =>  anodes <= "10111111";   hexDigit <= valueToShow(27 downto 24);
            when others =>  anodes <= "01111111";   hexDigit <= valueToShow(31 downto 28);
        end case;
    end process pickDigit;

    -- Hex:
    drawDigit : process (hexDigit)
    begin
        case hexDigit is
            when "0000" =>  segments <= "1000000";  -- 0
            when "0001" =>  segments <= "1111001";  -- 1
            when "0010" =>  segments <= "0100100";  -- 2
            when "0011" =>  segments <= "0110000";  -- 3
            when "0100" =>  segments <= "0011001";  -- 4
            when "0101" =>  segments <= "0010010";  -- 5
            when "0110" =>  segments <= "0000010";  -- 6
            when "0111" =>  segments <= "1111000";  -- 7
            when "1000" =>  segments <= "0000000";  -- 8
            when "1001" =>  segments <= "0010000";  -- 9
            when "1010" =>  segments <= "0001000";  -- A
            when "1011" =>  segments <= "0000011";  -- b
            when "1100" =>  segments <= "1000110";  -- C
            when "1101" =>  segments <= "0100001";  -- d
            when "1110" =>  segments <= "0000110";  -- E
            when others =>  segments <= "0001110";  -- F
        end case;
    end process drawDigit;

end architecture Behavioural;