library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity Requantiser is
    port(
        accumulator     : in std_logic_vector(23 downto 0);
        shiftAmount     : in std_logic_vector(4 downto 0);
        reluEnable      : in std_logic;
        result          : out std_logic_vector(7 downto 0)
    );
end entity Requantiser;

architecture Behavioural of Requantiser is
    signal shifted  : signed(23 downto 0);
begin
    shifted <= shift_right(signed(accumulator), to_integer(unsigned(shiftAmount)));

    squeeze : process (shifted, reluEnable)
    begin
        if reluEnable = '1' and shifted < 0 then
            result <= x"00";
        elsif shifted > 127 then
            result <= x"7F";
        elsif shifted < -128 then
            result <= x"80";
        else
            result <= std_logic_vector(shifted(7 downto 0));
        end if;
    end process squeeze;

end architecture Behavioural;
