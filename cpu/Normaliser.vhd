library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity Normaliser is
    port(
        accumulator : in std_logic_vector(23 downto 0);
        bitCount    : out std_logic_vector(7 downto 0)
    );
end entity Normaliser;

architecture Behavioural of Normaliser is
begin
    countBits : process (accumulator)
        variable count : natural range 0 to 24;
    begin
        count := 0;
        if accumulator(23) = '1' then
            count := 24;
        else
            for g in 0 to 22 loop
                if accumulator(g) = '1' then
                    count := g + 1;
                end if;
            end loop;
        end if;
        bitCount <= std_logic_vector(to_unsigned(count, 8));
    end process countBits;
end architecture Behavioural;
