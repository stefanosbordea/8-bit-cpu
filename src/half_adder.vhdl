library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ha is
    port(
        a: in std_logic;
        b: in std_logic;
        cout: out std_logic;
        s: out std_logic
    );
end entity ha;

architecture behavioural of ha is
    signal ab : std_logic_vector (1 downto 0) ;
    begin
        ab <= a & b;
        process(ab)
        begin
            case ab is
                when "00" => s <= '0'; cout <= '0';
                when "01" => s <= '1'; cout <= '0';
                when "10" => s <= '1'; cout <= '0';
                when "11" => s <= '0' ; cout <= '1';
                when others => s <= '0'; cout <= '0';
            end case;
        end process;
    end architecture;

        

        
    

    
        