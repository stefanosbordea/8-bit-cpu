library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity DataMemory is
    generic(dataFile : string := "data.hex");
    port(
        clock       : in std_logic;
        clockEnable : in std_logic;
        addressA    : in std_logic_vector(19 downto 0);
        writeA      : in std_logic;
        valueA      : in std_logic_vector(7 downto 0);
        readA       : out std_logic_vector(7 downto 0);
        addressB    : in std_logic_vector(19 downto 0);
        readB       : out std_logic_vector(7 downto 0)
    );
end entity DataMemory;

architecture Behavioural of DataMemory is
    type byteArray is array (0 to 524287) of std_logic_vector(7 downto 0);
    impure function readData(fileName : string) return byteArray is
        file source     : text open read_mode is fileName;
        variable row    : line;
        variable value  : std_logic_vector(7 downto 0);
        variable result : byteArray := (others => (others => '0'));
        variable g      : natural := 0;
    begin
        while not endfile(source) and g < 524288 loop
            readline(source, row);
            hread(row, value);
            result(g) := value;
            g := g + 1;
        end loop;
        return result;
    end function;
    signal memory   : byteArray := readData(dataFile);
    signal heldA    : std_logic_vector(7 downto 0) := (others => '0');
    signal heldB    : std_logic_vector(7 downto 0) := (others => '0');
begin
    portA : process (clock)
    begin
        if rising_edge(clock) then
            if clockEnable = '1' then
                if writeA = '1' then
                    memory(to_integer(unsigned(addressA(18 downto 0)))) <= valueA;
                end if;
                heldA <= memory(to_integer(unsigned(addressA(18 downto 0))));
            end if;
        end if;
    end process portA;

    portB : process (clock)
    begin
        if rising_edge(clock) then
            if clockEnable = '1' then
                heldB <= memory(to_integer(unsigned(addressB(18 downto 0))));
            end if;
        end if;
    end process portB;

    readA <= heldA;
    readB <= heldB;
end architecture Behavioural;
