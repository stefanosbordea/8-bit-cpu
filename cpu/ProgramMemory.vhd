library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity ProgramMemory is
    generic(programFile : string := "program.hex");
    port(
        clock       : in std_logic;
        clockEnable : in std_logic;
        lineNumber  : in std_logic_vector(11 downto 0);
        instruction : out std_logic_vector(15 downto 0)
    );
end entity ProgramMemory;

architecture Behavioural of ProgramMemory is
    type programArray is array (0 to 4095) of std_logic_vector(15 downto 0);
    impure function readProgram(fileName : string) return programArray is
        file source     : text open read_mode is fileName;
        variable row    : line;
        variable word   : std_logic_vector(15 downto 0);
        variable result : programArray := (others => (others => '0'));
        variable g      : natural := 0;
    begin
        while not endfile(source) and g < 4096 loop
            readline(source, row);
            hread(row, word);
            result(g) := word;
            g := g + 1;
        end loop;
        return result;
    end function;
    signal program  : programArray := readProgram(programFile);
    signal heldWord : std_logic_vector(15 downto 0) := (others => '0');
begin
    fetchWord : process (clock)
    begin
        if rising_edge(clock) then
            if clockEnable = '1' then
                heldWord <= program(to_integer(unsigned(lineNumber)));
            end if;
        end if;
    end process fetchWord;
    instruction <= heldWord;
end architecture Behavioural;
