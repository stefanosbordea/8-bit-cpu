library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ProgramCounter is
    port(
        -- Everything changes on the rising edge:
        clock           : in std_logic;
        -- If '1' the pc goes back to line 0:
        reset           : in std_logic;
        -- If '1' the CPU may take a step:
        clockEnable     : in std_logic;
        -- If '1' move to the next line (+1):
        goToNextLine    : in std_logic;
        -- If '1' jump to the jumpTarget instead:
        jump            : in std_logic;
        -- The line number to jump to:
        jumpTarget      : in std_logic_vector(11 downto 0);
        -- The line we are on now (goes to the program memory):
        currentLine     : out std_logic_vector(11 downto 0);
        nextLine        : out std_logic_vector(11 downto 0)
    );
end entity ProgramCounter;

architecture Behavioural of ProgramCounter is
    -- The program counter which is 12 bit number, it starts at the zeroth line:
    signal lineNumber   : unsigned(11 downto 0) := (others => '0');
begin
    updateLine  : process (clock)
    begin
        if rising_edge(clock) then 
            if reset = '1' then 
                -- Start the program from the top:
                lineNumber <= (others => '0');
            elsif clockEnable = '1' then 
                if jump = '1' then 
                    -- Jump wins over the next line:
                    lineNumber <= unsigned(jumpTarget);
                elsif goToNextLine = '1' then
                    -- Move down one line:
                    lineNumber <= lineNumber + 1;
                end if;
            end if;
        end if;
    end process updateLine;

    -- We finally send the current line number out:
    currentLine <= std_logic_vector(lineNumber);
    nextLine    <= (others => '0') when reset = '1' else
                   jumpTarget when jump = '1' else
                   std_logic_vector(lineNumber + 1) when goToNextLine = '1' else
                   std_logic_vector(lineNumber);

end architecture Behavioural;