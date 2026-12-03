library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity RegisterFile is
    port(
        -- Everything changes on ITS RISING EDGE to prevent metastability:
        clock                   : in std_logic;
        -- If '1' it clears all four of our registers to 0:
        reset                   : in std_logic;
        -- If '1' lets the CPU take a step, which is needed for the step-by-step mode:
        clockEnable             : in std_logic;
        -- Register to read the ALU's first number (00 = R0 ... 11 = R3):
        firstRegisterSelect     : in std_logic_vector(1 downto 0);
        -- Register to read the ALU's second number:
        secondRegisterSelect    : in std_logic_vector(1 downto 0);
        -- The two values that are being sent to the ALU:
        firstRegisterValue      : out std_logic_vector(7 downto 0);
        secondRegisterValue     : out std_logic_vector(7 downto 0);
        -- If '1' we save a value on this clock tick:
        writeEnable             : in std_logic;
        -- In which register to save that value?
        targetRegisterSelect    : in std_logic_vector(1 downto 0);
        -- What is the ALU-answered value:
        valueToWrite            : in std_logic_vector(7 downto 0);
        allRegisters            : out std_logic_vector(31 downto 0)
    );
end entity RegisterFile;

architecture Behavioral of RegisterFile is
    -- We declare the row of 4 registers, each 8 bits wide, as a new type:
    type registerBank is array (0 to 3) of std_logic_vector(7 downto 0);
    -- All 4 registers R0 to R3 at 0, initially:
    signal registers : registerBank := (others => (others => '0'));
begin
    -- Saving only on the rising clock edge (hence the sensitivity list) to make flip-flops:
    saveValue : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                -- We clear all 4 registers:
                registers <= (others => (others => '0'));
            elsif clockEnable = '1' and writeEnable = '1' then
                -- We save valueToWrite to the selected register:
                registers(to_integer(unsigned(targetRegisterSelect))) <= valueToWrite;
            end if;
        end if;
    end process saveValue;

    -- We read outside the clock, the chosen registers, instantly:
    firstRegisterValue <= registers(to_integer(unsigned(firstRegisterSelect)));
    secondRegisterValue <= registers(to_integer(unsigned(secondRegisterSelect)));
    allRegisters <= registers(0) & registers(1) & registers(2) & registers(3);

end architecture Behavioral;