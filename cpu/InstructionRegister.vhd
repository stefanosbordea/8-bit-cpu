library ieee;
use ieee.std_logic_1164.all;

entity InstructionRegister is
    port(
        -- Changes only the rising edge as always! :
        clock               :   in std_logic;
        -- If '1' we forget the instruction and hold zeros (a NOP):
        reset               :   in std_logic;
        -- If '1' the CPU (may) take a step:
        clockEnable         :   in std_logic;
        -- '1' during FETCH, comes from isFetch of the ControlFSM:
        loadInstruction     :   in std_logic;
        -- The instruction coming out of the program memory right now:
        newInstruction      :   in std_logic_vector(15 downto 0);
        -- The instruction we hold steady for DECODE, EXECUTE and WRITEBACK:
        currentInstruction  :   out std_logic_vector(15 downto 0)
    );
end entity InstructionRegister;

architecture Behavioural of InstructionRegister is
    -- The 16 flip flops that remember the instruct:
    signal heldInstruction          :   std_logic_vector(15 downto 0) := (others => '0');
begin
    -- We save the new instruct at the end of the FETCH:
    holdInstruction : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                heldInstruction <= (others => '0');
            elsif clockEnable = '1' and loadInstruction = '1' then
                heldInstruction <= newInstruction;
            end if;
        end if;
    end process holdInstruction;

    -- Outside the convey the saved instruct to the Decoder:
    currentInstruction <= heldInstruction;

end architecture;