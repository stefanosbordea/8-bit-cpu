library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ALU is 
    port (
        -- Which operation are we doing? (0 to 8):
        mode        : in  std_logic_vector(3 downto 0); 
        -- First number (The register being changed, Rd):
        operandA    : in  std_logic_vector(7 downto 0); 
        -- Second number (Rs):
        operandB    : in  std_logic_vector(7 downto 0); 
        -- mode(a, b) the answer:
        ALUResult   : out std_logic_vector(7 downto 0); 
        -- '1' if the answer is '0':
        isZero      : out std_logic;          
        -- '1' if answer is negative:          
        isNegative  : out std_logic                     
    );
end entity ALU;

architecture Behavioural of ALU is
    -- The internal wire holding the answer:
    signal answer : std_logic_vector(7 downto 0); 
begin
    -- (sensitivity) list to recalculate whenever an input changes
    calculate : process (mode, operandA, operandB) 
    begin
        case mode is
            -- 0: We implement addition:
            when "0000" => answer <= std_logic_vector(unsigned(operandA) + unsigned(operandB));
            -- 1: We implement subtraction:
            when "0001" => answer <= std_logic_vector(unsigned(operandA) - unsigned(operandB));
            -- 2: We implement AND: 
            when "0010" => answer <= operandA and operandB;
            -- 3: We implement OR:
            when "0011" => answer <= operandA or operandB;
            -- 4: We implement XOR:
            when "0100" => answer <= operandA xor operandB;
            -- 5: copy b:
            when "0101" => answer <= operandB;
            -- 6: shift left:
            when "0110" => answer <= std_logic_vector(shift_left(unsigned(operandA), 1));
            -- 7: shift right, 0 in:
            when "0111" => answer <= std_logic_vector(shift_right(unsigned(operandA), 1));
            -- 8: shift right, BUT WE KEEP the sign:
            when "1000" => answer <= std_logic_vector(shift_right(signed(operandA), 1));
            -- 9 to 15: answer 0:
            when others => answer <= (others => '0');
        end case;
    end process calculate;

    -- Send the answer out:
    ALUResult <= answer;
    -- Answer is 0 (Flag):
    isZero <= '1' when answer = "00000000" else '0';
    -- The seventh bit is the SIGN:
    isNegative <= answer(7);

end architecture Behavioural;