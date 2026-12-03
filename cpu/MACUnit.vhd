library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity MACUnit is
    port(
        clock               : in std_logic;
        reset               : in std_logic;
        clockEnable         : in std_logic;
        streamActive        : in std_logic;
        multiplyMemory      : in std_logic;
        multiplyRegisters   : in std_logic;
        addProduct          : in std_logic;
        loadBias            : in std_logic;
        xRead               : in std_logic_vector(7 downto 0);
        wRead               : in std_logic_vector(7 downto 0);
        firstValue          : in std_logic_vector(7 downto 0);
        secondValue         : in std_logic_vector(7 downto 0);
        product             : out std_logic_vector(15 downto 0);
        accumulator         : out std_logic_vector(23 downto 0);
        valid1              : out std_logic;
        valid2              : out std_logic
    );
end entity MACUnit;

architecture Behavioural of MACUnit is
    signal heldProduct      : signed(15 downto 0) := (others => '0');
    signal heldAccumulator  : signed(23 downto 0) := (others => '0');
    signal heldValid1       : std_logic := '0';
    signal heldValid2       : std_logic := '0';
begin
    multiplyAndAdd : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                heldProduct     <= (others => '0');
                heldAccumulator <= (others => '0');
                heldValid1      <= '0';
                heldValid2      <= '0';
            elsif clockEnable = '1' then
                heldValid1 <= streamActive;
                heldValid2 <= heldValid1;

                if heldValid1 = '1' or multiplyMemory = '1' then
                    heldProduct <= signed(xRead) * signed(wRead);
                elsif multiplyRegisters = '1' then
                    heldProduct <= signed(firstValue) * signed(secondValue);
                end if;

                if heldValid2 = '1' or addProduct = '1' then
                    heldAccumulator <= heldAccumulator + resize(heldProduct, 24);
                elsif loadBias = '1' then
                    heldAccumulator <= resize(signed(firstValue & secondValue), 24);
                end if;
            end if;
        end if;
    end process multiplyAndAdd;

    product     <= std_logic_vector(heldProduct);
    accumulator <= std_logic_vector(heldAccumulator);
    valid1      <= heldValid1;
    valid2      <= heldValid2;

end architecture Behavioural;
