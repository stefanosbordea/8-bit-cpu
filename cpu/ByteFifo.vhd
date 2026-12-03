library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ByteFifo is
    port(
        clock       : in std_logic;
        reset       : in std_logic;
        push        : in std_logic;
        valueIn     : in std_logic_vector(7 downto 0);
        pop         : in std_logic;
        valueOut    : out std_logic_vector(7 downto 0);
        isEmpty     : out std_logic;
        isFull      : out std_logic
    );
end entity ByteFifo;

architecture Behavioural of ByteFifo is
    type byteSlots is array (0 to 15) of std_logic_vector(7 downto 0);
    signal slots        : byteSlots := (others => (others => '0'));
    signal readPlace    : unsigned(3 downto 0) := (others => '0');
    signal writePlace   : unsigned(3 downto 0) := (others => '0');
    signal fill         : unsigned(4 downto 0) := (others => '0');
    signal canPush      : std_logic;
    signal canPop       : std_logic;
begin
    canPush <= '1' when push = '1' and fill /= 16 else '0';
    canPop  <= '1' when pop = '1' and fill /= 0 else '0';

    keepBytes : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                readPlace  <= (others => '0');
                writePlace <= (others => '0');
                fill       <= (others => '0');
            else
                if canPush = '1' then
                    slots(to_integer(writePlace)) <= valueIn;
                    writePlace <= writePlace + 1;
                end if;
                if canPop = '1' then
                    readPlace <= readPlace + 1;
                end if;
                if canPush = '1' and canPop = '0' then
                    fill <= fill + 1;
                elsif canPush = '0' and canPop = '1' then
                    fill <= fill - 1;
                end if;
            end if;
        end if;
    end process keepBytes;

    valueOut <= slots(to_integer(readPlace));
    isEmpty  <= '1' when fill = 0 else '0';
    isFull   <= '1' when fill = 16 else '0';
end architecture Behavioural;
