library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity PointerUnit is
    port(
        clock           : in std_logic;
        reset           : in std_logic;
        clockEnable     : in std_logic;
        doMove          : in std_logic;
        functionCode    : in std_logic_vector(3 downto 0);
        highByte        : in std_logic_vector(7 downto 0);
        lowByte         : in std_logic_vector(7 downto 0);
        setPointer0     : in std_logic;
        setPointer1     : in std_logic;
        bigNumber       : in std_logic_vector(11 downto 0);
        stepStream      : in std_logic;
        stepOne         : in std_logic;
        whichPointer    : in std_logic_vector(1 downto 0);
        pointer0        : out std_logic_vector(19 downto 0);
        pointer1        : out std_logic_vector(19 downto 0);
        pointer2        : out std_logic_vector(19 downto 0);
        lengthValue     : out std_logic_vector(11 downto 0)
    );
end entity PointerUnit;

architecture Behavioural of PointerUnit is
    type pointerBank is array (0 to 2) of unsigned(19 downto 0);
    signal pointers     : pointerBank := (others => (others => '0'));
    signal heldLength   : unsigned(11 downto 0) := (others => '0');
begin
    movePointers : process (clock)
        variable fn     : natural range 0 to 15;
        variable which  : natural range 0 to 3;
    begin
        if rising_edge(clock) then
            if reset = '1' then
                pointers   <= (others => (others => '0'));
                heldLength <= (others => '0');
            elsif clockEnable = '1' then
                fn    := to_integer(unsigned(functionCode));
                which := to_integer(unsigned(whichPointer));
                if doMove = '1' then
                    case fn is
                        when 0 to 2 =>
                            pointers(fn)(11 downto 0) <= unsigned(highByte(3 downto 0) & lowByte);
                        when 3 =>
                            heldLength <= unsigned(highByte(3 downto 0) & lowByte);
                        when 4 to 6 =>
                            pointers(fn - 4)(19 downto 12) <= unsigned(lowByte);
                        when 9  => pointers(0) <= pointers(1);
                        when 10 => pointers(0) <= pointers(2);
                        when 11 => pointers(1) <= pointers(0);
                        when 13 => pointers(1) <= pointers(2);
                        when 14 => pointers(2) <= pointers(0);
                        when 15 => pointers(2) <= pointers(1);
                        when others => null;
                    end case;
                elsif setPointer0 = '1' then
                    pointers(0)(11 downto 0) <= unsigned(bigNumber);
                elsif setPointer1 = '1' then
                    pointers(1)(11 downto 0) <= unsigned(bigNumber);
                elsif stepStream = '1' then
                    pointers(0) <= pointers(0) + 1;
                    pointers(1) <= pointers(1) + 1;
                elsif stepOne = '1' and which < 3 then
                    pointers(which) <= pointers(which) + 1;
                end if;
            end if;
        end if;
    end process movePointers;

    pointer0    <= std_logic_vector(pointers(0));
    pointer1    <= std_logic_vector(pointers(1));
    pointer2    <= std_logic_vector(pointers(2));
    lengthValue <= std_logic_vector(heldLength);
end architecture Behavioural;
