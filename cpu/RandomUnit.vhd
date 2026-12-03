library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity RandomUnit is
    port(
        clock       : in std_logic;
        reset       : in std_logic;
        clockEnable : in std_logic;
        seed        : in std_logic_vector(7 downto 0);
        advance     : in std_logic;
        nextByte    : out std_logic_vector(7 downto 0)
    );
end entity RandomUnit;

architecture Behavioural of RandomUnit is
    function eightSteps(state : std_logic_vector(31 downto 0)) return std_logic_vector is
        variable s          : std_logic_vector(31 downto 0) := state;
        variable feedback   : std_logic;
    begin
        for g in 1 to 8 loop
            feedback := s(0) xor s(10) xor s(30) xor s(31);
            s := feedback & s(31 downto 1);
        end loop;
        return s;
    end function;
    signal state    : std_logic_vector(31 downto 0) := x"ACE1ACE1";
    signal stepped  : std_logic_vector(31 downto 0);
begin
    stepped <= eightSteps(state);

    keepState : process (clock)
    begin
        if rising_edge(clock) then
            if reset = '1' then
                state <= x"ACE1ACE1" xor (x"000000" & seed);
            elsif clockEnable = '1' and advance = '1' then
                state <= stepped;
            end if;
        end if;
    end process keepState;

    nextByte <= stepped(31 downto 24);
end architecture Behavioural;
