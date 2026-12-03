library ieee;
use ieee.std_logic_1164.all;

entity Decoder is
    port(
        instruction             : in std_logic_vector(15 downto 0);
        opcode                  : out std_logic_vector(3 downto 0);
        firstRegisterSelect     : out std_logic_vector(1 downto 0);
        secondRegisterSelect    : out std_logic_vector(1 downto 0);
        functionCode            : out std_logic_vector(3 downto 0);
        smallNumber             : out std_logic_vector(7 downto 0);
        bigNumber               : out std_logic_vector(11 downto 0);
        tableNumber             : out std_logic_vector(5 downto 0);
        pointerSelect           : out std_logic;
        incrementPointer        : out std_logic;
        useStorePointer         : out std_logic;
        lengthMode              : out std_logic;
        variableShift           : out std_logic;
        haltRequested           : out std_logic;
        isInput                 : out std_logic;
        isOutput                : out std_logic;
        isLookup                : out std_logic;
        isTransmit              : out std_logic;
        isRandom                : out std_logic;
        isNormalise             : out std_logic;
        isReceive               : out std_logic;
        isLoadNumber            : out std_logic;
        isALUJob                : out std_logic;
        isMovePointer           : out std_logic;
        isLoadMemory            : out std_logic;
        isStoreMemory           : out std_logic;
        isMultiply              : out std_logic;
        isAccumulatorJob        : out std_logic;
        isMac                   : out std_logic;
        isRequantise            : out std_logic;
        isSetPointer0           : out std_logic;
        isSetPointer1           : out std_logic;
        isJump                  : out std_logic;
        isBranchIfZero          : out std_logic;
        isBranchIfNotZero       : out std_logic;
        isDecrementJump         : out std_logic;
        writesRegister          : out std_logic
    );
end entity Decoder;

architecture Behavioural of Decoder is
    signal op       : std_logic_vector(3 downto 0);
    signal fn       : std_logic_vector(3 downto 0);
    signal system   : std_logic;
begin
    op      <= instruction(15 downto 12);
    fn      <= instruction(3 downto 0);
    system  <= '1' when op = "0000" else '0';

    opcode                  <= op;
    firstRegisterSelect     <= instruction(11 downto 10);
    secondRegisterSelect    <= instruction(9 downto 8);
    functionCode            <= fn;
    smallNumber             <= instruction(7 downto 0);
    bigNumber               <= instruction(11 downto 0);
    tableNumber             <= instruction(9 downto 4);
    pointerSelect           <= instruction(9);
    incrementPointer        <= instruction(8);
    useStorePointer         <= instruction(7);
    lengthMode              <= instruction(8);
    variableShift           <= instruction(8);

    haltRequested   <= '1' when system = '1' and fn = "0001" else '0';
    isInput         <= '1' when system = '1' and fn = "0010" else '0';
    isOutput        <= '1' when system = '1' and fn = "0011" else '0';
    isLookup        <= '1' when system = '1' and fn = "0100" else '0';
    isTransmit      <= '1' when system = '1' and fn = "0101" else '0';
    isRandom        <= '1' when system = '1' and fn = "0110" else '0';
    isNormalise     <= '1' when system = '1' and fn = "0111" else '0';
    isReceive       <= '1' when system = '1' and fn = "1000" else '0';

    isLoadNumber        <= '1' when op = "0001" else '0';
    isALUJob            <= '1' when op = "0010" else '0';
    isMovePointer       <= '1' when op = "0011" else '0';
    isLoadMemory        <= '1' when op = "0100" else '0';
    isStoreMemory       <= '1' when op = "0101" else '0';
    isMultiply          <= '1' when op = "0110" else '0';
    isAccumulatorJob    <= '1' when op = "0111" else '0';
    isMac               <= '1' when op = "1000" else '0';
    isRequantise        <= '1' when op = "1001" else '0';
    isSetPointer0       <= '1' when op = "1010" else '0';
    isSetPointer1       <= '1' when op = "1011" else '0';
    isJump              <= '1' when op = "1100" else '0';
    isBranchIfZero      <= '1' when op = "1101" else '0';
    isBranchIfNotZero   <= '1' when op = "1110" else '0';
    isDecrementJump     <= '1' when op = "1111" else '0';

    writesRegister  <= '1' when op = "0001" or op = "0010" or op = "0100" or op = "1001"
                             or (system = '1' and (fn = "0010" or fn = "0100" or fn = "0110"
                                                    or fn = "0111" or fn = "1000"))
                             else '0';
end architecture Behavioural;
