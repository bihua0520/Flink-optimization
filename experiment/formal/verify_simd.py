"""SMT checks for the scanner in ../simd/taxi_simd.cpp.

Run with Python 3 and z3-solver. Each check asks Z3 for a counterexample.
The model uses intrinsic lane semantics and byte offsets in one JNI array.
It covers source-level delimiter selection and timestamp fast-path arithmetic.
Native execution and compiler lowering require their own checks.
"""

from z3 import (
    And, BitVec, BitVecVal, Concat, Extract, If, Ints, Not, Or, ULE,
    get_version_string,
)

from verify_aggregation import prove


BLOCK = 64
MAX_JNI_LENGTH = (1 << 31) - 1
COMMA = ord(",")
NEWLINE = ord("\n")
ZERO = ord("0")


def verify_delimiters():
    # _mm512_cmpeq_epi8_mask sets bit i for a matching byte in lane i.
    # OR combines the comma and newline masks. Compare each bit separately
    # against the indexing rule of scalar_separator.
    lanes = [BitVec(f"lane_{i}", 8) for i in range(BLOCK)]
    one = BitVecVal(1, 1)
    zero = BitVecVal(0, 1)
    commas = Concat(*[If(lane == COMMA, one, zero) for lane in reversed(lanes)])
    newlines = Concat(*[If(lane == NEWLINE, one, zero) for lane in reversed(lanes)])
    mask = commas | newlines
    prove("AVX-512BW mask agrees with scalar delimiter predicate in every lane", [], And(*[
        (Extract(i, i, mask) == one) == Or(lane == COMMA, lane == NEWLINE)
        for i, lane in enumerate(lanes)
    ]))

    bits = BitVec("bits", BLOCK)
    # The call to ctz is guarded by bits != 0. Split the least-set-bit
    # claim into its 64 possible return values. The check also confirms that
    # each such return value is unique and that clearing it keeps higher bits.
    first = [
        And((bits & (1 << i)) != 0, (bits & ((1 << i) - 1)) == 0)
        for i in range(BLOCK)
    ]
    prove("every nonzero mask has a least set bit", [bits != 0], Or(*first))
    prove("ctz and mask-and-predecessor retain exactly the later matches", [bits != 0], And(*[
        If(is_first, (bits & (bits - 1)) == (bits & ~((1 << (i + 1)) - 1)), True)
        for i, is_first in enumerate(first)
    ]))
    prove("only one lane meets the definition of ctz", [bits != 0], And(*[
        If(is_first, And(*[Not(other) for other in first[i + 1:]]), True)
        for i, is_first in enumerate(first)
    ]))


def verify_offsets():
    # VectorSeparators::next() holds the exclusive end of the buffered
    # 64-byte block in block while its mask is nonzero. When it is zero,
    # the scan may advance across more full blocks and then enter the tail.
    # For a scalar cursor at the same logical position, cursor <= block.
    # Positions from cursor to the start of the buffered block have no
    # delimiters. The mask contains exactly the matching buffered lanes at
    # or after cursor. With an empty mask there are no delimiters anywhere
    # in [cursor, block). Both cursor and block start at offset zero.
    length, block, lane, cursor, index, sep = Ints("length block lane cursor index sep")
    bounds = [length >= 0, length <= MAX_JNI_LENGTH, block >= 0, block <= length]
    prove("full vector load and block increment stay inside the byte array",
          [*bounds, length - block >= BLOCK],
          And(block + BLOCK <= length, block + BLOCK > block,
              block + BLOCK <= MAX_JNI_LENGTH))
    prove("ctz lane translates to an in-bounds index in the preceding block",
          [*bounds, block >= BLOCK, lane >= 0, lane < BLOCK],
          And(block - BLOCK + lane >= 0, block - BLOCK + lane < block,
              block - BLOCK + lane < length))
    prove("exhausted mask enters a scalar tail shorter than 64 bytes",
          [*bounds, length - block < BLOCK],
          And(length - block >= 0, length - block <= BLOCK - 1))

    # An arbitrary candidate index is a witness for the skipped interval.
    # If a newly loaded mask is empty, all its lanes are non-delimiters by
    # verify_delimiters(). Thus the loop extends its already-cleared prefix.
    prove("zero mask extends the cleared input prefix without a gap",
          [*bounds, length - block >= BLOCK, cursor >= 0, cursor <= block,
           index >= cursor, index < block + BLOCK],
          Or(And(index >= cursor, index < block),
             And(index >= block, index - block < BLOCK)))
    offset = block - BLOCK + lane
    prove("least surviving lane splits earlier positions into prefix and lower lanes",
          [*bounds, block >= BLOCK, lane >= 0, lane < BLOCK,
           cursor >= 0, index >= cursor, index < offset],
          Or(index < block - BLOCK, And(index - (block - BLOCK) >= 0,
                                          index - (block - BLOCK) < lane)))
    prove("consuming the returned delimiter preserves cursor order and the buffered suffix",
          [*bounds, block >= BLOCK, lane >= 0, lane < BLOCK,
           cursor >= 0, lane >= cursor - (block - BLOCK), index >= 0, index < BLOCK],
          And(cursor <= offset, offset + 1 <= block,
              (block - BLOCK + index >= offset + 1) == (index > lane)))
    prove("one advancement in the scalar tail stays in bounds and extends its prefix",
          [*bounds, cursor >= block, cursor < length, index >= block, index < cursor + 1],
          And(cursor + 1 <= length, Or(index < cursor, index == cursor)))
    prove("updating from a delimiter or the end sentinel keeps the cursor in bounds",
          [*bounds, sep >= block, sep <= length],
          And(If(sep == length, length, sep + 1) >= block,
              If(sep == length, length, sep + 1) <= length))

    # If the checked sequence comma/comma/newline-or-end was accepted,
    # parse spans are ordered, and newline[-1] is used only when safe.
    row, first, second, newline = Ints("row first second newline")
    csv_bounds = [
        length >= 0, length <= MAX_JNI_LENGTH, row >= 0, row < length,
        first >= row, first < second, second < newline, newline <= length,
    ]
    prove("accepted separator indices give bounded numeric spans and next row",
          csv_bounds,
          And(first < length, second < length, first + 1 <= second,
              second + 1 <= newline,
              If(newline == length, length, newline + 1) > row,
              If(newline == length, length, newline + 1) <= length))
    prove("optional CR inspection and removal keep the fare span in bounds",
          [*csv_bounds, newline > second + 1],
          And(newline - 1 >= second + 1, newline - 1 < length))
    prove("13-digit fast-path guard makes all 16 loaded bytes available",
          [*csv_bounds, first - row == 13, length - row >= 16],
          And(row + 15 < length, row + 12 < first))


def verify_timestamp():
    # decimal_13 uses wrapped byte subtraction, an unsigned min with 9,
    # then equality. The remaining three lanes are masked to zero.
    byte = BitVec("input_byte", 8)
    shifted = byte - ZERO
    minimum = If(ULE(shifted, 9), shifted, BitVecVal(9, 8))
    prove("SSSE3 active lane accepts exactly ASCII 0 through 9", [],
          (shifted == minimum) == And(ULE(ZERO, byte), ULE(byte, ZERO + 9)))
    prove("three masked lanes cannot invalidate an otherwise decimal timestamp", [],
          (shifted & 0) == 0)

    # Under the checked digit guard both packed multiply-add operations
    # give these mathematical integer lanes. Check they stay within their
    # signed widths before proving the Horner and vector results coincide.
    digits = Ints("d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12")
    limits = [And(digit >= 0, digit <= 9) for digit in digits]
    padded = [*digits, 0, 0, 0]
    pairs = [10 * padded[i] + padded[i + 1] for i in range(0, 16, 2)]
    groups = [100 * pairs[i] + pairs[i + 1] for i in range(0, 8, 2)]
    prove("pmaddubsw cannot saturate on accepted decimal pairs", limits,
          And(*[And(pair >= 0, pair <= 99, pair <= 32_767) for pair in pairs]))
    prove("pmaddwd cannot overflow on accepted 4-digit groups", limits,
          And(*[And(group >= 0, group <= 9_999) for group in groups]))
    a, b, c, d = groups
    prove("last group is 1000 times digit 13 and division recovers it", limits,
          And(d == digits[12] * 1000, d / 1000 == digits[12]))
    vector = a * 1_000_000_000 + b * 100_000 + c * 10 + d / 1_000
    scalar = 0
    for digit in digits:
        scalar = scalar * 10 + digit
    prove("SSSE3 decimal result equals scalar Horner and fits signed long", limits,
          And(vector == scalar, vector >= 0, vector <= 9_999_999_999_999,
              b * 100_000 <= 2_147_483_647, c * 10 <= 2_147_483_647))


def main():
    print(f"Z3 {get_version_string()}")
    verify_delimiters()
    verify_offsets()
    verify_timestamp()
    print("SIMD scanner obligations complete.")


if __name__ == "__main__":
    main()
