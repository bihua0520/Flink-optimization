"""Check arithmetic obligations for the CUDA shard aggregation model.

The byte-partition model assumes valid LF-delimited records (also allowing CRLF
and a last line without LF). Each parser invocation advances to the next row
start or EOF. Its thread skips an initial partial row and processes every row
starting before its chunk end. The checks cover row-start ownership under that
parser contract.

The atomic model assumes per-address linearization of the low-word adds and
completion of every corresponding high-word and count add before host readback.
The high-word adds may complete in a different order from the low-word adds.
"""

from z3 import And, If, Int, Ints

from check_input import LONG_MIN, MAX_JAVA_ARRAY_LENGTH, MAX_WINDOWS, MAX_ZONE, WINDOW_MS
from verify_aggregation import prove


BYTES_PER_THREAD = 64
THREADS_PER_BLOCK = 256
INT64_SIGN_BIT = -LONG_MIN
UINT64_MODULUS = 1 << 64


def verify_chunk_ownership() -> None:
    length, row_start, candidate = Ints("length row_start candidate")
    assumptions = [0 < length, length <= MAX_JAVA_ARRAY_LENGTH, 0 <= row_start, row_start < length]
    bytes_per_block = BYTES_PER_THREAD * THREADS_PER_BLOCK
    block_count = (length - 1) / bytes_per_block + 1
    thread = row_start / BYTES_PER_THREAD
    chunk_start = thread * BYTES_PER_THREAD
    chunk_end = If(chunk_start + BYTES_PER_THREAD < length, chunk_start + BYTES_PER_THREAD, length)
    prove(
        "CUDA row start belongs to an active byte chunk",
        assumptions,
        And(0 <= thread, thread < block_count * THREADS_PER_BLOCK, chunk_start <= row_start, row_start < chunk_end),
    )

    candidate_start = candidate * BYTES_PER_THREAD
    prove(
        "CUDA row start cannot belong to another byte chunk",
        [*assumptions, 0 <= candidate, candidate_start <= row_start, row_start < candidate_start + BYTES_PER_THREAD],
        candidate == thread,
    )


def verify_group_address() -> None:
    timestamp, first_window, relative_window, windows, zone = Ints(
        "timestamp first_window relative_window windows zone"
    )
    truncating_quotient = If(timestamp >= 0, timestamp / WINDOW_MS, -((-timestamp) / WINDOW_MS))
    truncating_remainder = timestamp - truncating_quotient * WINDOW_MS
    cuda_window = truncating_quotient - If(truncating_remainder < 0, 1, 0)
    prove("CUDA window number equals floor division", [], cuda_window == timestamp / WINDOW_MS)

    assumptions = [
        1 <= windows, windows <= MAX_WINDOWS,
        0 <= relative_window, relative_window < windows,
        1 <= zone, zone <= MAX_ZONE,
    ]
    cells = windows * MAX_ZONE
    slot = relative_window * MAX_ZONE + zone
    cell = slot - 1
    decoded_window = first_window + cell / MAX_ZONE
    decoded_zone = cell % MAX_ZONE + 1
    prove(
        "CUDA dense group slot bypasses the error sentinel and decodes to the same key",
        assumptions,
        And(1 <= slot, slot <= cells, cells * 4 <= MAX_JAVA_ARRAY_LENGTH,
            decoded_window == first_window + relative_window, decoded_zone == zone),
    )


def verify_atomics() -> None:
    low, high, fare = Ints("low high fare")
    word = UINT64_MODULUS
    sign = INT64_SIGN_BIT
    assumptions = [0 <= low, low < word, -sign <= fare, fare < sign]
    amount = If(fare < 0, fare + word, fare)
    carry = If(low > (word - 1) - amount, 1, 0)
    low_after = (low + amount) % word
    high_delta = carry - If(fare < 0, 1, 0)
    high_after = high + high_delta
    prove(
        "CUDA low-word atomic add and high-word increment encode exact signed fare addition",
        assumptions,
        And(0 <= amount, amount < word, 0 <= low_after, low_after < word,
            -1 <= high_delta, high_delta <= 1,
            high_after * word + low_after == high * word + low + fare),
    )

    # Independent high/count bounds apply to prefixes in their own atomic
    # orders. The shard has at most INT32_MAX bytes and at most one row
    # start per byte. Each processed row contributes <= 1 add to either word.
    processed, total_rows, delta = Ints("processed total_rows delta")
    prove(
        "CUDA count and high word stay representable at every atomic prefix",
        [0 <= processed, processed < total_rows, total_rows <= MAX_JAVA_ARRAY_LENGTH,
         -processed <= high, high <= processed, -1 <= delta, delta <= 1],
        And(1 <= processed + 1, processed + 1 <= MAX_JAVA_ARRAY_LENGTH,
            -(processed + 1) <= high + delta, high + delta <= processed + 1),
    )

    # Adding each carry correction exactly once gives the same high word
    # in either order. Addition's associativity then covers arbitrary reordering.
    later_delta = Int("later_delta")
    prove(
        "CUDA high-word corrections can be applied in a different order",
        [],
        (high + delta) + later_delta == (high + later_delta) + delta,
    )

    fits_signed_long = high == If(low >= sign, -1, 0)
    represented = high * word + low
    decoded = If(low >= sign, low - word, low)
    prove(
        "CUDA output high-word guard accepts exactly signed 64-bit totals",
        [0 <= low, low < word],
        fits_signed_long == And(-sign <= represented, represented < sign),
    )
    prove(
        "CUDA guarded output decodes the signed fare total",
        [0 <= low, low < word, fits_signed_long],
        decoded == represented,
    )


def main() -> None:
    verify_chunk_ownership()
    verify_group_address()
    verify_atomics()


if __name__ == "__main__":
    main()
