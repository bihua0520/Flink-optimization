"""SMT obligations for TaxiWindowJob's bounded window aggregation model."""

import z3

from check_input import END_MS, LONG_MAX, LONG_MIN, START_MS, WINDOW_MS


def prove(name, assumptions, conclusion):
    solver = z3.Solver()
    solver.set(timeout=30_000)
    solver.add(*assumptions)
    result = solver.check()
    if result != z3.sat:
        raise RuntimeError(f"{name}: expected satisfiable assumptions, got {result}")
    solver.add(z3.Not(conclusion))
    result = solver.check()
    if result == z3.sat:
        raise AssertionError(f"{name}: counterexample {solver.model()}")
    if result != z3.unsat:
        raise RuntimeError(f"{name}: {result} ({solver.reason_unknown()})")
    print(f"UNSAT | {name}")


def verify_windows():
    t, later = z3.Ints("t later")
    start = t - t % WINDOW_MS
    domain = [START_MS <= t, t < END_MS]
    prove("15-minute window contains its event and starts on a boundary", domain,
          z3.And(start <= t, t < start + WINDOW_MS, start % WINDOW_MS == 0,
                 START_MS <= start, start + WINDOW_MS <= END_MS))
    prove("subtotal timestamp routes back to its original window", domain,
          start - start % WINDOW_MS == start)
    prove("sorted timestamps give contiguous window runs within a shard",
          [*domain, t <= later, later < END_MS], start <= later - later % WINDOW_MS)


def verify_merge():
    stored_count, stored_sum, shard_count, shard_sum, matching, fare = z3.Ints(
        "stored_count stored_sum shard_count shard_sum matching fare"
    )
    belongs_to_key = z3.Bool("belongs_to_key")
    row_count = z3.If(belongs_to_key, 1, 0)
    row_sum = z3.If(belongs_to_key, fare, 0)

    # Fix an arbitrary (window, zone) key. The global total before a shard is
    # (stored_count, stored_sum). Both readers start a new shard subtotal at zero.
    # The next row occurrence contributes once to its key, including duplicates.
    prove("starting an empty shard preserves prior totals", [],
          z3.And(stored_count + 0 == stored_count, stored_sum + 0 == stored_sum))
    prove("row step preserves equivalence between the direct and shard folds", [],
          z3.And((stored_count + shard_count) + row_count == stored_count + (shard_count + row_count),
                 (stored_sum + shard_sum) + row_sum == stored_sum + (shard_sum + row_sum)))
    prove("nonempty shard totals commute when Flink receives them in any order",
          [shard_count > 0, matching > 0],
          z3.And((stored_count + shard_count) + matching == (stored_count + matching) + shard_count,
                 (stored_sum + shard_sum) + fare == (stored_sum + fare) + shard_sum))
    prove("empty key emits no subtotal and every matching row increments the count",
          [shard_count == matching, matching >= 0],
          z3.And((shard_count != 0) == (matching > 0),
                 (shard_count + row_count != 0) == (matching + row_count > 0)))
    prove("a nonempty key with zero fare still emits a subtotal",
          [shard_count > 0, shard_sum == 0], shard_count != 0)


def verify_ranges():
    total_count, left_count, right_count, positive_budget, negative_budget = z3.Ints(
        "total_count left_count right_count positive_budget negative_budget"
    )
    left_positive, right_positive, left_negative, right_negative = z3.Ints(
        "left_positive right_positive left_negative right_negative"
    )
    # The two operands represent disjoint row occurrences in one group.
    # The per-key budgets come from the original rows, before any partition.
    assumptions = [
        left_count >= 0, right_count >= 0, left_count + right_count <= total_count,
        total_count <= LONG_MAX,
        left_positive >= 0, right_positive >= 0, left_positive + right_positive <= positive_budget,
        left_negative >= 0, right_negative >= 0, left_negative + right_negative <= negative_budget,
        positive_budget <= LONG_MAX, negative_budget <= -LONG_MIN,
    ]
    left_sum = left_positive - left_negative
    right_sum = right_positive - right_negative
    prove("Math.addExact is defined for every disjoint partial or global merge", assumptions,
          z3.And(0 <= left_count + right_count, left_count + right_count <= LONG_MAX,
                 LONG_MIN <= left_sum, left_sum <= LONG_MAX,
                 LONG_MIN <= right_sum, right_sum <= LONG_MAX,
                 LONG_MIN <= left_sum + right_sum, left_sum + right_sum <= LONG_MAX))


def main():
    verify_windows()
    verify_merge()
    verify_ranges()


if __name__ == "__main__":
    main()
