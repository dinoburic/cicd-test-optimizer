"""Held-Karp dynamic programming for the exact optimal open path from START.

Exponential in time and memory (O(n^2 * 2^n)); intended only for small
instances, to provide optimal reference values for optimality-gap evaluation.
"""

import itertools
import time
import random

"""
    Input:
        dists is n x n cost/distance matrix
    Return:
        Tuple of (optimal_cost, path) starting at node 0.
"""
def held_karp(dists):
    n = len(dists)
    if n == 0:
        return 0, []
    if n == 1:
        return 0, [0]
    if any(len(row) != n for row in dists):
        raise ValueError("dists must be a square n x n matrix")

    C = {}

    for k in range(1, n):
        C[(1 << k, k)] = (dists[0][k], 0)

    for subset_size in range(2, n):
        for subset in itertools.combinations(range(1, n), subset_size):
            bits = 0
            for bit in subset:
                bits |= 1 << bit

            for k in subset:
                prev = bits & ~(1 << k)
                res = []
                for m in subset:
                    if m == k:
                        continue
                    res.append((C[(prev, m)][0] + dists[m][k], m))
                C[(bits, k)] = min(res)

    bits = (1 << n) - 2  # All nodes 1..n-1 visited; node 0 is bit 0

    res = []
    for k in range(1, n):
        res.append((C[(bits, k)][0] + dists[k][0], k))
    opt, parent = min(res)

    path = []
    for _ in range(n - 1):
        path.append(parent)
        new_bits = bits & ~(1 << parent)
        _, parent = C[(bits, parent)]
        bits = new_bits

    path.append(0)
    return opt, list(reversed(path))


VALUE_POOL = [30.0, 20.0, 75.0, 10.0, 85.0, 40.0, 5.0, 35.0, 55.0, 25.0, 8.0, 38.0, 3.0, 58.0]

def make_cycle_matrix(n, tour, tour_costs, default_cost=30.0, reverse_cost=None):
    matrix = [[default_cost] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = 0

    for i in range(n):
        u = tour[i]
        v = tour[(i + 1) % n]
        matrix[u][v] = tour_costs[i]
        if reverse_cost is not None and matrix[v][u] == default_cost:
            matrix[v][u] = reverse_cost

    return matrix

def format_matrix(matrix):
    width = max(len(str(val)) for row in matrix for val in row) + 1
    return "\n".join(
        "  [" + ", ".join(str(val).rjust(width) for val in row) + "]"
        for row in matrix
    )

def format_cycle(path):
    if not path:
        return "[]"
    return " -> ".join(str(node) for node in path) + f" -> {path[0]}"

def run_scenario(name, matrix, expected_cost, expected_path, show_matrix=True):
    start = time.perf_counter()
    actual_cost, actual_path = held_karp(matrix)
    elapsed_ms = (time.perf_counter() - start) * 1000

    passed = (actual_cost == expected_cost) and (actual_path == expected_path)

    print("=" * 64)
    print(f"SCENARIO: {name} ({len(matrix)}x{len(matrix)})")
    print("-" * 64)
    if show_matrix:
        print("Input Matrix:")
        print(format_matrix(matrix))
        print()
    print(f"Expected Result : cost={expected_cost}, path={expected_path} ({format_cycle(expected_path)})")
    print(f"Algorithm Output: cost={actual_cost}, path={actual_path} ({format_cycle(actual_path)})")
    print(f"Status          : {'PASS' if passed else 'FAIL'} ({elapsed_ms:.2f} ms)")
    print("=" * 64)
    print()


def generate_random_asymmetric_scenario(n):
    """
    Generates a scenario using ONLY values from the VALUE_POOL.
    """
    # 1. Create a random tour
    nodes = list(range(n))
    optimal_tour = nodes[:]
    random.shuffle(optimal_tour)
    idx = optimal_tour.index(0)
    optimal_tour = optimal_tour[idx:] + optimal_tour[:idx]

    # 2. Calculate the expected cost using only values from the pool
    expected_cost = 0
    tour_costs = []
    for i in range(n):
        cost = random.choice(VALUE_POOL)
        tour_costs.append(cost)
        expected_cost += cost

    # 3. Build the matrix using ONLY values from the pool for noise/background
    matrix = [[random.choice(VALUE_POOL) for _ in range(n)] for _ in range(n)]

    # Set diagonal to 0
    for i in range(n):
        matrix[i][i] = 0

    # 4. Inject the optimal tour
    for i in range(n):
        u = optimal_tour[i]
        v = optimal_tour[(i + 1) % n]
        matrix[u][v] = tour_costs[i]

    return matrix, expected_cost, optimal_tour

def run_all_scenarios():
    # Scenario 1: Symmetric 6x6 - Using values from pool
    tour_6 = [0, 1, 2, 3, 4, 5]
    # Using 20.0 and 30.0 (both in pool)
    m6 = make_cycle_matrix(6, tour_6, [20.0]*6, default_cost=20.0, reverse_cost=20.0)
    run_scenario("Scenario 1 - Symmetric Uniform Cycle", m6, 120.0, tour_6, show_matrix=True)

    # Scenario 2: Asymmetric 8x8 - Using values from pool
    tour_8 = [0, 3, 6, 1, 4, 7, 2, 5]
    # Using 40.0 and 30.0 (both in pool)
    m8 = make_cycle_matrix(8, tour_8, [30.0]*8, default_cost=40.0, reverse_cost=30.0)
    run_scenario("Scenario 2 - Asymmetric Directed Cycle", m8, 240.0, tour_8, show_matrix=True)

    # Scenario 3: Varied 10x10 - Using values from pool
    tour_10 = [0, 2, 4, 6, 8, 9, 7, 5, 3, 1]
    # Costs must be picked from the pool to comply with your rule
    costs_10 = [random.choice(VALUE_POOL) for _ in range(10)]
    expected_cost_10 = sum(costs_10)
    m10 = make_cycle_matrix(10, tour_10, costs_10, default_cost=85.0, reverse_cost=85.0)
    run_scenario("Scenario 3 - Varied Cycle", m10, expected_cost_10, tour_10, show_matrix=True)

def run_advanced_scenarios():
    print("\n" + "="*30)
    print("RUNNING RANDOMIZED ASYMMETRIC TESTS")
    print("Using only values from the provided matrix pool.")
    print("="*30)

    for n in [6, 8, 10]:
        m, cost, path = generate_random_asymmetric_scenario(n)
        run_scenario(f"Random Asymmetric {n}x{n}", m, cost, path)

if __name__ == "__main__":
    run_advanced_scenarios()
    run_all_scenarios()
