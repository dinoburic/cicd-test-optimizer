"""Held-Karp dynamic programming for the exact optimal open path from START.

Exponential in time and memory (O(n^2 * 2^n)); intended only for small
instances, to provide optimal reference values for optimality-gap evaluation.
"""

import itertools
import time
import random

def held_karp(dists):
    """
    Solve the Traveling Salesman Problem using the Held-Karp algorithm.


    Args:
        dists: Square n x n cost/distance matrix (list of lists of numbers).


    Returns:
        Tuple of (optimal_cost, path) starting at node 0.
    """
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


#Testiranje

def make_cycle_matrix(n, tour, tour_costs, default_cost=100, reverse_cost=None):
    """
    Build an n x n matrix where tour has exact given edge costs
    for tour[i] -> tour[(i + 1) % n], and other edges use default_cost.
    """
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

    passed = (actual_cost, actual_path) == (expected_cost, expected_path)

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


#Osnovni testni scenariji
def run_all_scenarios():
    # Scenario 1: Symmetric 6x6
    tour_6 = [0, 1, 2, 3, 4, 5]
    m6 = make_cycle_matrix(6, tour_6, [2] * 6, default_cost=20, reverse_cost=20)
    run_scenario("Scenario 1 - Symmetric Uniform Cycle", m6, 12, tour_6, show_matrix=True)


    # Scenario 2: Asymmetric 8x8
    tour_8 = [0, 3, 6, 1, 4, 7, 2, 5]
    m8 = make_cycle_matrix(8, tour_8, [3] * 8, default_cost=50, reverse_cost=40)
    run_scenario("Scenario 2 - Asymmetric Directed Cycle", m8, 24, tour_8, show_matrix=True)


    # Scenario 3: Symmetric 10x10 with varied edge costs
    tour_10 = [0, 2, 4, 6, 8, 9, 7, 5, 3, 1]
    costs_10 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    m10 = make_cycle_matrix(10, tour_10, costs_10, default_cost=80, reverse_cost=80)
    run_scenario("Scenario 3 - Symmetric Varied Cycle", m10, 55, tour_10, show_matrix=True)


    # Scenario 4: Symmetric 12x12 larger benchmark
    tour_12 = list(range(12))
    m12 = make_cycle_matrix(12, tour_12, [5] * 12, default_cost=100, reverse_cost=100)
    run_scenario("Scenario 4 - Symmetric 12x12 Benchmark", m12, 60, tour_12, show_matrix=True)

#Napredniji testni scenariji sa nasteljenim optimalnim putem
def generate_random_asymmetric_scenario(n, min_edge_val=1, max_edge_val=10, noise_multiplier=10):
    """
    Generates a random asymmetric matrix where a random tour is guaranteed
    to be the optimal solution.
    """
    # 1. Create a random tour (the 'ground truth')
    nodes = list(range(n))
    optimal_tour = nodes[:]
    random.shuffle(optimal_tour)
    # Ensure it starts with 0 for consistency in testing
    idx = optimal_tour.index(0)
    optimal_tour = optimal_tour[idx:] + optimal_tour[:idx]

    # 2. Calculate the expected cost of this tour
    expected_cost = 0
    tour_costs = []
    for i in range(n):
        u = optimal_tour[i]
        v = optimal_tour[(i + 1) % n]
        cost = random.randint(min_edge_val, max_edge_val)
        tour_costs.append(cost)
        expected_cost += cost

    # 3. Build the matrix
    # Initialize with high 'noise' values
    matrix = [[random.randint(max_edge_val * noise_multiplier, max_edge_val * noise_multiplier + 50)
               for _ in range(n)] for _ in range(n)]

    # Set diagonal to 0
    for i in range(n):
        matrix[i][i] = 0

    # 4. Inject the optimal tour into the matrix (making it asymmetric)
    for i in range(n):
        u = optimal_tour[i]
        v = optimal_tour[(i + 1) % n]
        matrix[u][v] = tour_costs[i]

    return matrix, expected_cost, optimal_tour

def run_advanced_scenarios():
    print("\n" + "="*30)
    print("RUNNING RANDOMIZED ASYMMETRIC TESTS")
    print("="*30)

    # Test 1: Small Asymmetric (6x6)
    n1 = 6
    m1, cost1, path1 = generate_random_asymmetric_scenario(n1)
    run_scenario(f"Random Asymmetric {n1}x{n1}", m1, cost1, path1)

    # Test 2: Medium Asymmetric (8x8)
    n2 = 8
    m2, cost2, path2 = generate_random_asymmetric_scenario(n2)
    run_scenario(f"Random Asymmetric {n2}x{n2}", m2, cost2, path2)

    # Test 3: Large Asymmetric (10x10)
    # Note: 10x10 is approaching the limit of Held-Karp speed
    n3 = 10
    m3, cost3, path3 = generate_random_asymmetric_scenario(n3)
    run_scenario(f"Random Asymmetric {n3}x{n3}", m3, cost3, path3)

if __name__ == "__main__":
    # To run your original tests:
    # run_all_scenarios()

    # To run the new randomized ones:
    run_advanced_scenarios()
