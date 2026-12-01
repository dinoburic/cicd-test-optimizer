#combination of matrix generator with known optimum and tester

import sys
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

try:
    from src.algorithms.nearest_neighbour import nearest_neighbour
    from src.algorithms.or_opt import or_opt
    from src.algorithms.two_opt import two_opt
    from src.algorithms.simulated_annealing import SA_tsp
    from src.algorithms.held_karp import held_karp
except ImportError as e:
    print(f"Error: Ensure all files are in the 'algorithms' folder. {e}")
    sys.exit()

class TestGenerator:
    def __init__(self):
        self.components = {
            'PostgreSQL': {'setup': 20, 'teardown': 5},
            'Redis':      {'setup': 10, 'teardown': 3},
            'Kafka':      {'setup': 30, 'teardown': 10},
            'Selenium':   {'setup': 40, 'teardown': 15},
            'Auth':       {'setup': 15, 'teardown': 5},
            'Storage':    {'setup': 25, 'teardown': 8},
        }
        self.test_profiles = [
            {'name': 'Unit Test',      'prob': 0.30, 'req': [],              'opt': []},
            {'name': 'API Test',       'prob': 0.25, 'req': ['PostgreSQL'], 'opt': ['Redis']},
            {'name': 'Integration',     'prob': 0.20, 'req': ['PostgreSQL'], 'opt': ['Redis', 'Kafka']},
            {'name': 'E2E Test',       'prob': 0.15, 'req': ['PostgreSQL', 'Selenium', 'Auth'], 'opt': []},
            {'name': 'Messaging Test', 'prob': 0.05, 'req': ['Kafka'],       'opt': ['PostgreSQL']},
            {'name': 'Storage Test',   'prob': 0.05, 'req': ['Storage'],     'opt': ['Kafka']}
        ]

    def generate_test_suite(self, n):
        tests = []
        probs = [tp['prob'] for tp in self.test_profiles]
        for i in range(n):
            profile = random.choices(self.test_profiles, weights=probs)[0]
            required_components = set(profile['req'])
            for opt in profile['opt']:
                if random.random() < 0.5:
                    required_components.add(opt)
            tests.append({'id': i, 'type': profile['name'], 'components': required_components})
        return tests

    def calculate_transition_cost(self, test_a, test_b):
        cost = 0
        comps_a, comps_b = test_a['components'], test_b['components']
        for c in comps_a:
            if c not in comps_b: cost += self.components[c]['teardown']
        for c in comps_b:
            if c not in comps_a: cost += self.components[c]['setup']
        return cost

    def create_benchmark_scenario(self, n):
        """Creates an (n+1)x(n+1) matrix with a 'Secret' optimal tour."""
        tests = self.generate_test_suite(n)
        target_tour = list(range(n + 1))
        random.shuffle(target_tour)

        # Build (n+1)x(n+1) matrix
        matrix = np.zeros((n + 1, n + 1))
        for i in range(n + 1):
            for j in range(n + 1):
                if i == j: matrix[i][j] = 0
                else: matrix[i][j] = random.randint(500, 1000)

        # Inject real costs into the secret tour
        # Node 0 is 'START', nodes 1 to n are the tests.
        # We map our tests to indices 1...n in the matrix
        true_cost = 0
        # We add the 'START' node to the tour first to ensure it's included
        # We assume the tour starts at node 0 (the START node)
        # For the purpose of this benchmark, we'll force the tour to start at 0
        # and visit all tests before returning to 0.
        test_indices = [i for i in range(1, n + 1)]
        random.shuffle(test_indices)
        actual_tour = [0] + test_indices + [0]

        for i in range(len(actual_tour) - 1):
            u, v = actual_tour[i], actual_tour[i+1]
            # Use the transition logic between test i and test j
            # If u or v is 0 (START), cost is 0 (nothing to setup/teardown)
            if u == 0 and v != 0:
                cost = 0 # Simplified: START node has no setup cost
            elif u != 0 and v == 0:
                cost = 0 # Simplified: START node has no teardown cost
            else:
                # Map index 1...n to test index 0...n-1
                cost = self.calculate_transition_cost(tests[u-1], tests[v-1])

            matrix[u][v] = cost
            matrix[v][u] = cost # Make it symmetric for the 'secret' path
            true_cost += cost

        return matrix, true_cost, actual_tour

def run_benchmarks():
    gen = TestGenerator()
    test_sizes = [10, 15, 20, 30, 50, 100, 200]
    results = []

    print(f"{'Size':<5} | {'Algo':<15} | {'True Cost':<10} | {'Result Cost':<10} | {'Error %':<8} | {'Time (s)':<8}")
    print("-" * 75)

    for n in test_sizes:
        matrix, true_cost, actual_tour = gen.create_benchmark_scenario(n)

        # --- 2. Nearest Neighbour ---
        start_time = time.time()
        nn_res = nearest_neighbour(matrix)
        nn_time = time.time() - start_time
        nn_path, nn_cost = nn_res.route, nn_res.cost
        nn_err = abs(nn_cost - true_cost) / true_cost * 100
        results.append({'N': n, 'Algo': 'Nearest-Neighbour', 'True': true_cost, 'Res': nn_cost, 'Err': nn_err, 'Time': nn_time})

        # --- 3. OR-Opt ---
        start_time = time.time()
        or_res = or_opt(matrix, initial_route=nn_path)
        or_time = time.time() - start_time
        or_err = abs(or_res.cost - true_cost) / true_cost * 100
        results.append({'N': n, 'Algo': 'Or-Opt', 'True': true_cost, 'Res': or_res.cost, 'Err': or_err, 'Time': or_time})

        # --- 4. Two-Opt ---
        start_time = time.time()
        to_res = two_opt(matrix, initial_route=nn_path)
        to_time = time.time() - start_time
        to_err = abs(to_res.cost - true_cost) / true_cost * 100
        results.append({'N': n, 'Algo': 'Two-Opt', 'True': true_cost, 'Res': to_res.cost, 'Err': to_err, 'Time': to_time})

        # --- 5. SA ---
        sa_trials = 3
        sa_costs = []
        sa_times = []
        for _ in range(sa_trials):
            start_time = time.time()
            _, cost = SA_tsp(matrix, nn_path, n*1000, 100.0)
            sa_costs.append(cost)
            sa_times.append(time.time() - start_time)
        avg_sa_cost = sum(sa_costs) / len(sa_costs)
        avg_sa_time = sum(sa_times) / len(sa_times)
        avg_sa_err = abs(avg_sa_cost - true_cost) / true_cost * 100
        results.append({'N': n, 'Algo': 'SA (Avg)', 'True': true_cost, 'Res': avg_sa_cost, 'Err': avg_sa_err, 'Time': avg_sa_time})

    # Print Results
    for r in results:
        print(f"{r['N']:<5} | {r['Algo']:<15} | {r['True']:<10.1f} | {r['Res']:<10.1f} | {r['Err']:<8.2f}% | {r['Time']:<8.3f}")

    return results # IMPORTANT: Return the results list

def plot_results(results):
    df = pd.DataFrame(results)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Total Cost vs Matrix Size
    sns.lineplot(data=df, x='N', y='Res', hue='Algo', marker='o', ax=axes[0])
    axes[0].set_title('Total Path Cost vs Matrix Size')
    axes[0].set_ylabel('Resulting Cost')
    axes[0].set_xlabel('Matrix Size (N)')

    # Plot 2: Error % vs Matrix Size
    sns.lineplot(data=df, x='N', y='Err', hue='Algo', marker='s', ax=axes[1])
    axes[1].set_title('Accuracy: Error % vs Matrix Size')
    axes[1].set_ylabel('Error Percentage (%)')
    axes[1].set_xlabel('Matrix Size (N)')

    plt.tight_layout()

    # Save the plot to a file to avoid the FigureCanvasAgg error
    plt.savefig("algorithm_benchmark_plots.png", dpi=300)
    print("\n[INFO] Plots saved as 'algorithm_benchmark_plots.png'")

if __name__ == "__main__":
    final_results = run_benchmarks()
    plot_results(final_results)
