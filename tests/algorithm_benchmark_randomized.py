#combination of matrix generator with unknown optimum and tester
from src.algorithms.nearest_neighbour import nearest_neighbour
from src.algorithms.or_opt import or_opt
from src.algorithms.two_opt import two_opt
from src.algorithms.simulated_annealing import SA_tsp
from src.algorithms.held_karp import held_karp

import time
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import seaborn as sns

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

    def build_cost_matrix(self, n):
        tests = self.generate_test_suite(n)
        start_node = {'id': 'START', 'type': 'START', 'components': set()}
        all_nodes = [start_node] + tests
        num_nodes = len(all_nodes)
        matrix = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j: matrix[i][j] = 0
                else: matrix[i][j] = self.calculate_transition_cost(all_nodes[i], all_nodes[j])
        return matrix

class BenchmarkSuite:
    def __init__(self, generator):
        self.gen = generator
        self.results = []

    def run(self, sizes):
        for n in sizes:
            matrix = self.gen.build_cost_matrix(n)
            current_run_results = []
            print(f"Running benchmark for size n={n}...")

            # 1. Nearest Neighbour (Base for local searches)
            try:
                t0 = time.time()
                nn_res = nearest_neighbour(matrix)
                current_run_results.append({'algo': 'NN', 'cost': nn_res.cost, 'time': time.time() - t0})
                nn_route = nn_res.route
            except Exception as e:
                print(f"  Error in NN: {e}")
                nn_route = None

            # Only run optimization algorithms if NN succeeded
            if nn_route is not None:
                # 2. OR-Opt
                try:
                    t0 = time.time()
                    or_res = or_opt(matrix, nn_route)
                    current_run_results.append({'algo': 'OR-Opt', 'cost': or_res.cost, 'time': time.time() - t0})
                except Exception as e: print(f"  Error in OR-Opt: {e}")

                # 3. Two-Opt
                try:
                    t0 = time.time()
                    to_res = two_opt(matrix, nn_route)
                    current_run_results.append({'algo': 'Two-Opt', 'cost': to_res.cost, 'time': time.time() - t0})
                except Exception as e: print(f"  Error in Two-Opt: {e}")

                # 4. Simulated Annealing
                try:
                    t0 = time.time()
                    _, sa_cost = SA_tsp(matrix, nn_route, n*1000, 100.0)
                    current_run_results.append({'algo': 'SA', 'cost': sa_cost, 'time': time.time() - t0})
                except Exception as e: print(f"  Error in SA: {e}")

            # 5. Held-Karp (EXACT - ONLY FOR VERY SMALL n)
            if n <= 12: # Held-Karp is extremely slow, don't run it for n > 12
                try:
                    t0 = time.time()
                    hk_res = held_karp(matrix) # Assumes returns object with .cost
                    current_run_results.append({'algo': 'Held-Karp', 'cost': hk_res.cost, 'time': time.time() - t0})
                except Exception as e: print(f"  Error in Held-Karp: {e}")

            if not current_run_results:
                continue

            # Calculate RELATIVE ERROR based on the best algorithm found in this specific size/run
            best_cost_in_run = min(item['cost'] for item in current_run_results)

            for res in current_run_results:
                rel_error = ((res['cost'] - best_cost_in_run) / best_cost_in_run) * 100
                self.results.append({
                    'Size': n,
                    'Algorithm': res['algo'],
                    'Cost': res['cost'],
                    'Rel_Error_Pct': max(0, rel_error),
                    'Time_Sec': res['time']
                })

    def plot_results(self):
        if not self.results:
            print("No results to plot.")
            return

        df = pd.DataFrame(self.results)
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        # Plot 1: Cost vs Matrix Size
        # Using log scale for Y if the cost differences are massive
        sns.lineplot(data=df, x='Size', y='Cost', hue='Algorithm', marker='o', ax=axes[0])
        axes[0].set_title('Total Path Cost per Algorithm')
        axes[0].set_ylabel('Cost')
        # axes[0].set_yscale('log') # Uncomment this if costs differ by orders of magnitude

        # Plot 2: Error % vs Matrix Size
        # We use a log scale for Error here because NN error might be 1000% and SA might be 0.1%
        sns.lineplot(data=df, x='Size', y='Rel_Error_Pct', hue='Algorithm', marker='s', ax=axes[1])
        axes[1].set_title('Algorithm Accuracy (Relative to Best Found)')
        axes[1].set_ylabel('Relative Error (%)')
        axes[1].set_yscale('log') # IMPORTANT: Makes the difference visible

        plt.tight_layout()
        plt.savefig("algorithm_benchmark_plots.png", dpi=300)
        print("\nPlots saved to algorithm_benchmark_plots.png")

if __name__ == "__main__":
    gen = TestGenerator()
    benchmark = BenchmarkSuite(gen)

    # Reduced size for testing, Held-Karp will only run for very small sizes
    sizes = [5, 8, 10, 15, 20, 30, 50, 100, 200]

    benchmark.run(sizes)

    df_final = pd.DataFrame(benchmark.results)
    print("\n--- Final Benchmark Data ---")
    print(df_final.pivot(index='Size', columns='Algorithm', values='Rel_Error_Pct'))

    benchmark.plot_results()
