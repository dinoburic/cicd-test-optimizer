"""Simulated Annealing metaheuristic with a configurable random seed and cooling schedule."""


import random
import math
import numpy as np
import time

# Calculating the total distance of path with returning to start point.
def calculate_cost(path, matrix):
    total_dist = 0
    n = len(path)
    for i in range(n):
        total_dist += matrix[path[i]][path[(i + 1) % n]]
    return total_dist

# Generating neighbours with swapping places
def get_neighbor(path):
    new_path = list(path)
    idx1, idx2 = random.sample(range(len(path)), 2)
    new_path[idx1], new_path[idx2] = new_path[idx2], new_path[idx1]
    return new_path

# Adapted SA for TSP
def SA_tsp(matrix, start_path, N, T0):
    """
    Inputs:
    matrix: nxn distance matrix
    start_path: initial order from NN algorithm
    N: max iterations
    T0: initial temperature

    Returns:
    The improved route and its cost
    """

    current_path = list(start_path)
    best_path = list(start_path)
    current_cost = calculate_cost(current_path, matrix)
    best_cost = current_cost
    prev_best = current_cost
    T = T0
    eps = 1

    for iteration in range(N):
        neighbor_path = get_neighbor(current_path)
        neighbor_cost = calculate_cost(neighbor_path, matrix)
        delta = neighbor_cost - current_cost

        if delta < 0:
            current_path, current_cost = neighbor_path, neighbor_cost
        else:
            p = math.exp(-delta / T) if T > 0 else 0
            if random.random() < p:
                current_path, current_cost = neighbor_path, neighbor_cost

        if current_cost < best_cost:
            best_cost = current_cost
            best_path = list(current_path)

        # Check if the best cost has stopped changing
        if iteration > N/2 and abs(prev_best - best_cost) < eps:
            break
        prev_best = best_cost

        #Cooling
        if iteration % 50 == 0 and iteration > 0:
            T = T * 0.98

    return best_path, best_cost

if __name__ == "__main__":
    dist_matrix = [
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0]
    ]
    test_start_path = [0, 1, 2, 3]

    path, cost = SA_tsp(dist_matrix, test_start_path, 50000, 100.0)
    print(f"Start Path: {test_start_path}")
    print(f"Best Path: {path}\nMin Cost: {cost}")

