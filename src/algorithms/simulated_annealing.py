"""Simulated Annealing metaheuristic with a configurable random seed and cooling schedule."""

"""
Start code (SA algorithm for finding minimum field inside grid):
#Zadatak 1
#Implementirati algoritam simuliranog hlađenja za traženje minimuma kriterijalne funkcije f kroz
#funkciju koja treba biti oblika SA(f, opseg, x0, delta_x, N, eps, T0), pri čemu su:
#• opseg – opseg pretraživanja problemskog prostora,
#• x0 – početna tačka pretraživanja,
#• delta_x – veličina koraka diskretizacije problemskog prostora,
#• N – maksimalan broj iteracija,
#• eps – minimalna promjena po vrijednosti funkcije između dvije sukcesivne iteracije,
#• T0 – početna temperatura.
import random
import math

def SA(f, opseg, x0, delta_x, N, eps, T0):
  x = list(x0)
  x_zvijezda = list(x)
  T = T0
  n = len(x0)

  for iter in range(N):
    v = f(x)

    #Pomjeranje nasumicno
    i = random.randint(0, n - 1)
    if (random.random() < 0.5): korak = delta_x
    else: korak = -delta_x

    x_prim = list(x)
    x_prim[i] += korak

    #Da li je novi susjed unutar opsega
    if(opseg[i][0] <= x_prim[i] <= opseg[i][1]):
      v_prim = f(x_prim)
      v_prethodno = v
      prihvaceno = False

      #Uslov prelaza (Minimizacija: v' < v ili uz vjerovatnoću p)
      if v_prim < v:
        x = list(x_prim)
        v = v_prim
        prihvaceno = True

      else:
        #Sa vjerovatnoćom
        if T > 0:
          p = math.exp(-abs(v - v_prim) / T)
          if (random.random() < p):
            x = list(x_prim)
            v = v_prim
            prihvaceno = True

      if f(x) < f(x_zvijezda):
        x_zvijezda = list(x)

      #print("Iteracija: ", iter)

      if prihvaceno and abs(v - v_prethodno) < eps:
        break

    #Hladjenje za 1% po iteraciji)
    if(iter%50==0):
      T = T * 0.97

  return x_zvijezda
"""

import random
import math

import random
import math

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
def SA_tsp(matrix, N, T0):
    """
    Inputs:
    matrix: nxn distance matrix
    N: max iterations
    T0: initial temperature
    """
    # --- ADJUSTMENTS MADE HERE ---
    n = len(matrix)
    current_path = list(range(n)) # Automatically creates [0, 1, 2... n-1]
    best_path = list(current_path)
    eps = 1                  # Defined inside as a fixed value
    # -----------------------------

    current_cost = calculate_cost(current_path, matrix)
    best_cost = current_cost
    T = T0

    for iteration in range(N):
        # 1. Generate a neighbor (Swap move)
        neighbor_path = get_neighbor(current_path)
        neighbor_cost = calculate_cost(neighbor_path, matrix)

        # 2. Calculate acceptance probability
        delta = neighbor_cost - current_cost

        if delta < 0:
            # Move is better
            current_path = neighbor_path
            current_cost = neighbor_cost
            accept = True
        else:
            # Move is worse, accept with probability p
            p = math.exp(-delta / T) if T > 0 else 0
            if random.random() < p:
                current_path = neighbor_path
                current_cost = neighbor_cost
                accept = True
            else:
                accept = False

        # 3. Keep track of the best solution found so far
        if current_cost < best_cost:
            best_cost = current_cost
            best_path = list(current_path)

        # 4. Check convergence
        if abs(current_cost - best_cost) < eps and iteration > N/2:
            break

        # 5. Cooling schedule
        if iteration % 50 == 0 and iteration > 0:
            T = T * 0.97

    return best_path, best_cost

# --- TEST CASE ---
if __name__ == "__main__":
    # Example 4x4 distance matrix
    dist_matrix = [
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0]
    ]

    # Parameters
    max_iter = 5000
    temp = 100.0

    # Now calling with ONLY the 3 requested arguments
    best_path, min_cost = SA_tsp(dist_matrix, max_iter, temp)

    print(f"Best Path: {best_path}")
    print(f"Minimum Cost: {min_cost}")
