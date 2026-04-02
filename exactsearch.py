import os
import itertools
import numpy as np

# =========================
# LOAD DATASET
# =========================
def load_dataset(test_id, folder="dataset"):
    filename = f"{folder}/{test_id:02d}.txt"

    with open(filename, "r") as f:
        lines = [line.strip() for line in f if line.strip() != ""]

    idx = 0

    # ===== KNAPSACK =====
    assert lines[idx] == "KNAPSACK"
    idx += 1

    n = int(lines[idx])
    idx += 1

    W = np.array(list(map(int, lines[idx].split())))
    idx += 1

    V = np.array(list(map(int, lines[idx].split())))
    idx += 1

    CAPACITY = int(lines[idx])
    idx += 1

    # ===== TSP =====
    assert lines[idx] == "TSP"
    idx += 1

    m = int(lines[idx])
    idx += 1

    coords = []
    for _ in range(m):
        x, y = map(float, lines[idx].split())
        coords.append([x, y])
        idx += 1

    coords = np.array(coords)

    DIST = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            DIST[i][j] = np.linalg.norm(coords[i] - coords[j])

    return W, V, CAPACITY, DIST


# =========================
# EXACT KNAPSACK
# maximize value, constraint weight <= capacity
# =========================
def exact_knapsack(W, V, CAPACITY):
    n = len(W)
    best_value = -1
    best_mask = None

    for mask in range(1 << n):
        total_w = 0
        total_v = 0

        for i in range(n):
            if (mask >> i) & 1:
                total_w += W[i]
                total_v += V[i]

        if total_w <= CAPACITY and total_v > best_value:
            best_value = total_v
            best_mask = mask

    return best_value, best_mask


# =========================
# EXACT TSP PATH
# shortest Hamiltonian path, NOT cycle
# =========================
def exact_tsp_path(DIST):
    n = len(DIST)
    INF = float("inf")

    # dp[mask][j] = cost nhỏ nhất để đi qua tập mask và kết thúc ở j
    dp = [[INF] * n for _ in range(1 << n)]
    parent = [[-1] * n for _ in range(1 << n)]

    for j in range(n):
        dp[1 << j][j] = 0.0

    for mask in range(1 << n):
        for last in range(n):
            if dp[mask][last] == INF:
                continue
            for nxt in range(n):
                if (mask >> nxt) & 1:
                    continue
                new_mask = mask | (1 << nxt)
                new_cost = dp[mask][last] + DIST[last][nxt]
                if new_cost < dp[new_mask][nxt]:
                    dp[new_mask][nxt] = new_cost
                    parent[new_mask][nxt] = last

    full_mask = (1 << n) - 1
    best_cost = INF
    end_city = -1

    for j in range(n):
        if dp[full_mask][j] < best_cost:
            best_cost = dp[full_mask][j]
            end_city = j

    # reconstruct path nếu cần
    path = []
    mask = full_mask
    cur = end_city
    while cur != -1:
        path.append(cur)
        prev = parent[mask][cur]
        mask ^= (1 << cur)
        cur = prev
    path.reverse()

    return best_cost, path


# =========================
# MAIN
# =========================
def main():
    OUT_FOLDER = "result/exactsearch"
    os.makedirs(OUT_FOLDER, exist_ok=True)

    for test_id in range(1, 51):
        W, V, CAPACITY, DIST = load_dataset(test_id)

        best_k_value, _ = exact_knapsack(W, V, CAPACITY)
        best_t_cost, _ = exact_tsp_path(DIST)

        out_file = f"{OUT_FOLDER}/{test_id:02d}.txt"
        with open(out_file, "w") as f:
            f.write(f"{best_k_value} {best_t_cost}\n")

        print(f"Test {test_id:02d} done -> Knapsack = {best_k_value}, TSP = {best_t_cost}")


if __name__ == "__main__":
    main()