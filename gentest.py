import os
import numpy as np

# =========================
# CONFIG
# =========================
NUM_TEST = 50
DATASET_DIR = "dataset"

KNAPSACK_N = 12
TSP_N = 6


# =========================
# GENERATE KNAPSACK
# =========================
def generate_knapsack(n=12):
    weights = np.random.randint(1, 11, size=n)
    values = np.random.randint(1, 21, size=n)
    capacity = int(0.5 * np.sum(weights))
    return weights, values, capacity


# =========================
# GENERATE TSP
# =========================
def generate_tsp(n=6):
    coords = np.random.uniform(0, 100, size=(n, 2))
    return coords


# =========================
# EXPORT ONE TEST
# =========================
def export_test(filename):
    W, V, CAP = generate_knapsack(KNAPSACK_N)
    coords = generate_tsp(TSP_N)

    with open(filename, "w") as f:
        # ===== KNAPSACK =====
        f.write("KNAPSACK\n")
        f.write(f"{KNAPSACK_N}\n")
        f.write(" ".join(map(str, W)) + "\n")
        f.write(" ".join(map(str, V)) + "\n")
        f.write(f"{CAP}\n")

        # ===== TSP =====
        f.write("TSP\n")
        f.write(f"{TSP_N}\n")
        for x, y in coords:
            f.write(f"{x:.4f} {y:.4f}\n")


# =========================
# MAIN
# =========================
def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    for i in range(1, NUM_TEST + 1):
        filename = os.path.join(DATASET_DIR, f"{i:02d}.txt")
        export_test(filename)

    print(f"Generated {NUM_TEST} test cases in '{DATASET_DIR}/'")


if __name__ == "__main__":
    main()