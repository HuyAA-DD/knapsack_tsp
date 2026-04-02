import os
import matplotlib.pyplot as plt

MFEA_FOLDER = "result/mfea"
EXACT_FOLDER = "result/exactsearch"
OUT_FOLDER = "result/plots"


def read_result_file(filepath):
    with open(filepath, "r") as f:
        line = f.readline().strip()
        a, b = map(float, line.split())
    return a, b


def load_all_results():
    test_ids = list(range(1, 51))

    mfea_knapsack = []
    mfea_tsp = []
    exact_knapsack = []
    exact_tsp = []

    for test_id in test_ids:
        mfea_file = os.path.join(MFEA_FOLDER, f"{test_id:02d}.txt")
        exact_file = os.path.join(EXACT_FOLDER, f"{test_id:02d}.txt")

        mk, mt = read_result_file(mfea_file)
        ek, et = read_result_file(exact_file)

        mfea_knapsack.append(mk)
        mfea_tsp.append(mt)
        exact_knapsack.append(ek)
        exact_tsp.append(et)

    return test_ids, mfea_knapsack, mfea_tsp, exact_knapsack, exact_tsp


def plot_knapsack(test_ids, mfea_knapsack, exact_knapsack):
    plt.figure(figsize=(10, 6))
    plt.plot(test_ids, mfea_knapsack, marker='o', label='MFEA')
    plt.plot(test_ids, exact_knapsack, marker='s', label='Exact Search')

    plt.xlabel("Test ID")
    plt.ylabel("Knapsack Value")
    plt.title("Knapsack: MFEA vs Exact Search")
    plt.xticks(test_ids)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(OUT_FOLDER, "knapsack_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.show()


def plot_tsp(test_ids, mfea_tsp, exact_tsp):
    plt.figure(figsize=(10, 6))
    plt.plot(test_ids, mfea_tsp, marker='o', label='MFEA')
    plt.plot(test_ids, exact_tsp, marker='s', label='Exact Search')

    plt.xlabel("Test ID")
    plt.ylabel("TSP Cost")
    plt.title("TSP: MFEA vs Exact Search")
    plt.xticks(test_ids)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(OUT_FOLDER, "tsp_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.show()


def main():
    os.makedirs(OUT_FOLDER, exist_ok=True)

    test_ids, mfea_knapsack, mfea_tsp, exact_knapsack, exact_tsp = load_all_results()

    plot_knapsack(test_ids, mfea_knapsack, exact_knapsack)
    plot_tsp(test_ids, mfea_tsp, exact_tsp)


if __name__ == "__main__":
    main()