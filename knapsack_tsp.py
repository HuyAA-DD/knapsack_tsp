import random
import numpy as np

# =========================
# HYPER PARAMETERS
# =========================
POP_SIZE = 50
MAX_GEN = 100
P_MUT = 0.1
P_CROSS = 0.9
RMP = 0.3

DIM = 12
NUM_TASKS = 2

# =========================
# PROBLEM DATA
# =========================

'''
# Knapsack
W = np.array([3,5,2,7,1,4,6,8,2,5,3,4])
V = np.array([8,10,6,14,3,7,11,13,5,9,6,8])
CAPACITY = 25

# TSP
DIST = np.array([
    [0,4,2,7,3,8],
    [4,0,5,1,6,3],
    [2,5,0,6,4,7],
    [7,1,6,0,5,2],
    [3,6,4,5,0,3],
    [8,3,7,2,3,0]
], dtype=float)
'''

def load_dataset(filename):
    with open(filename, "r") as f:
        lines = [line.strip() for line in f if line.strip() != ""]

    idx = 0

    # ===== KNAPSACK =====
    assert lines[idx] == "KNAPSACK"
    idx += 1

    n = int(lines[idx]); idx += 1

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

    # ===== TÍNH DIST =====
    DIST = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            DIST[i][j] = np.linalg.norm(coords[i] - coords[j])

    return W, V, CAPACITY, DIST

W, V, CAPACITY, DIST = load_dataset("dataset/01.txt")

# =========================
# INDIVIDUAL
# =========================

class Individual:
    def __init__(self):
        self.gene = np.random.rand(DIM)
        self.cost = [np.inf] * NUM_TASKS
        self.rank = [None] * NUM_TASKS
        self.skill = None
        self.fitness = None

    def copy(self):
        new = Individual()
        new.gene = self.gene.copy()
        new.cost = self.cost.copy()
        new.rank = self.rank.copy()
        new.skill = self.skill
        new.fitness = self.fitness
        return new


# =========================
# DECODE
# =========================

def decode_knapsack(gene):
    return (gene > 0.5).astype(int)


def decode_tsp(gene):
    return np.argsort(gene[:6])


# =========================
# COST
# =========================

def cost_knapsack(gene):
    x = decode_knapsack(gene)
    weight = np.sum(W * x)
    value = np.sum(V * x)

    if weight > CAPACITY:
        return 1000 + 100 * (weight - CAPACITY)

    return -value  # maximize → minimize


def cost_tsp(gene):
    route = decode_tsp(gene)
    return sum(DIST[route[i], route[i+1]] for i in range(len(route)-1))


def evaluate_all(ind):
    ind.cost[0] = cost_knapsack(ind.gene)
    ind.cost[1] = cost_tsp(ind.gene)


def evaluate_skill(ind): # để làm gì ?
    if ind.skill == 0:
        ind.cost[0] = cost_knapsack(ind.gene)
    else:
        ind.cost[1] = cost_tsp(ind.gene)


# =========================
# RANK & FITNESS
# =========================

def update_rank(pop):
    for t in range(NUM_TASKS):
        sorted_idx = sorted(range(len(pop)), key=lambda i: pop[i].cost[t])
        for r, i in enumerate(sorted_idx, 1):
            pop[i].rank[t] = r


def update_skill_fitness(pop):
    for ind in pop:
        ind.skill = np.argmin(ind.rank)
        ind.fitness = 1.0 / min(ind.rank)


# =========================
# SBX CROSSOVER (CLEAN)
# =========================

def sbx(p1, p2, eta=15):
    c1, c2 = p1.copy(), p2.copy()

    if random.random() > P_CROSS:
        return c1, c2

    for i in range(DIM):
        x1, x2 = sorted([p1.gene[i], p2.gene[i]])
        if abs(x1 - x2) < 1e-14:
            continue

        u = random.random()

        if u <= 0.5:
            beta = (2*u)**(1/(eta+1))
        else:
            beta = (1/(2*(1-u)))**(1/(eta+1))

        c1.gene[i] = 0.5*((x1+x2) - beta*(x2-x1))
        c2.gene[i] = 0.5*((x1+x2) + beta*(x2-x1))

        # clamp
        c1.gene[i] = np.clip(c1.gene[i], 0, 1)
        c2.gene[i] = np.clip(c2.gene[i], 0, 1)

    return c1, c2


# =========================
# MUTATION
# =========================

def mutate(ind):
    new = ind.copy()

    for i in range(DIM):
        if random.random() < P_MUT:
            new.gene[i] += np.random.normal(0, 0.1)

    new.gene = np.clip(new.gene, 0, 1)
    return new


# =========================
# SELECTION
# =========================

def tournament(pop, k=2):
    return max(random.sample(pop, k), key=lambda ind: ind.fitness)


def select_next(pop):
    pop.sort(key=lambda ind: ind.fitness, reverse=True)
    return [ind.copy() for ind in pop[:POP_SIZE]]


# =========================
# MAIN
# =========================

def main():
    pop = [Individual() for _ in range(POP_SIZE)]

    for ind in pop:
        evaluate_all(ind)

    update_rank(pop)
    update_skill_fitness(pop)

    for gen in range(MAX_GEN):
        offspring = []

        while len(offspring) < POP_SIZE:
            p1, p2 = tournament(pop), tournament(pop)

            if p1.skill == p2.skill or random.random() < RMP:
                c1, c2 = sbx(p1, p2)
                c1.skill = random.choice([p1.skill, p2.skill])
                c2.skill = random.choice([p1.skill, p2.skill])
            else:
                c1, c2 = mutate(p1), mutate(p2)
                c1.skill, c2.skill = p1.skill, p2.skill

            evaluate_skill(c1)
            evaluate_skill(c2)

            offspring.extend([c1, c2])

        combined = pop + offspring

        for ind in combined:
            if np.isinf(ind.cost[0]):
                ind.cost[0] = cost_knapsack(ind.gene)
            if np.isinf(ind.cost[1]):
                ind.cost[1] = cost_tsp(ind.gene)

        update_rank(combined)
        update_skill_fitness(combined)

        pop = select_next(combined)

        if gen % 10 == 0:
            best_k = min(pop, key=lambda x: x.cost[0])
            best_t = min(pop, key=lambda x: x.cost[1])
            print(f"Gen {gen}: Knapsack={best_k.cost[0]}, TSP={best_t.cost[1]}")

    print("\n=== FINAL ===")
    print("Knapsack:", min(pop, key=lambda x: x.cost[0]).cost[0])
    print("TSP:", min(pop, key=lambda x: x.cost[1]).cost[1])


if __name__ == "__main__":
    main()