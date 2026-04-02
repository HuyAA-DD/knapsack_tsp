import os
import random
import numpy as np

POP_SIZE = 50
MAX_GEN = 100
P_MUT = 0.1
P_CROSS = 0.9
RMP = 0.3

DIM = 12
NUM_TASKS = 2

W = V = CAPACITY = DIST = None

def load_dataset(test_id, folder="dataset"):
    filename = f"{folder}/{test_id:02d}.txt"

    with open(filename, "r") as f:
        lines = [line.strip() for line in f if line.strip() != ""]

    idx = 0

    assert lines[idx] == "KNAPSACK"
    idx += 1

    n = int(lines[idx]); idx += 1
    W = np.array(list(map(int, lines[idx].split()))); idx += 1
    V = np.array(list(map(int, lines[idx].split()))); idx += 1
    CAPACITY = int(lines[idx]); idx += 1

    assert lines[idx] == "TSP"
    idx += 1

    m = int(lines[idx]); idx += 1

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


def decode_knapsack(gene):
    return (gene > 0.5).astype(int)

def decode_tsp(gene):
    return np.argsort(gene[:6])

def cost_knapsack(gene):
    x = decode_knapsack(gene)
    weight = np.sum(W * x)
    value = np.sum(V * x)

    if weight > CAPACITY:
        return 1000 + 100 * (weight - CAPACITY)

    return -value

def cost_tsp(gene):
    route = decode_tsp(gene)
    return sum(DIST[route[i], route[i+1]] for i in range(len(route)-1))

def evaluate_all(ind):
    ind.cost[0] = cost_knapsack(ind.gene)
    ind.cost[1] = cost_tsp(ind.gene)

def evaluate_skill(ind):
    if ind.skill == 0:
        ind.cost[0] = cost_knapsack(ind.gene)
    else:
        ind.cost[1] = cost_tsp(ind.gene)

def update_rank(pop):
    for t in range(NUM_TASKS):
        sorted_idx = sorted(range(len(pop)), key=lambda i: pop[i].cost[t])
        for r, i in enumerate(sorted_idx, 1):
            pop[i].rank[t] = r

def update_skill_fitness(pop):
    for ind in pop:
        ind.skill = np.argmin(ind.rank)
        ind.fitness = 1.0 / min(ind.rank)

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
            beta = (2 * u) ** (1 / (eta + 1))
        else:
            beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))

        c1.gene[i] = 0.5 * ((x1 + x2) - beta * (x2 - x1))
        c2.gene[i] = 0.5 * ((x1 + x2) + beta * (x2 - x1))

        c1.gene[i] = np.clip(c1.gene[i], 0, 1)
        c2.gene[i] = np.clip(c2.gene[i], 0, 1)

    return c1, c2

def mutate(ind):
    new = ind.copy()
    for i in range(DIM):
        if random.random() < P_MUT:
            new.gene[i] += np.random.normal(0, 0.1)
    new.gene = np.clip(new.gene, 0, 1)
    return new

def tournament(pop, k=2):
    return max(random.sample(pop, k), key=lambda ind: ind.fitness)

def select_next(pop):
    pop.sort(key=lambda ind: ind.fitness, reverse=True)
    return [ind.copy() for ind in pop[:POP_SIZE]]

def main():
    global W, V, CAPACITY, DIST

    os.makedirs("result/mfea", exist_ok=True)

    with open("result/mfea/result.txt", "w") as f:
        pass

    for test_id in range(1, 51):
        W, V, CAPACITY, DIST = load_dataset(test_id)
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

        best_k = -min(pop, key=lambda x: x.cost[0]).cost[0]
        best_t = min(pop, key=lambda x: x.cost[1]).cost[1]

        print(f"Test {test_id:02d}: Knapsack={best_k}, TSP={best_t}")

        os.makedirs("result/mfea", exist_ok=True)

        with open(f"result/mfea/{test_id:02d}.txt", "w") as f:
            f.write(f"{best_k} {best_t}\n")

if __name__ == "__main__":
    main()