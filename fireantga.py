# fireant_ga.py
# True FireAnt + GA hybrid for feature selection

import numpy as np
import pandas as pd
import random
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# ----------------------------
# FireAnt + GA helpers
# ----------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

def eval_auc(y_true, y_pred_prob):
    return roc_auc_score(y_true, y_pred_prob)

# ----------------------------
# FireAnt swarm
# ----------------------------

class FireAnt:
    def __init__(self, n_features, seed=None):
        self.n_features = n_features
        self.position = np.random.randint(0, 2, n_features)  # binary selection
        self.fitness = None
        self.seed = seed

    def move(self, best_global, alpha=0.7, beta=0.3):
        """
        FireAnt movement:
        - alpha: follow global best
        - beta: random exploration
        """
        rng = np.random.RandomState(self.seed)
        new_pos = self.position.copy()
        for i in range(self.n_features):
            if rng.rand() < alpha:
                new_pos[i] = best_global.position[i]
            if rng.rand() < beta:
                new_pos[i] = 1 - new_pos[i]  # flip
        self.position = new_pos

# ----------------------------
# Genetic Algorithm helpers
# ----------------------------

def crossover(parent1, parent2, seed=None):
    rng = np.random.RandomState(seed)
    point = rng.randint(1, len(parent1))
    child = np.concatenate([parent1[:point], parent2[point:]])
    return child

def mutate(position, mutation_rate=0.1, seed=None):
    rng = np.random.RandomState(seed)
    for i in range(len(position)):
        if rng.rand() < mutation_rate:
            position[i] = 1 - position[i]
    return position

# ----------------------------
# FireAnt + GA optimizer
# ----------------------------

class FireAntGA:
    def __init__(self, n_ants=10, n_gen=20, mutation_rate=0.1, seed=42):
        self.n_ants = n_ants
        self.n_gen = n_gen
        self.mutation_rate = mutation_rate
        self.seed = seed

    def fit(self, X, y):
        set_seed(self.seed)
        n_features = X.shape[1]
        # initialize ants
        ants = [FireAnt(n_features, seed=self.seed+i) for i in range(self.n_ants)]
        best_global = None

        for gen in range(self.n_gen):
            for ant in ants:
                # evaluate fitness
                selected_idx = np.where(ant.position == 1)[0]
                if len(selected_idx) == 0:
                    ant.fitness = 0
                else:
                    X_sub = X.iloc[:, selected_idx]
                    # 3-fold CV
                    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
                    aucs = []
                    for tr_idx, val_idx in cv.split(X_sub, y):
                        clf = RandomForestClassifier(n_estimators=200, random_state=self.seed)
                        clf.fit(X_sub.iloc[tr_idx], y.iloc[tr_idx])
                        prob = clf.predict_proba(X_sub.iloc[val_idx])[:,1]
                        aucs.append(eval_auc(y.iloc[val_idx], prob))
                    ant.fitness = np.mean(aucs)

            # find best ant
            ants_sorted = sorted(ants, key=lambda a: a.fitness, reverse=True)
            best_ant = ants_sorted[0]
            if best_global is None or best_ant.fitness > best_global.fitness:
                best_global = FireAnt(n_features)
                best_global.position = best_ant.position.copy()
                best_global.fitness = best_ant.fitness

            # FireAnt movement
            for ant in ants:
                ant.move(best_global, alpha=0.7, beta=0.3)

            # GA crossover + mutation
            new_positions = []
            for i in range(0, self.n_ants, 2):
                p1 = ants_sorted[i].position
                p2 = ants_sorted[min(i+1, self.n_ants-1)].position
                child1 = mutate(crossover(p1, p2, seed=self.seed+gen), self.mutation_rate, seed=self.seed+gen)
                child2 = mutate(crossover(p2, p1, seed=self.seed+gen), self.mutation_rate, seed=self.seed+gen)
                new_positions.extend([child1, child2])
            for i, ant in enumerate(ants):
                ant.position = new_positions[i][:n_features]

            print(f"[Gen {gen+1}] Best AUC={best_global.fitness:.4f} | Selected {sum(best_global.position)} features")

        self.best_features_idx = np.where(best_global.position == 1)[0]
        self.best_features = X.columns[self.best_features_idx].tolist()
        self.best_auc = best_global.fitness

    def transform(self, X):
        return X.iloc[:, self.best_features_idx]

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    # Load sample data
    train_df = pd.read_csv("DIA_trainingset_RDKit_descriptors.csv").dropna()
    X_train = train_df.drop(columns=["Label","SMILES"])
    y_train = train_df["Label"].astype(int)

    optimizer = FireAntGA(n_ants=15, n_gen=15, mutation_rate=0.1, seed=42)
    optimizer.fit(X_train, y_train)

    print("\n=== FireAntGA Best Features ===")
    print(optimizer.best_features)
    print(f"Best CV AUC: {optimizer.best_auc:.4f}")
