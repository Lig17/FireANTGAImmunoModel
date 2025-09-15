# FireAntGA: Hybrid FireAnt + Genetic Algorithm Optimizer for Feature Selection

**FireAntGA** is a Python-based hybrid optimization framework that combines the **FireAnt swarm intelligence algorithm** with **Genetic Algorithm (GA)** operations for effective feature selection in machine learning tasks. It is designed to automatically select the most relevant features from high-dimensional datasets, optimizing for predictive performance (e.g., ROC-AUC).

---

## Features

- **Hybrid Optimization**: FireAnt swarm movement + GA crossover and mutation for efficient exploration and exploitation.  
- **Binary Feature Selection**: Works with datasets where each feature is selected (1) or not (0).  
- **Cross-Validation Fitness**: Evaluates feature subsets using stratified k-fold cross-validation.  
- **Scalable**: Can handle high-dimensional datasets such as RDKit descriptors for chemical data.  
- **Plug-and-Play**: Simple integration with any pandas DataFrame dataset for classification tasks.

---

## Installation

```bash
git clone https://github.com/Lig17/FireAntGA.git
cd FireAntGA
pip install -r requirements.txt
