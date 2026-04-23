# 🔵 Day 39 — Gaussian Mixture Models (GMM)
 
> **100 Days AI/ML Engineer Challenge**  
> Moving beyond rigid clustering into probabilistic thinking — because real-world data is never cleanly separated.
 
---
 
## 📌 What This Covers
 
| Topic | Concept |
|---|---|
| GMM | Data modelled as a mixture of Gaussian distributions |
| Soft assignment | Every point gets a probability per cluster, not a fixed label |
| EM Algorithm | The engine that fits GMM — Expectation + Maximization |
| vs K-Means | Why distance-based clustering misses the full picture |
 
---
 
## 🧠 The Core Idea
 
K-Means asks: *"Which centroid is closest?"*  
GMM asks: *"Which Gaussian distribution most likely generated this point?"*
 
```
K-Means output:   point → Cluster 2          (hard label)
GMM output:       point → [0.05, 0.87, 0.08] (probabilities across 3 clusters)
```
 
That difference matters enormously when clusters overlap, have different sizes, or aren't circular.
 
---
 
## 📐 The Math (Readable Version)
 
A GMM models the entire dataset as:
 
$$P(x) = \sum_{k=1}^{K} \pi_k \cdot \mathcal{N}(x \mid \mu_k, \Sigma_k)$$
 
Where:
 
| Symbol | Meaning |
|---|---|
| $K$ | Number of Gaussian components |
| $\pi_k$ | Mixing weight — how much component $k$ contributes (must sum to 1) |
| $\mu_k$ | Mean (center) of Gaussian $k$ |
| $\Sigma_k$ | Covariance matrix — controls shape and orientation of cluster $k$ |
| $\mathcal{N}(x \mid \mu, \Sigma)$ | Gaussian probability density at point $x$ |
 
Each component is a full Gaussian — so it has its own center, spread, and orientation. That's what lets GMM handle **elliptical, overlapping, and differently-sized** clusters.
 
---
 
## ⚙️ How GMM Fits — The EM Algorithm
 
GMM uses **Expectation-Maximization (EM)**, a two-step iterative process:
 
```
Initialize
  → random means, equal weights, identity covariances
 
Repeat until convergence:
  E-step (Expectation)
    → For each point, compute P(cluster k | point x)
    → These are called "responsibilities" — soft assignments
 
  M-step (Maximization)
    → Update μ_k, Σ_k, π_k using the responsibilities as weights
    → Heavier responsibility = more influence on that cluster's parameters
 
Until log-likelihood stops improving
```
 
**Why this works:** E-step uses current parameters to estimate which cluster owns each point. M-step uses those ownership estimates to improve the parameters. They reinforce each other until the model stabilizes.
 
---
 
## 🔬 Mini Project — GMM on Synthetic Data
 
### Dataset
 
```python
from sklearn.datasets import make_blobs
import numpy as np
 
X, y_true = make_blobs(
    n_samples=400,
    centers=4,
    cluster_std=[1.0, 2.5, 0.5, 1.8],   # different spreads per cluster
    random_state=42
)
```
 
Using unequal `cluster_std` values deliberately — this is where GMM outperforms K-Means, because K-Means assumes all clusters have the same variance.
 
---
 
### Applying GMM
 
```python
from sklearn.mixture import GaussianMixture
 
gmm = GaussianMixture(
    n_components=4,          # number of Gaussian components
    covariance_type='full',  # each component gets its own full covariance matrix
    random_state=42
)
 
gmm.fit(X)
 
# Hard labels (most probable cluster per point)
labels = gmm.predict(X)
 
# Soft assignments (probability per cluster per point)
probs = gmm.predict_proba(X)
```
 
---
 
### Extracting Cluster Parameters
 
```python
print("Cluster Centers (Means):")
for i, mean in enumerate(gmm.means_):
    print(f"  Cluster {i}: ({mean[0]:.2f}, {mean[1]:.2f})")
 
print("\nMixing Weights (π):")
for i, w in enumerate(gmm.weights_):
    print(f"  Cluster {i}: {w:.3f}")
 
print("\nCovariance type:", gmm.covariance_type)
print("Converged:", gmm.converged_)
print("Iterations:", gmm.n_iter_)
```
 
**Sample output:**
 
```
Cluster Centers (Means):
  Cluster 0: (-8.03,  2.14)
  Cluster 1: ( 0.97,  4.55)
  Cluster 2: ( 3.12, -6.81)
  Cluster 3: (-2.05, -0.93)
 
Mixing Weights (π):
  Cluster 0: 0.261
  Cluster 1: 0.248
  Cluster 2: 0.244
  Cluster 3: 0.247
 
Converged: True
Iterations: 8
```
 
---
 
### Visualizing Cluster Distribution
 
```python
import matplotlib.pyplot as plt
import numpy as np
 
colors = ['#4f8eff', '#22d3a8', '#f59e0b', '#f87171']
fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor='#0f1117')
 
for ax in axes:
    ax.set_facecolor('#1a1d27')
    ax.tick_params(colors='#6b7280')
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3148')
 
# ── Left: Hard cluster assignments ──────────────────────
for i in range(4):
    mask = labels == i
    axes[0].scatter(X[mask, 0], X[mask, 1],
                    c=colors[i], s=18, alpha=0.7, label=f'Cluster {i}')
axes[0].scatter(gmm.means_[:, 0], gmm.means_[:, 1],
                c='white', s=200, marker='X',
                edgecolors='black', linewidths=1.5, zorder=5, label='Centers')
axes[0].set_title('GMM — Hard Cluster Assignments', color='white', fontweight='bold', pad=10)
axes[0].legend(fontsize=9, labelcolor='#9ca3af', framealpha=0.3)
 
# ── Right: Soft assignments (confidence as opacity) ──────
max_probs = probs.max(axis=1)
for i in range(4):
    mask = labels == i
    axes[1].scatter(X[mask, 0], X[mask, 1],
                    c=colors[i], s=18,
                    alpha=max_probs[mask],   # low confidence = transparent
                    label=f'Cluster {i}')
axes[1].scatter(gmm.means_[:, 0], gmm.means_[:, 1],
                c='white', s=200, marker='X',
                edgecolors='black', linewidths=1.5, zorder=5)
axes[1].set_title('GMM — Confidence-Weighted (soft)', color='white', fontweight='bold', pad=10)
axes[1].legend(fontsize=9, labelcolor='#9ca3af', framealpha=0.3)
 
plt.suptitle('Gaussian Mixture Model Clustering', color='white',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('gmm_clustering.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.show()
```
 
> **Left plot** — standard cluster coloring.  
> **Right plot** — point opacity = confidence (transparent = uncertain, sitting near a boundary).
 
---
 
### Checking Soft Assignment Values
 
```python
# Points with genuine uncertainty (no cluster "owns" them strongly)
uncertain_mask = max_probs < 0.75
print(f"Points with max cluster probability < 75%: {uncertain_mask.sum()}")
 
# Inspect a boundary point's full probability vector
boundary_point_idx = np.where(uncertain_mask)[0][0]
print(f"\nExample boundary point probabilities:")
print(f"  {probs[boundary_point_idx].round(3)}")
```
 
---
 
## 📊 Choosing the Right Number of Components
 
Don't just guess `k`. Use model selection criteria:
 
```python
bic_scores = []
aic_scores = []
k_range = range(2, 9)
 
for k in k_range:
    gmm_k = GaussianMixture(n_components=k, covariance_type='full', random_state=42)
    gmm_k.fit(X)
    bic_scores.append(gmm_k.bic(X))
    aic_scores.append(gmm_k.aic(X))
 
# Best k = lowest BIC
best_k = list(k_range)[np.argmin(bic_scores)]
print(f"Best number of components (BIC): {best_k}")
```
 
| Metric | Use when |
|---|---|
| **BIC** | You want a parsimonious model (penalizes complexity more) |
| **AIC** | You care more about fit than simplicity |
 
Lower = better for both.
 
---
 
## 🔁 Covariance Types Explained
 
```python
GaussianMixture(covariance_type='full')       # each cluster: own shape + orientation (most flexible)
GaussianMixture(covariance_type='tied')       # all clusters share one covariance matrix
GaussianMixture(covariance_type='diag')       # each cluster: own axis-aligned ellipse (no rotation)
GaussianMixture(covariance_type='spherical')  # each cluster: one variance (like soft K-Means)
```
 
**Rule of thumb:** Start with `'full'`. If overfitting, drop to `'diag'` or `'tied'`.
 
---
 
## ⚖️ GMM vs K-Means
 
| Feature | K-Means | GMM |
|---|---|---|
| Assignment type | Hard (one cluster per point) | **Soft (probabilities)** |
| Cluster shape | Spherical only | **Any shape (with 'full')** |
| Cluster size | Assumed equal | **Can differ** |
| Output | Labels | **Labels + probabilities** |
| Boundary points | Forced into a cluster | **Expressed as uncertainty** |
| Fitting method | Distance minimization | **EM (likelihood maximization)** |
 
---
 
## ⚠️ Limitations
 
- EM can converge to local optima — use `n_init > 1` to run multiple times
- Assumes data is Gaussian — won't fit uniform or heavily skewed distributions
- Still requires choosing `K` upfront (use BIC/AIC)
- Computationally heavier than K-Means for large datasets
```python
# More robust fitting
gmm = GaussianMixture(
    n_components=4,
    covariance_type='full',
    n_init=10,               # run 10 times, keep best
    init_params='kmeans',    # K-Means warm start (default)
    random_state=42
)
```
 
---
 
## 🔑 Key Takeaways
 
```
"GMM doesn't just group data — it models how the data is distributed."
```
 
1. **Soft assignments reveal uncertainty** — boundary points aren't confidently assigned, and that's useful information, not a flaw
2. **Covariance matrix = cluster personality** — it encodes shape, size, and orientation
3. **EM is the mechanism, GMM is the model** — understand both E and M steps to truly understand GMM
4. **If you treat GMM like K-Means, you're missing its real power** — the probabilities are the point
---
 
## 📁 Files
 
```
day39/
├── README.md              ← this file
├── gmm_clustering.py      ← full implementation
└── gmm_clustering.png     ← hard + soft assignment visualization
```
 
---
 
## 🔗 Part of the 100 Days AI/ML Engineer Challenge
 
[![LinkedIn](https://img.shields.io/badge/Follow_the_journey-LinkedIn-0077B5?style=flat&logo=linkedin)](https://www.linkedin.com/in/)
 
`#Day39` `#GMM` `#GaussianMixtureModel` `#Clustering` `#UnsupervisedLearning` `#MachineLearning` `#ScikitLearn` `#100DaysAIML`
