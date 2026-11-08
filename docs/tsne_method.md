# Mathematical Foundations: 3D t-SNE Visualisation of the Petition Embeddings

This document describes the mathematical methods behind
`notebooks/03_tsne_visualization.ipynb` – from the definition of the distance, through t-SNE
itself, to the metrics used to select the "clearest" cluster structure.

## 1. Input Data and Distance Measure

The embedding matrix $E \in \mathbb{R}^{n \times d}$ has $n = 3837$ rows (unique texts)
and $d = 5376$ dimensions. Each row $\mathbf{e}_i$ is L2-normalised,
$\lVert \mathbf{e}_i \rVert_2 = 1$.

For normalised vectors, the cosine distance

$$\cos(\mathbf{e}_i, \mathbf{e}_j) = 1 - \mathbf{e}_i^\top \mathbf{e}_j$$

is the natural similarity measure (it measures the angle rather than the length). On the unit
sphere, the Euclidean distance would be monotonically related,
$\lVert \mathbf{e}_i - \mathbf{e}_j \rVert_2 = \sqrt{2 - 2\,\mathbf{e}_i^\top \mathbf{e}_j}$,
but it scales with the size of the angle and compresses large angles disproportionately.
For this reason, t-SNE is explicitly computed here with `metric="cosine"`.

### 1.1 Why (No) PCA Pre-Step?

PCA decomposes $E$ via the singular value decomposition $E = U \Sigma V^\top$; the projection
onto the first $k$ principal axes $\hat E = E V_k$ preserves the $k$ directions of maximum
variance. In this project, PCA to 50 components explains only 43 % of the variance, and a
benchmark run showed that the runtime is not determined by the distance computation but by the
$O(n^2)$ t-SNE iterations (PCA-50 and full dimensionality: about 50 s each). The PCA reduction
was therefore discarded; t-SNE operates directly on $E$. (t-SNE's PCA initialisation
`init="pca"` remains – it only serves to start the optimisation, see below.)

## 2. t-SNE (t-Distributed Stochastic Neighbor Embedding)

Goal: find $Y = (\mathbf{y}_1, \dots, \mathbf{y}_n)$ with $\mathbf{y}_i \in \mathbb{R}^3$
such that similar input points lie close together in the low-dimensional space.

### 2.1 High Dimension: Conditional Probabilities $p_{j|i}$

For each $\mathbf{e}_i$, a Gaussian distribution with variance $\sigma_i^2$ is centred on
$\mathbf{e}_i$:

$$p_{j|i} = \frac{\exp(-\lVert \mathbf{e}_i - \mathbf{e}_j \rVert^2 / 2\sigma_i^2)}
{\sum_{k \neq i} \exp(-\lVert \mathbf{e}_i - \mathbf{e}_k \rVert^2 / 2\sigma_k^2)}$$

$\sigma_i$ is chosen per point by **binary search** such that the perplexity
$P(\mathbf{e}_i)$ hits the desired value. The perplexity is the exponential estimate of the
entropy of the distribution around $\mathbf{e}_i$:

$$P(\mathbf{e}_i) = \exp\bigl(H(p_{\cdot|i})\bigr), \qquad
H(p_{\cdot|i}) = -\sum_j p_{j|i}\log p_{j|i}$$

**Interpretation:** perplexity $\approx$ the effective number of neighbours that $\mathbf{e}_i$
"considers". Small perplexity (5) -> very local structure, many small clusters; large
perplexity (50) -> larger neighbourhoods, coarse global structure. Practical limit:
perplexity should remain well below $n/3$.

The conditional distributions are symmetrised to obtain numerical stability at very small
distances:

$$p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}$$

### 2.2 Low Dimension: Student-t Distribution $q_{ij}$

In 3D space, the neighbourhoods are modelled with a Student-t distribution (one degree of
freedom):

$$q_{ij} = \frac{(1 + \lVert \mathbf{y}_i - \mathbf{y}_j \rVert^2)^{-1}}
{\sum_{k \neq l} (1 + \lVert \mathbf{y}_k - \mathbf{y}_l \rVert^2)^{-1}}$$

The t-tail (instead of a Gaussian) is the core of t-SNE: it lets the optimisation push
"unimportant" distances out to the periphery and prevents the so-called
*crowding problem*, in which Gaussian distributions would pile too many points into a small
space. By-product: cluster distances in the result are not interpretable – which is precisely
why they are not interpreted here.

### 2.3 Optimisation: KL Divergence + Gradient Descent

The projection minimises the Kullback–Leibler divergence between $P$ and $Q$:

$$C = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

using gradient descent:

$$\frac{\partial C}{\partial \mathbf{y}_i} = 4 \sqrt{\beta} \sum_{j} (p_{ij} - q_{ij})\, p_{ij}\,
(\mathbf{y}_i - \mathbf{y}_j)$$

(where $\beta$ is the learning rate). Two regularisations make this practically usable:

- **Early exaggeration:** in the first 100 iterations, the $p_{ij}$ are multiplied by a factor
  of 4 – this strengthens the initial cluster formation and mitigates local minima.
- **Learning rate** (here `learning_rate="auto"` = $\approx d \cdot C_{\text{init}} / n$,
  i.e. dependent on dimensionality, initial error and number of points): too small -> many
  tiny clusters; too large -> clusters merge.

### 2.4 Why Multiple Runs (Perplexity Grid + Seeds)?

- **Stochastic initialisation:** t-SNE starts randomly (seedable here, `random_state`).
  Different seeds can yield different local minima -> the seed stability
  check in the notebook (Jaccard similarity of the k-NN graphs) separates real structure from
  run artefacts.
- **Perplexity as structural resolution:** whether "clear clusters" appear depends strongly on
  the neighbourhood size. A grid (5/10/30/50) is therefore computed and evaluated
  quantitatively, instead of accepting a single run as the result.

## 3. Quantitative Evaluation of the Cluster Structure

### 3.1 Silhouette Coefficient (k-Means in 3D)

The t-SNE coordinates are clustered with k-means (k = 3..12); the best k according to the
silhouette is selected. For a point $\mathbf{x}$:

- $a(\mathbf{x})$ = mean distance to all points **in its own** cluster,
- $b(\mathbf{x})$ = mean distance to the **nearest other** cluster (minimum over clusters),
- Silhouette: $s(\mathbf{x}) = \frac{b(\mathbf{x}) - a(\mathbf{x})}{\max(a(\mathbf{x}), b(\mathbf{x}))}$

The score is the mean $\bar s \in [-1, 1]$: close to 1 = compact, clearly separated clusters;
close to 0 = no discernible structure. (Computed on a sample of 2,000 points to save runtime.)

### 3.2 Davies–Bouldin Index

$$DB = \frac{1}{K}\sum_{k=1}^{K} \max_{m \neq k}
\frac{r_k + r_m}{\lVert \mathbf{c}_k - \mathbf{c}_m \rVert}$$

with cluster spread $r_k$ (mean within-cluster distance) and cluster centres $\mathbf{c}_k$.
Smaller = better separation (compactness vs. distance between centres).

### 3.3 Language Purity of the k-NN Graph

For each point $i$, the 30 nearest neighbours in 3D space are taken; the purity is the
proportion of these neighbours that belong to the same language group. The mean over all points
directly tests whether *semantically related* texts (here: same language) lie together in the
plot – a domain metric that purely geometric metrics (silhouette) cannot capture.

### 3.4 Jaccard Stability of the k-NN Graphs

For two point clouds $A$, $B$ (same point IDs, different seeds) with 10-NN sets
$N_i^A, N_i^B$:

$$\text{Jaccard}_i = \frac{|N_i^A \cap N_i^B|}{|N_i^A \cup N_i^B|}$$

A mean over all $i$ close to 1 means: the local structure is stable independently of the seed
and not a random artefact.

## 4. Readability: Colour Coding

- **Language** is the first colour coding: 8 groups (Italian, German, French,
  Unknown, Other + rare individual cases merged). Threshold: < 30 documents ->
  `Andere` ("Other"), so that the legend remains readable and no colour exists for only
  1–2 points.
- **Year** as the second, sequential colour coding (Viridis): the colour scale spans the
  1st–99th percentile of the known years (here approx. 1934–1944), so that the dense wartime
  period 1938–1943 does not vanish into an invisibly narrow colour shade; outliers and missing
  years end up in the colour at the edge of the scale. The year values come from the ISO date
  at the end of the title (see notebook, section 2), because `title_year` is corrupt for 273
  texts.
- **Tooltips** bind per point: document IDs, title, year, GPT-4o short summary, keywords –
  so that every point remains traceable without an additional interface.

## 5. Limitations (Deliberately Documented)

- t-SNE preserves only local neighbourhoods; **cluster sizes and distances are not
  measures** (a consequence of the t-tail, sec. 2.2).
- The axes have no semantic meaning.
- Choosing the "best perplexity by silhouette" optimises geometry, not necessarily
  domain meaning: language purity is therefore evaluated in addition and the result is
  interpreted in section 6 of the notebook.
- For global structures (topics across the whole corpus), UMAP or clustering in the
  5,376-dimensional space would be the more suitable next step.
