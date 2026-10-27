// Lecture 12 summary — Manifold Learning: Dimensionality Reduction and Data Visualization
ML.summaries[12] = {
  overview: "Opens Part III (unsupervised learning), where the machine discovers density, sub-models (clusters) and structure in data without labels. Chapter 12 asks what the relations among samples are in a high-dimensional space and covers dimensionality reduction for computation, for finding the true underlying subspace/manifold, and for visualization. Methods covered in order: PCA, kernel PCA, multidimensional scaling (global linear/kernel/distance methods), then nonlinear manifold learning (Isomap, LLE), stochastic neighbor embedding (SNE and t-SNE, combining global and local information) and UMAP. The lecture closes with warnings against over-interpreting t-SNE/UMAP pictures.",
  sections: [
    { title: "12.0 Why dimensionality reduction; unsupervised learning", points: [
      "Question: what are the relations of the samples in a high-dimensional space? Reasons for dimensionality reduction: (1) computational considerations; (2) finding the true underlying information (subspace, manifold, ...); (3) visualization of the data, i.e. of relations among samples.",
      "Unsupervised learning: a learning machine observes data from a system and aims at discovering properties such as density, sub-models (clusters) and structures in the data. Opening discussion: what is shared by Part I and Part II of the course, and what is their basic difference?"
    ]},
    { title: "12.1 Principal Component Analysis (PCA)", points: [
      "Origin: K. Pearson (1901), 'On lines and planes of closest fit to systems of points in space'; the variance-based formulation is by Hotelling (1933).",
      "Purpose: for a set of $d$-dimensional samples, derive new variables that are linear combinations of the original variables, are uncorrelated, and are in decreasing order of importance. Setting: with original variables $x_1, \\dots, x_d$ and new variables $y_i = a_i^T x$ (i.e. $y = A^T x$), seek the orthogonal transformation giving new variables with stationary values of their variances.",
      "First PC: $y_1 = a_1^T x$ with $\\max \\text{var}(y_1)$ subject to $a_1^T a_1 = 1$, where $\\text{var}(y_1) = a_1^T \\Sigma a_1$ and $\\Sigma = E[(x - E[x])(x - E[x])^T]$ is the covariance matrix. Maximizing the Lagrangian $L = a_1^T \\Sigma a_1 - \\lambda(a_1^T a_1 - 1)$ and setting the gradient to zero gives $(\\Sigma - \\lambda I)a_1 = 0$, i.e. $\\Sigma a_1 = \\lambda a_1$.",
      "So $a_1$ must be an eigenvector of $\\Sigma$ with eigenvalue $\\lambda$, and $\\text{var}(y_1) = a_1^T \\Sigma a_1 = \\lambda$. Order the eigenvalues $\\lambda_1 \\ge \\lambda_2 \\ge \\dots \\ge \\lambda_d$; $a_1$ is the eigenvector of the largest eigenvalue. $y_1$ is the first principal component (PC1), with the largest variance of any linear function of the original variables.",
      "Second PC: $\\max \\text{var}(y_2)$ subject to $a_2^T a_2 = 1$ and $y_2$ uncorrelated with $y_1$ (equivalent to $a_2^T a_1 = 0$, i.e. $a_2$ orthogonal to $a_1$). $a_2$ is the eigenvector of $\\Sigma$ for the 2nd largest eigenvalue; the same holds for the remaining PCs.",
      "The sum of the variances of all PCs, $\\sum_i \\lambda_i = \\text{tr}(\\Sigma)$, equals the total variance of the original variables. Transform: remove the mean, $y = A^T(x - \\bar{x})$; reverse transform: $x = \\bar{x} + A y$ (A has orthonormal eigenvector columns).",
      "The first $k$ PCs account for $\\sum_{i=1}^{k}\\lambda_i / \\sum_{i=1}^{d}\\lambda_i$ of the total variance (scree plot to choose $k$). Choosing $k < d$ gives dimensionality reduction; PCA gives the minimal mean-squared reconstruction error among all $k$-dimensional linear transformations.",
      "Uses of PCA: de-noising, unsupervised feature extraction, data visualization (project to 2 or 3 dimensions). Examples: PCA of MNIST digits and MNIST fashion (poor separation of classes in 2D).",
      "Example: 'Eigenfaces' for recognition (Turk and Pentland, 1991): each face image is represented with the leading eigenfaces and used for classification; the first 8 normalized eigenfaces are shown.",
      "Computation trick for $d \\gg n$ (e.g. $d = 256 \\times 256 = 65{,}536$ pixels, $n = 100$ images): $\\Sigma = \\frac{1}{n}\\sum_i (x_i - \\bar{x})(x_i - \\bar{x})^T = \\frac{1}{n} X X^T$ is $d \\times d$, so solving $\\Sigma a = \\lambda a$ directly is hard. Instead consider $X^T X$ (of $n \\times n$ dimension) with $X^T X v = \\mu v$; multiplying both sides by $X$ gives $(X X^T)(X v) = \\mu (X v)$. Hence $X X^T$ and $X^T X$ have the same non-zero eigenvalues and their eigenvectors are related by $a = X v$; the normalized PCs are $a_i = X v_i / \\sqrt{\\mu_i}$. The rank of $X^T X$ is at most $n$ (at most $n - 1$ after centering), so there are at most that many eigenvalues and eigenvectors.",
      "$k$ can be chosen to keep a given percentage of the original information. An original image is represented as a linear combination of eigenfaces, $x_i \\approx \\bar{x} + \\sum_j y_{ij} a_j$, with coordinates $y_{ij} = a_j^T (x_i - \\bar{x})$."
    ]},
    { title: "12.2 Kernel PCA (KPCA)", points: [
      "Reference: Scholkopf, Smola, Muller (1998), 'Nonlinear component analysis as a kernel eigenvalue problem', Neural Computation. Idea: map samples nonlinearly into a feature space and do PCA there, using the kernel trick so the mapping is never computed explicitly (kernel eigenvalue problem on the $n \\times n$ kernel matrix $K_{ij} = k(x_i, x_j)$).",
      "Kernel trick (Boser, Guyon and Vapnik, 1992): with $\\Phi(x) = (x_1^2, \\sqrt{2}\\, x_1 x_2, x_2^2)^T$, $\\langle \\Phi(x), \\Phi(y) \\rangle = \\langle x, y \\rangle^2 =: k(x, y)$, so the dot product in the feature space $F$ can be computed in $\\mathbb{R}^2$. Any linear method that only involves inner products of input vectors can be nonlinearized this way (kernel machines). Linear PCA is the case $k(x, y) = x \\cdot y$; kernel PCA uses e.g. $k(x, y) = (x \\cdot y)^d$, i.e. linear PCA in $F$ after the map $\\Phi$.",
      "Examples (from Scholkopf and Smola, Learning with Kernels, 2002): KPCA with a Gaussian (RBF) kernel $k(x, y) = \\exp(-\\|x - y\\|^2 / 0.1)$ and with polynomial kernels of degree 1, 2, 3, 4 on toy data; it can extract nonlinear structure that linear PCA misses."
    ]},
    { title: "12.3 Multi-Dimensional Scaling (MDS)", points: [
      "Other names: PCoA (Principal Coordinates Analysis), Torgerson scaling, Torgerson-Gower scaling; ALSCAL (Alternative Least-Square SCALing). Variants: classical MDS, metric MDS (mMDS), non-metric MDS (nMDS), generalized MDS (GMD).",
      "Basic idea: show high-dimensional data or relation data in 2-D coordinates that preserve the original distance/similarity relations. Input is a relation matrix (matrix of pairwise distances or similarities); output is a 2D/3D configuration for visualization.",
      "Example: from the table of distances between 9 US cities (Boston, NY, DC, Miami, Chicago, Seattle, SF, LA, Denver), MDS recovers a 2-D map of the cities. It finds low-dimensional points $x_i$ minimizing a stress between their distances and the given dissimilarities $\\delta_{ij}$: $\\mathrm{Stress} = \\sum (\\|x_i - x_j\\| - \\delta_{ij})^2$, or the normalized form $\\mathrm{Stress} = \\sqrt{\\sum (f(x) - d)^2 / \\sum d}$."
    ]},
    { title: "12.4 Manifold Learning", points: [
      "Motivating question: is there an underlying structure in the data (sample set)? Swiss roll example (a 2D sheet rolled up in 3D), compared with a 'Chinese steamed roll'. Manifold learning is a quickly-growing subfield of machine learning based on the assumption that observed data lie on a low-dimensional manifold embedded in a higher-dimensional space (arXiv:2011.01307). A manifold is a set of points that locally resembles Euclidean space (a topologically closed surface or its analog in three or more dimensions).",
      "Nonlinear dimensionality reduction, two landmark methods published in Science 290 (2000): Isomap (Tenenbaum, de Silva, Langford) and LLE (Roweis and Saul). Informative website: scikit-learn manifold learning page.",
      "Isomap (isometric feature mapping). On the Swiss roll, the Euclidean distance between two points in the high-D input space may not reflect their intrinsic similarity, measured by the geodesic distance along the manifold. Steps: (1) construct the neighborhood graph $G$: connect $i$ and $j$ if $d_X(i,j) < \\epsilon$ ($\\epsilon$-Isomap) or if $i$ is one of the $K$ nearest neighbors of $j$ ($K$-Isomap), with edge lengths $d_X(i,j)$; (2) compute shortest paths: initialize $d_G(i,j) = d_X(i,j)$ if $i,j$ are linked and $\\infty$ otherwise, then for each $k = 1, \\dots, N$ replace $d_G(i,j)$ by $\\min\\{d_G(i,j), d_G(i,k) + d_G(k,j)\\}$, giving the geodesic distances $D_G = \\{d_G(i,j)\\}$; (3) construct the $d$-dimensional embedding minimizing $E = \\|\\tau(D_G) - \\tau(D_Y)\\|_{L^2}$: with $\\lambda_p$ the $p$-th eigenvalue (decreasing order) of $\\tau(D_G)$ and $v_p^i$ the $i$-th component of its eigenvector, the $p$-th coordinate of $y_i$ is $\\sqrt{\\lambda_p}\\, v_p^i$. Examples: face images arranged by up-down pose, left-right pose and lighting direction; handwritten '2's arranged by bottom-loop and top-arch articulation. A further example is from Chaolin Zhang and X. Zhang (2004).",
      "LLE (locally linear embedding). Steps: (1) select the neighbors of each data point $X_i$ (e.g. its $K$ nearest neighbors); (2) reconstruct with linear weights: compute the weights $W_{ij}$ that best reconstruct $X_i$ from its neighbors, a constrained least-squares problem $\\min_W \\varepsilon(W) = \\sum_i |X_i - \\sum_j W_{ij} X_j|^2$ (eq. 1); (3) map to embedded coordinates: with $W$ fixed, find the low-D vectors $Y_i$ by $\\min_Y \\Phi(Y) = \\sum_i |Y_i - \\sum_j W_{ij} Y_j|^2$ (eq. 2), solved by the smallest eigenmodes of the sparse symmetric matrix $M_{ij} = \\delta_{ij} - W_{ij} - W_{ji} + \\sum_k W_{ki} W_{kj}$ (eq. 3). Although $W$ and $Y$ come from linear algebra, reconstructing points only from their neighbors can give highly nonlinear embeddings. Examples: face images mapped by the first two LLE coordinates; words arranged in a continuous semantic space."
    ]},
    { title: "12.5 Stochastic Embedding with t-SNE", points: [
      "Classification of methods: global methods (PCA, KPCA, MDS) versus local methods (Isomap, LLE). Question: can we do both (preserve global and local structure)?",
      "SNE (Stochastic Neighbor Embedding; Hinton and Roweis, NIPS 2002): turn the distance matrix of the high-D data into neighborhood distributions (Gaussian), do the same for the low-D data, and make the two stochastic neighbor relations match by minimizing a KL divergence.",
      "High-D neighborhood model: $p_{j|i} = \\dfrac{\\exp(-\\|x_i - x_j\\|^2 / 2\\sigma_i^2)}{\\sum_{k \\ne i}\\exp(-\\|x_i - x_k\\|^2 / 2\\sigma_i^2)}$, the probability that point $j$ is chosen as the neighbor of point $i$. It is global (considers all data, not only close ones) and local (closer samples have higher probability). $\\sigma_i$ is set by hand or found by binary search so that the entropy of the neighbor distribution equals $\\log k$, where $k$ is the effective number of local neighbors or 'perplexity' (chosen by hand).",
      "Low-D neighborhood model: $q_{j|i} = \\dfrac{\\exp(-\\|y_i - y_j\\|^2)}{\\sum_{k \\ne i}\\exp(-\\|y_i - y_k\\|^2)}$. Cost function: sum of KL divergences $C = \\sum_i KL(P_i \\| Q_i) = \\sum_i\\sum_j p_{j|i}\\log\\dfrac{p_{j|i}}{q_{j|i}}$.",
      "KL divergence recap: for a discrete variable with pdf $p(x)$, information content $-\\log p(x)$, entropy $H(p) = -\\sum_x p(x)\\log p(x)$. For another pdf $q(x)$, $KL(p \\| q) = \\sum_x p(x)\\log\\dfrac{p(x)}{q(x)} = \\sum_x p(x)\\log p(x) - \\sum_x p(x)\\log q(x)$ (relative entropy of $q$ with regard to $p$). Note $KL(p \\| q) \\ge 0$ but usually $KL(p \\| q) \\ne KL(q \\| p)$, so it is not a true 'distance'.",
      "Problems of SNE: the cost is hard to optimize, and there is a crowding problem (also present in many local methods such as LLE): in the low-D space there is not enough room to place moderately distant points, so they get crushed together.",
      "t-SNE (van der Maaten and Hinton, JMLR 2008) redefines SNE with (1) a symmetric measure for the high-D similarities, $p_{ij} = (p_{j|i} + p_{i|j})/2n$, and (2) a Student t-distribution with one degree of freedom (heavy-tailed) instead of a Gaussian in the low-D space: $q_{ij} = \\dfrac{(1 + \\|y_i - y_j\\|^2)^{-1}}{\\sum_{k \\ne l}(1 + \\|y_k - y_l\\|^2)^{-1}}$. Compared with a Gaussian, the heavy tail makes close points closer and far points farther in the low-D map, which relieves crowding. Cost $C = KL(P \\| Q) = \\sum_i \\sum_j p_{ij}\\log(p_{ij}/q_{ij})$; gradient $\\dfrac{\\delta C}{\\delta y_i} = 4\\sum_j (p_{ij} - q_{ij})(y_i - y_j)(1 + \\|y_i - y_j\\|^2)^{-1}$, versus SNE's $\\dfrac{\\delta C}{\\delta y_i} = 2\\sum_j (p_{j|i} - q_{j|i} + p_{i|j} - q_{i|j})(y_i - y_j)$.",
      "Optimization (Algorithm 1 of van der Maaten and Hinton): choose the perplexity $Perp$, the number of iterations $T$, the learning rate $\\eta$ and the momentum $\\alpha(t)$; compute $p_{j|i}$ with perplexity $Perp$ and set $p_{ij} = (p_{j|i} + p_{i|j})/2n$; sample the initial solution $\\mathcal{Y}^{(0)}$ from $\\mathcal{N}(0, 10^{-4} I)$; for $t = 1, \\dots, T$, compute $q_{ij}$ and the gradient, then update $\\mathcal{Y}^{(t)} = \\mathcal{Y}^{(t-1)} + \\eta \\dfrac{\\delta C}{\\delta \\mathcal{Y}} + \\alpha(t)\\left(\\mathcal{Y}^{(t-1)} - \\mathcal{Y}^{(t-2)}\\right)$ (gradient descent with momentum).",
      "t-SNE on MNIST digits and fashion MNIST gives well-separated clusters (compare PCA).",
      "Warnings (Wattenberg et al., 'How to use t-SNE effectively', distill.pub 2016): hyperparameters (perplexity) really matter; cluster sizes might mean nothing; cluster shapes might mean nothing; distances between clusters might mean nothing.",
      "Reminder on using t-SNE (and many other local/hybrid methods): convenient and powerful for 2D visualization, but coordinates do not mean anything (unlike PCA); 'distance' does not mean anything (unlike PCA); close proximity is highly informative while distant proximity is not very interesting; one cannot rationalise distances or add in more data. It is a method for data visualization, not for feature extraction (ref. Simon Andrews)."
    ]},
    { title: "12.6 UMAP", points: [
      "UMAP (Uniform Manifold Approximation and Projection for dimension reduction; McInnes and Healy, arXiv:1802.03426): 'a useful tool for embedding complex structural relationships into more comprehensible representations'.",
      "General steps: (1) choose the distance measure (depending on domain knowledge and data); (2) build a k-nearest-neighbor graph (local versus global structure); (3) weight that neighbor graph (local relative notion of distance); (4) symmetrize the neighbor graph ('mutual neighborhood'; may distort structure); (5) embed the graph into a metric space (stochastic algorithm).",
      "Theory view: encode topological structure and local distances via simplicial complexes; merge the inconsistent local metric views by fuzzy sets; embed the topological structure onto a Euclidean space, optimizing to preserve the distance structure in the topological representation.",
      "UMAP on MNIST digits and fashion MNIST. Compared with t-SNE: better performance, more popular, 'equally risky' (equally easy to over-interpret). Two useful websites: distill.pub 'misread t-SNE' and pair-code 'understanding UMAP' (interactive demonstrations of the effect of hyperparameters).",
      "Reminder: do not over-interpret visualization results: hyperparameters really matter; cluster sizes, cluster shapes and distances between clusters may mean nothing. The TensorFlow Embedding Projector is a tool for exploring such embeddings."
    ]},
    { title: "12.7 Discussion", points: [
      "Goal: find meaningful representations of high-D data in a low-D space for visualization (of underlying relations), for classification or clustering, and for understanding underlying structure and relations in the data.",
      "Always try to see the data before and beyond computing, but do not be fooled by the idiom 'seeing is believing'. Homework 8: weekly summary; use t-SNE or UMAP on MNIST and compare with a PCA plot; advanced: learn the math of UMAP."
    ]}
  ],
  formulas: [
    ["Covariance matrix", "$\\Sigma = E[(x - E[x])(x - E[x])^T]$"],
    ["Variance of a projection", "$\\text{var}(y) = a^T \\Sigma a$"],
    ["PCA Lagrangian", "$L(a) = a^T \\Sigma a - \\lambda(a^T a - 1)$"],
    ["PCA eigenproblem", "$\\Sigma a = \\lambda a$, $\\text{var}(y_i) = \\lambda_i$"],
    ["Total variance preserved", "$\\sum_{i=1}^{d} \\lambda_i = \\text{tr}(\\Sigma)$"],
    ["Fraction of variance in first k PCs", "$\\displaystyle \\frac{\\sum_{i=1}^{k}\\lambda_i}{\\sum_{i=1}^{d}\\lambda_i}$"],
    ["PCA transform and reverse", "$y = A^T(x - \\bar{x}),\\quad x = \\bar{x} + A y$"],
    ["Small-matrix trick (d much larger than n)", "$X^T X v = \\mu v \\Rightarrow a = X v / \\sqrt{\\mu}$ is an eigenvector of $X X^T$"],
    ["Kernel matrix (KPCA)", "$K_{ij} = k(x_i, x_j)$, e.g. $k(x, y) = \\exp(-\\|x - y\\|^2/0.1)$"],
    ["MDS stress", "$\\displaystyle \\mathrm{Stress} = \\sum (\\|x_i - x_j\\| - \\delta_{ij})^2$"],
    ["Isomap shortest-path update", "$d_G(i,j) \\leftarrow \\min\\{d_G(i,j),\\ d_G(i,k) + d_G(k,j)\\}$"],
    ["Isomap embedding", "$\\min E = \\|\\tau(D_G) - \\tau(D_Y)\\|_{L^2}$; $p$-th coordinate of $y_i$ is $\\sqrt{\\lambda_p}\\, v_p^i$"],
    ["LLE reconstruction weights", "$\\displaystyle \\min_W \\varepsilon(W) = \\sum_i \\Big|X_i - \\sum_j W_{ij}X_j\\Big|^2$"],
    ["LLE embedding", "$\\displaystyle \\min_Y \\Phi(Y) = \\sum_i \\Big|Y_i - \\sum_j W_{ij}Y_j\\Big|^2$"],
    ["LLE eigenproblem matrix", "$M_{ij} = \\delta_{ij} - W_{ij} - W_{ji} + \\sum_k W_{ki} W_{kj}$"],
    ["SNE high-D neighbor probability", "$\\displaystyle p_{j|i} = \\frac{\\exp(-\\|x_i - x_j\\|^2/2\\sigma_i^2)}{\\sum_{k \\ne i}\\exp(-\\|x_i - x_k\\|^2/2\\sigma_i^2)}$"],
    ["Perplexity", "$\\sigma_i$ chosen so that entropy of $P_i$ equals $\\log k$ ($k$ = perplexity)"],
    ["KL divergence", "$\\displaystyle KL(p \\| q) = \\sum_x p(x)\\log\\frac{p(x)}{q(x)} \\ge 0$"],
    ["SNE cost", "$\\displaystyle C = \\sum_i KL(P_i \\| Q_i)$"],
    ["t-SNE symmetric high-D similarity", "$\\displaystyle p_{ij} = \\frac{p_{j|i} + p_{i|j}}{2n}$"],
    ["t-SNE low-D similarity", "$\\displaystyle q_{ij} = \\frac{(1 + \\|y_i - y_j\\|^2)^{-1}}{\\sum_{k \\ne l}(1 + \\|y_k - y_l\\|^2)^{-1}}$"],
    ["t-SNE gradient", "$\\displaystyle \\frac{\\partial C}{\\partial y_i} = 4\\sum_j (p_{ij} - q_{ij})(y_i - y_j)(1 + \\|y_i - y_j\\|^2)^{-1}$"]
  ],
  terms: [
    ["Principal component", "Linear combination of the original variables with maximal variance, uncorrelated with earlier PCs; given by eigenvectors of the covariance matrix."],
    ["Scree plot", "Plot of eigenvalues used to choose the number of PCs."],
    ["Eigenfaces", "PCs of face images, used to represent and classify faces."],
    ["Kernel PCA", "PCA in a kernel-induced feature space; nonlinear component analysis."],
    ["Multidimensional scaling (MDS)", "Embeds objects in low-D coordinates preserving pairwise distances/similarities (PCoA, Torgerson scaling)."],
    ["Manifold", "Low-dimensional set embedded in a higher-dimensional space, locally Euclidean."],
    ["Swiss roll", "Standard example of a 2D manifold rolled up in 3D."],
    ["Isomap", "Geodesic distances from a neighborhood graph followed by MDS."],
    ["Geodesic distance", "Shortest distance along the manifold, approximated by graph shortest paths."],
    ["LLE", "Preserves local linear reconstruction weights of neighbors in the embedding."],
    ["Global vs local methods", "PCA/KPCA/MDS are global; Isomap/LLE are local."],
    ["SNE", "Stochastic neighbor embedding: match Gaussian neighbor distributions in high and low D by KL divergence."],
    ["Perplexity", "Effective number of local neighbors; hyperparameter controlling $\\sigma_i$."],
    ["Crowding problem", "Too little room in low-D for moderately distant points; they collapse together."],
    ["t-SNE", "SNE with symmetric similarities and a Student t (1 d.o.f.) distribution in low-D."],
    ["KL divergence", "Asymmetric, non-negative measure of difference between two distributions."],
    ["UMAP", "kNN-graph, fuzzy-simplicial-set based embedding; faster and more popular alternative to t-SNE."],
    ["Over-interpretation of embeddings", "Cluster size, shape and between-cluster distances in t-SNE/UMAP may mean nothing."]
  ],
  takeaways: [
    "PCA finds orthogonal directions of maximal variance as eigenvectors of the covariance matrix (eigenvalues = variances); KPCA and MDS extend it to nonlinear (kernel) and distance-based settings.",
    "Isomap (graph geodesic distances + MDS-style embedding) and LLE (local linear reconstruction) assume data lie on a low-dimensional manifold; t-SNE and UMAP combine local and global information using neighbor probabilities and KL-type objectives.",
    "t-SNE uses a heavy-tailed t distribution to avoid crowding, but t-SNE/UMAP pictures are for visualization only: hyperparameters matter and cluster size, shape and distance may be meaningless."
  ]
};
