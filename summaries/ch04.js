// Lecture 4 summary — Nonlinear Classifiers and Nearest Neighbor Methods
ML.summaries[4] = {
  overview: "Turns from linear to nonlinear classifiers: quadratic discriminant analysis, piecewise linear classifiers, and then the extreme (laziest) piecewise-linear case, nearest neighbor (NN) and $k$-NN classification. Covers distance metrics, the choice of $k$, the asymptotic error bounds of NN versus the Bayes error, fast and reduced-storage variants (Branch-Bound search, editing, condensing) and the curse of dimensionality. The lecture opens with the course end-of-class goals and a self-assessment of skill levels.",
  sections: [
    { title: "4.0 Course goals and self-assessment", points: [
      "Skill levels used for self-assessment: A1 beginner, A2 basic user (apply simple concepts with guidance), B1 independent user (small problems with some autonomy), B2 proficient (apply to real-world problems and evaluate), C1 expert (design, implement, critically assess ML approaches), C2 mastery (innovate, teach, extend). Areas: mathematical foundations, basic ML concepts and methods, practical/computational skills, application and critical assessment, effective and critical use of AI tools.",
      "End-of-class goals: understand key ML concepts; understand ideas of major methods, their strengths, weaknesses and typical scenarios; know the basic principles and use of major methods; given a real-world problem, judge whether it can be formulated as an ML task, choose/propose/develop a method, design and implement experiments and evaluate; be aware of open questions and trends; use AI effectively and critically for studying ML."
    ]},
    { title: "4.1 Quadratic classifiers", points: [
      "Quadratic functions are perhaps the simplest nonlinear functions. Quadratic discriminant analysis (QDA): $g_i(x) = k_i^2 - (x - \\hat{m}_i)^\\top \\hat{\\Sigma}_i^{-1} (x - \\hat{m}_i)$, $i = 1, \\dots, C$, with class mean $\\hat{m}_i = \\frac{1}{N_i} \\sum_j x_j$ and covariance $\\hat{\\Sigma}_i = \\frac{1}{N_i - 1} \\sum_j (x_j - m_i)(x_j - m_i)^\\top$.",
      "Decision: class$(x) = \\arg\\max_i g_i(x)$.",
      "Choose QDA instead of LDA when the training set is large, the distribution is roughly normal, and the covariance matrices differ between classes."
    ]},
    { title: "4.2 Piecewise linear classifiers", points: [
      "Piecewise linearity can approximate any nonlinearity (comparison figure of linear, piecewise linear and quadratic classifiers).",
      "Each class $\\omega_i$ is divided into given subclasses $\\omega_i^1, \\dots, \\omega_i^{l_i}$, each with a linear discriminant $g_{il}(x) = w_{il} \\cdot x + w_{il0}$. The class discriminant is $g_i(x) = \\max_l g_{il}(x)$; decision: class$(x) = \\arg\\max_i g_i(x)$.",
      "Training algorithm: (1) initialise the number $l_i$ of subclasses per class and the weights $\\alpha_{il}(0)$. (2) For a sample $y_k \\in \\omega_j$ find the best subclass $m$ in its own class, $\\alpha_{jm}(t)^\\top y_k = \\max_l \\alpha_{jl}(t)^\\top y_k$; if it exceeds $\\alpha_{il}(t)^\\top y_k$ for all other-class subclasses, continue; otherwise find the other-class subclass $n$ with the largest discriminant and correct: $\\alpha_{jm}(t+1) = \\alpha_{jm}(t) + \\rho_k y_k$, $\\alpha_{in}(t+1) = \\alpha_{in}(t) - \\rho_k y_k$. (3) Repeat with the next sample until convergence."
    ]},
    { title: "4.3.1 Nearest neighbor methods", points: [
      "How many subclasses? The laziest choice is as many as there are samples: each sample is its own subclass with a minimal-distance classifier. This extreme case is the nearest-neighbor (NN) method.",
      "Sample set $S_N = \\{(x_1, \\theta_1), \\dots, (x_N, \\theta_N)\\}$, labels $\\theta_i \\in \\{1, \\dots, c\\}$, distance $\\delta(x_i, x_j)$ e.g. $\\lVert x_i - x_j \\rVert$. 1-NN rule: if $\\delta(x, x') = \\min_j \\delta(x, x_j)$ and $x'$ has label $\\theta'$, then $\\hat{\\omega}(x) = \\theta'$. Equivalent discriminant: $g_i(x) = \\min_k \\lVert x - x_i^k \\rVert$, choose $x \\in \\omega_j$ if $g_j(x) = \\min_i g_i(x)$.",
      "Question 1, which distance? Minkowski metric of order $s$: $\\delta = \\left(\\sum_i |x_{ki} - x_{li}|^s\\right)^{1/s}$; Euclidean ($L_2$) $\\delta_E = \\left((x_k - x_l)^\\top (x_k - x_l)\\right)^{1/2}$; city-block ($L_1$, Manhattan, taxicab) $\\delta = \\sum |x_{ki} - x_{li}|$; Chebyshev $\\delta = \\max_i |x_{ki} - x_{li}|$; squared (Mahalanobis-type) distance $(x_k - x_l)^\\top Q (x_k - x_l)$; nonlinear distances, e.g. $\\delta = 0$ if $\\delta_E < T$ and $H$ (a constant) otherwise. Taxicab example: all staircase paths have length 12 while the Euclidean straight line has length $6\\sqrt{2} \\approx 8.49$.",
      "Question 2, are fragmented decision boundaries good? Solution: $k$-NN, a generalisation of 1-NN. Discriminant $g_i(x) = k_i$, the number of samples of $\\omega_i$ among the $k$ nearest neighbors of $x$; decide $x \\in \\omega_j$ if $g_j(x) = \\max_i g_i(x)$ (majority vote).",
      "Choice of $k$: avoid ties in voting (e.g. odd $k$ for two classes); balance according to sample size and complexity; larger $k$ gives smoother boundaries (Hastie et al. figures); this is the bias-variance trade-off (small $k$: low bias, high variance; large $k$: high bias, low variance)."
    ]},
    { title: "4.3.2 Asymptotic errors of nearest neighbor methods", points: [
      "Question 3: how well does it work? For i.i.d. samples, the asymptotic ($N \\to \\infty$) error rate $P_1$ of NN compared with the Bayes error $P^*$ (the smallest possible error with known distributions) satisfies $P^* \\le P_1 \\le P^*\\left(2 - \\frac{c}{c-1} P^*\\right)$, where $c$ is the number of classes. Thus $P^* \\le P_1 \\le 2P^*$: NN is at worst twice the Bayes error.",
      "The same bounds hold for $k$-NN's asymptotic error $P_k$: $P^* \\le P_k \\le P^*\\left(2 - \\frac{c}{c-1} P^*\\right)$, or $P^* \\le P_k \\le 2P^*$; as $N \\to \\infty$ and $k$ increases (with $k \\ll N$), $P_k$ decreases (approaching $P^*$).",
      "Lecturer's point: so easy and so good, no real 'learning' is needed, just memorise all training samples and compare. Challenges: may not work when $N$ is small, risky when data are noisy, huge memory and computation cost."
    ]},
    { title: "4.3.3 Improved nearest neighbor methods", points: [
      "Challenges of NN: store all training samples (memory), compare with all samples (computation), and sensitivity to noisy data.",
      "Fast $k$-NN idea: reduce online time by offline preparation. Branch-Bound (BB) algorithm: organise samples as subsets in a tree, represent a subset (node) with few parameters, compare with nodes instead of all samples, and compare with individual samples only at end nodes. Two procedures: (1) divide samples into subsets (e.g. by clustering) and store $M_p$, $r_p$ and all $D(x_i, M_p)$ for node subset $\\mathcal{X}_p$; (2) search the tree with the BB algorithm.",
      "Symbols: $\\mathcal{X}_p$ subset of node $p$; $N_p$ its size; $M_p$ its sample mean; $r_p = \\max_{x_i \\in \\mathcal{X}_p} D(x_i, M_p)$, the farthest distance from the center; $B$ the current nearest distance found.",
      "Rule 1: for a new sample $x$ and node $\\mathcal{X}_p$, if $D(x, M_p) > B + r_p$ the nearest neighbor of $x$ cannot be in $\\mathcal{X}_p$. Rule 2: for $x_i \\in \\mathcal{X}_p$, if $D(x, M_p) > B + D(x_i, M_p)$ then $x_i$ is not the nearest neighbor.",
      "BB steps: (1) initialise $B = \\infty$, $L = 1$, $p = 0$; (2) expand: put children of the current node in the Active Table of the level and compute $D(x, M_p)$; (3) check: remove nodes with $D(x, M_p) > B + r_p$ (Rule 1); (4) trace back: if the table is empty go up a level ($L = L - 1$; stop if $L = 0$), else continue; (5) choose the nearest node (smallest $D(x, M_p)$) as current; if at the end level go to 6, else $L = L + 1$ and go to 2; (6) for each $x_i$ in the node apply Rule 2, otherwise compute $D(x, x_i)$ and if $< B$ update $NN = i$, $B = D(x, x_i)$; then go to 3. Output $x_{NN}$ and $B$. For $k$-NN only step 6 is modified.",
      "Editing NN: samples in the class-overlap (confusing) zone confuse the algorithm; pre-classify to detect them, remove them (can be repeated for multiple rounds if samples suffice). Asymptotic error of 1-NN with 1-NN pre-classification editing: $P_1^E = P_1 / (2[1 - P_1])$ (compare $P^* \\le P_1 \\le 2P^*$).",
      "Condensed NN (CNN): find a few representative samples to cut storage. Split $\\mathcal{X}_N$ into $\\mathcal{X}_S$ and $\\mathcal{X}_G$; start with one sample in $\\mathcal{X}_S$ and all others in $\\mathcal{X}_G$; for each sample in $\\mathcal{X}_G$, if it is classified correctly using $\\mathcal{X}_S$ it stays, otherwise it moves to $\\mathcal{X}_S$; iterate; finally use only $\\mathcal{X}_S$. Can be combined with editing."
    ]},
    { title: "4.3.4 Discussion on nearest neighbor methods", points: [
      "Curse of dimensionality: in high-dimensional space the nearest neighbor can actually be far away, and tremendous numbers of samples are needed. The nice theoretical conclusions depend on the assumption that nearest neighbors are sufficiently close.",
      "When to prefer $k$-NN: dimensionality not too high, sample size not too small, and when interpretability by case-based decision is wanted.",
      "How to choose $k$ in practice: avoid ties and balance according to sample size and complexity (bias-variance trade-off)."
    ]}
  ],
  formulas: [
    ["Quadratic discriminant", "$g_i(x) = k_i^2 - (x - \\hat{m}_i)^\\top \\hat{\\Sigma}_i^{-1} (x - \\hat{m}_i)$"],
    ["Class mean / covariance", "$\\displaystyle \\hat{m}_i = \\frac{1}{N_i} \\sum x_j,\\quad \\hat{\\Sigma}_i = \\frac{1}{N_i - 1} \\sum (x_j - m_i)(x_j - m_i)^\\top$"],
    ["Piecewise linear discriminant", "$g_i(x) = \\max_l g_{il}(x),\\quad g_{il}(x) = w_{il} \\cdot x + w_{il0}$"],
    ["Piecewise linear correction", "$\\alpha_{jm} \\leftarrow \\alpha_{jm} + \\rho_k y_k,\\quad \\alpha_{in} \\leftarrow \\alpha_{in} - \\rho_k y_k$"],
    ["1-NN rule", "$\\hat{\\omega}(x) = \\theta'$ where $x' = \\arg\\min_j \\delta(x, x_j)$"],
    ["NN discriminant", "$g_i(x) = \\min_k \\lVert x - x_i^k \\rVert$"],
    ["Minkowski metric", "$\\displaystyle \\delta(x_k, x_l) = \\left(\\sum_i |x_{ki} - x_{li}|^s\\right)^{1/s}$"],
    ["City-block / Chebyshev", "$\\displaystyle \\sum_i |x_{ki} - x_{li}|  \\;/\\;  \\max_i |x_{ki} - x_{li}|$"],
    ["k-NN discriminant", "$g_i(x) = k_i$  (class count among $k$ neighbors), decide $\\arg\\max_i g_i$"],
    ["Asymptotic NN error bound", "$\\displaystyle P^* \\le P_1 \\le P^*\\left(2 - \\frac{c}{c-1} P^*\\right) \\le 2P^*$"],
    ["BB Rule 1", "$D(x, M_p) > B + r_p \\Rightarrow$ prune node $p$"],
    ["BB Rule 2", "$D(x, M_p) > B + D(x_i, M_p) \\Rightarrow x_i$ is not the NN"],
    ["Edited 1-NN error", "$\\displaystyle P_1^E = \\frac{P_1}{2[1 - P_1]}$"]
  ],
  terms: [
    ["QDA", "Quadratic discriminant analysis: Gaussian-style quadratic discriminant with class-specific covariance."],
    ["Piecewise linear classifier", "Classifier whose class discriminant is the max of several linear subclass discriminants."],
    ["Subclass", "A sub-group inside a class, each with its own linear discriminant."],
    ["Nearest neighbor (1-NN)", "Assign the label of the closest training sample; every sample is a subclass."],
    ["k-NN", "Majority vote among the $k$ nearest training samples."],
    ["Minkowski / Euclidean / Manhattan / Chebyshev", "Distance families of order $s$ = general, 2, 1, $\\infty$."],
    ["Bayes error P*", "Smallest achievable error rate when class distributions are known."],
    ["Asymptotic error", "Error rate as the number of training samples $N \\to \\infty$."],
    ["Branch-Bound (BB) algorithm", "Tree-based fast NN search using node center $M_p$ and radius $r_p$ to prune."],
    ["Editing NN", "Remove samples in the overlapping/confusing zone found by pre-classification."],
    ["Condensed NN", "Keep only a small representative subset that still classifies the rest correctly."],
    ["Curse of dimensionality", "In high-D space neighbors are far away, so NN needs enormous samples."],
    ["Bias-variance trade-off", "Choosing $k$ (model complexity) balances bias against variance."],
    ["Lazy learning", "No training; memorise all samples and compare at test time."]
  ],
  takeaways: [
    "Nearest neighbor is the laziest piecewise-linear classifier: asymptotically at most twice the Bayes error, with no training, but it costs memory and computation and suffers from noise and high dimensionality.",
    "Use $k$-NN when dimensionality is not too high, samples are not too few, and case-based interpretability matters; choose $k$ to avoid ties and balance bias and variance."
  ]
};
