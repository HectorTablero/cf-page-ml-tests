// Lecture 4 — Nonlinear and Nearest-Neighbor Classifiers (format: see lectures.js)
ML.questions[4] = {
  easy: [
    { q: "The 1-NN rule assigns a new sample $x$ to…", o: ["*the class of the single closest training sample", "the class with the most training samples", "the class whose mean is farthest from $x$", "a random class"] },
    { x: "adv", q: "The Manhattan (city-block) distance between $x_k$ and $x_l$ is…", o: ["*$\\sum_i |x_{ki} - x_{li}|$", "$\\sqrt{\\sum_i (x_{ki} - x_{li})^2}$", "$\\max_i |x_{ki} - x_{li}|$", "$(x_k - x_l)^\\top Q (x_k - x_l)$"] },
    { x: "adv", q: "The Chebyshev distance between $x_k$ and $x_l$ is…", o: ["*$\\max_i |x_{ki} - x_{li}|$", "$\\sum_i |x_{ki} - x_{li}|$", "$\\sqrt{\\sum_i (x_{ki} - x_{li})^2}$", "$\\min_i |x_{ki} - x_{li}|$"] },
    { x: "adv", q: "The Minkowski distance of order $s = 2$ is the…", o: ["*Euclidean distance", "Manhattan distance", "Chebyshev distance", "Hamming distance"] },
    { q: "Why is $k$ often chosen odd in two-class $k$-NN?", o: ["*To avoid ties in the vote", "To make training faster", "Because even $k$ always overfits", "To keep the boundary linear"] },
    { q: "Which are practical challenges of nearest-neighbor classifiers?", o: ["*Memory: all training samples must be stored", "*Computation: each query is compared with many samples", "*Sensitivity to noisy samples", "They need gradient descent training"] },
    { q: "“Training” a nearest-neighbor classifier essentially consists of…", o: ["*storing the labeled training samples", "running back-propagation", "solving a quadratic program", "computing class covariance matrices"] },
    { x: "adv", q: "The main goal of the condensed nearest-neighbor (CNN) method is to…", o: ["*reduce storage by keeping only a few representative samples", "remove samples in the overlapping region", "learn a new distance metric", "increase $k$ automatically"] },
    { q: "The main goal of the editing nearest-neighbor method is to…", o: ["*remove samples in the overlapping (confusing) region between classes", "keep only boundary samples to save memory", "add synthetic samples", "speed up the search with a tree"] },
    { q: "A piecewise linear classifier…", o: ["*approximates a nonlinear boundary with several linear pieces, one per subclass", "uses one hyperplane per pair of samples", "is always identical to QDA", "cannot handle more than two classes"] },
    { q: "True or false: the nearest neighbor method needs no training beyond storing the samples.", o: ["*True", "False"] },
    { q: "True or false: in $k$-NN, a larger $k$ always gives a lower test error.", o: ["True", "*False"] },
    { q: "True or false: a $k$-NN decision can be explained by showing the neighbors it was based on.", o: ["*True", "False"] }
  ],
  medium: [
    { q: "As $N \\to \\infty$, the asymptotic 1-NN error $P_1$ relates to the Bayes error $P^*$ as…", o: ["*$P^* \\le P_1 \\le 2P^*$", "$P_1 \\le P^*$", "$P_1 = P^*$", "$2P^* \\le P_1 \\le 3P^*$"] },
    { x: "adv", q: "When should you prefer QDA over LDA?", o: ["*When the training set is large", "*When the data are roughly normally distributed", "*When the class covariance matrices differ", "When each class has very few samples"] },
    { q: "The nearest-neighbor classifier is the extreme case of a piecewise linear classifier in which…", o: ["*every training sample is its own subclass", "there is only one subclass per class", "all subclasses share one hyperplane", "the number of subclasses equals the number of features"] },
    { x: "adv", q: "Branch-and-bound NN search, Rule 1: for query $x$, node mean $M_p$, node radius $r_p$ and current best distance $B$, the nearest neighbor cannot be in node $\\mathcal{X}_p$ if…", o: ["*$D(x, M_p) > B + r_p$", "$D(x, M_p) < B - r_p$", "$D(x, M_p) > r_p$", "$B > r_p$"] },
    { q: "With very many samples and $k \\ll N$, what does the asymptotic analysis say about increasing $k$?", m: 1, o: ["*The $k$-NN error $P_k$ decreases toward the Bayes error", "$P_k$ falls below the Bayes error", "$P_k$ rises to $2P^*$", "$k$ must equal $N$"] },
    { q: "How does the curse of dimensionality hurt nearest-neighbor methods?", o: ["*In high dimensions even the nearest neighbor can be far away, so enormous sample sizes are needed", "Distances cannot be computed in high dimensions", "$k$-NN becomes a linear classifier", "Training time grows exponentially with $k$"] },
    { q: "In which scenarios is $k$-NN a reasonable choice?", o: ["*Dimensionality is not too high", "*Sample size is not too small", "*Case-based interpretability is valued", "Very high-dimensional data with very few samples"] },
    { q: "Compared with a large $k$, a small $k$ in $k$-NN tends to give…", o: ["*more fragmented boundaries: lower bias, higher variance", "smoother boundaries: higher bias, lower variance", "a linear boundary", "the same boundary"] },
    { x: "adv", q: "In the condensing algorithm, what happens to a sample in the grab-bag set $X_G$ that is misclassified by the current store $X_S$?", o: ["*It is moved into $X_S$", "It is deleted", "It stays in $X_G$", "Its label is flipped"] },
    { x: "adv", q: "In 2-D, the set of points at a fixed Manhattan ($L_1$) distance from the origin forms…", o: ["*a diamond (a square rotated 45°)", "a circle", "an axis-aligned square", "a straight line"] },
    { q: "True or false: with infinitely many samples, the error of 1-NN is guaranteed to equal the Bayes error.", o: ["True", "*False"] },
    { q: "True or false: $k$-NN becomes less reliable in high dimensions because even the nearest neighbors may be far away.", o: ["*True", "False"] },
    { q: "True or false: in a two-class problem, choosing an even $k$ avoids tied votes.", o: ["True", "*False"] }
  ],
  hard: [
    { x: "adv", q: "With 1-NN pre-classification editing, the asymptotic 1-NN error becomes $P_1^E = \\dfrac{P_1}{2(1 - P_1)}$. If $P_1 = 0.2$, what is $P_1^E$?", o: ["*$0.125$", "$0.1$", "$0.25$", "$0.4$"] },
    { q: "For $c = 2$ classes and Bayes error $P^* = 0.1$, the tight 1-NN upper bound $P^*\\left(2 - \\dfrac{c}{c-1} P^*\\right)$ equals…", o: ["*$0.18$", "$0.20$", "$0.10$", "$0.19$"] },
    { x: "adv", q: "For $x = (0, 0)$ and $y = (6, 6)$, which statements are correct?", o: ["*The $L_1$ (Manhattan) distance is $12$", "*The $L_2$ (Euclidean) distance is about $8.49$", "*The Chebyshev distance is $6$", "The Minkowski distance of order $3$ is $12$"] },
    { x: "adv", q: "Both pruning rules of the branch-and-bound nearest-neighbor search rely on…", o: ["*the triangle inequality of the distance", "linear separability", "the Bayes decision rule", "Gaussian class densities"] },
    { q: "Which statements about the branch-and-bound nearest-neighbor algorithm are correct?", o: ["*Samples are organized as subsets in a tree", "*Each node is summarized by its mean and the largest distance from that mean", "*Individual samples are compared only in the end nodes", "It returns only an approximate nearest neighbor"] },
    { q: "In QDA each class has its own covariance $\\Sigma_i$. The boundary becomes linear when…", o: ["*all class covariance matrices are equal", "all class means are equal", "the priors are equal", "the features are binary"] },
    { x: "adv", q: "Which statement about the condensed nearest-neighbor (CNN) method is correct?", m: 1, o: ["*It starts with a single sample in the store $X_S$", "It guarantees a lower test error than full 1-NN", "It first removes samples in the overlap region", "It requires $k \\ge 3$"] },
    { x: "adv", q: "Why is editing often applied before condensing?", o: ["*Editing removes noisy overlap samples first, so condensing keeps fewer and cleaner boundary samples", "Condensing cannot run on unedited data", "Editing increases the number of samples", "Editing turns $k$-NN into 1-NN"] },
    { x: "adv", q: "In a piecewise linear classifier, the discriminant of class $\\omega_i$ with subclass discriminants $g_i^l(x)$ is…", o: ["*$g_i(x) = \\max_l g_i^l(x)$", "$g_i(x) = \\sum_l g_i^l(x)$", "$g_i(x) = \\min_l g_i^l(x)$", "$g_i(x) = \\prod_l g_i^l(x)$"] },
    { q: "Without any speed-up, how many distance computations does one 1-NN query need with $N$ stored samples in $d$ dimensions?", o: ["*$N$, each costing $O(d)$", "$\\log N$", "$d$", "$N^2$, each costing $O(1)$"] },
    { q: "True or false: editing improves nearest neighbor classification by removing confusing samples from the region where the classes overlap.", o: ["*True", "False"] },
    { q: "True or false: branch-and-bound search speeds up $k$-NN by returning neighbors that may not be the true nearest ones.", o: ["True", "*False"] }
  ]
};
