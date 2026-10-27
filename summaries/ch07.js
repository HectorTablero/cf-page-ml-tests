// Lecture 7 summary — Feature Selection and Extraction for Classification
ML.summaries[7] = {
  overview: "Covers feature engineering for classification: why select or extract features, criteria for class separability (distance, distribution overlap, information-theoretic), search strategies for feature selection (exhaustive, branch-and-bound, sequential, genetic algorithm), filter/wrapper/embedded strategies with R-SVM and SVM-RFE, feature extraction by eigen-decomposition and the K-L transform (PCA), and the crucial experimental-design lesson that feature selection must be inside the cross-validation loop.",
  sections: [
    { title: "7.1 Introduction", points: [
      "A typical ML/PR system: raw features then feature selection then feature extraction then classifier (hand-crafted features, 'feature engineering'), versus end-to-end learning.",
      "Feature acquisition gives raw/initial features, real-valued or nominal. Feature selection chooses $m_1$ features from the $D$ original features ($m_1 < D$). Feature extraction/transformation obtains $m_2$ new features from the $D$ original ones (usually $m_2 < D$), typically by a linear map $y = Wx$.",
      "Why: noisy original features, computational considerations, finding key features for downstream tasks.",
      "Two elements: criteria (the metric evaluating the goodness of features for classification) and algorithms (selection algorithms; extraction/transformation algorithms)."
    ]},
    { title: "7.2 Metrics for class separability of features", points: [
      "Ideal criterion would be the error rate, but it is usually not available; instead use separability metrics related to error rate but easier to compute (based on assumptions about data and classes): distance-based, distribution-overlap, entropy/mutual information, statistical tests of difference between classes.",
      "7.2.1 Distance-based: average distance between classes $J_d = \\frac{1}{2} \\sum_i \\sum_j P_i P_j \\frac{1}{n_i n_j} \\sum_k \\sum_l \\delta(x_k^{(i)}, x_l^{(j)})$, with priors $P_i$ and sample distances $\\delta$. Using scatter matrices, $J_d = \\operatorname{tr}(S_w + S_b)$-type quantities (related to Fisher's criterion $J_F = (\\tilde{m}_1 - \\tilde{m}_2)^2 / (\\tilde{S}_1 + \\tilde{S}_2)$).",
      "Common scatter-based metrics (larger is better): $J_1 = \\operatorname{tr}(S_w + S_b)$; $J_2 = \\operatorname{tr}(S_w^{-1} S_b)$; $J_3 = \\ln|S_w^{-1} S_b|$; $J_4 = \\operatorname{tr} S_b / \\operatorname{tr} S_w$; $J_5 = |S_w + S_b| / |S_w|$ (reconstructed from the garbled slide text following the standard forms).",
      "7.2.2 Distribution-based (measure the overlap of two class-conditional distributions; larger is better): Bhattacharyya distance $J_B = -\\ln \\int \\sqrt{p(x \\mid \\omega_1) p(x \\mid \\omega_2)}\\, dx$; Chernoff distance $J_C = -\\ln \\int p^s(x \\mid \\omega_1) p^{1-s}(x \\mid \\omega_2)\\, dx$; divergence $J_D = \\int [p(x \\mid \\omega_1) - p(x \\mid \\omega_2)] \\ln[p(x \\mid \\omega_1)/p(x \\mid \\omega_2)]\\, dx$. Cases: separable, partially separable, not separable.",
      "7.2.3 Information-theoretic: Shannon entropy (1949) $H = -\\sum_i p_i \\log_2 p_i$. Examples: four equiprobable outcomes $H = -4 \\times 0.25 \\times \\log_2 0.25 = 2$; $(0, 0.5, 0, 0.5)$ gives 1; $(1, 0, 0, 0)$ gives 0. The entropy of the class posterior given a feature, $H = -\\sum_i P(\\omega_i \\mid x) \\log_2 P(\\omega_i \\mid x)$, is an 'impurity': smaller is better for classification.",
      "Claude E. Shannon (1916–2001): Michigan B.S. 1936, MIT M.S. 1937 (thesis: A Symbolic Analysis of Relay and Switching Circuits) and Ph.D. 1940 (An Algebra for Theoretical Genetics); Bell Labs, MIT, IAS."
    ]},
    { title: "7.3 Searching for the best features", points: [
      "Task: find the best $d$ features from $D$ candidates. The challenge is the optimal combination (not the best single features) and the huge search space $C(D,d) = D!/((D-d)!\\,d!)$: $D=100$, $d=2$ gives 4950; $d=3$ gives 161,700; $d=10$ gives $1.73 \\times 10^{13}$; $d=50$ gives $1.0 \\times 10^{29}$; $D=1000$, $d=2$ gives 499,500; $D=10000$, $d=2$ gives $4.9995 \\times 10^{7}$. Strategies: enumeration (optimal), heuristic (sub-optimal); bottom-up, top-down.",
      "7.3.1 Optimal search. Enumeration of all combinations is suitable when $D$ or $D - d$ is small.",
      "Branch-and-Bound (BB) feature selection: organise all combinations as an ordered tree so the search finishes without visiting the whole tree. Top-down search with trace-back. Requirement: the criterion must be monotonic (does not increase when features are removed). The tree grows as the search proceeds (unlike BB for NN, where the tree is built beforehand).",
      "BB rules: root at level 0 contains all features; each node drops one feature, leaf nodes are selected combinations; avoid identical combinations in the tree; keep the current maximum as bound $B$ ($B = 0$ at start); put the features least likely to be dropped (dropping them gives the smallest metric) leftmost in each layer; search from the right-hand branch; features in left nodes of the same layer are not dropped at the current node or its descendants; go back when a node's criterion $J < B$; update $B$ when a leaf is reached, then go back; put dropped features back when going back; when the search stops at the root, the leaf that last updated $B$ is the optimal combination.",
      "BB is optimal when the criterion is monotonic and saves the most when $d \\approx D/2$ (as printed on the slide). Example: choosing 12 of 24 features: enumeration needs $C(24,12) = 2{,}704{,}156$ evaluations, BB only about 13,369 nodes.",
      "7.3.2 Sub-optimal search: combination of top single features; SFS (sequential forward selection, bottom-up, add one feature per step); generalized SFS (add several features per step); SBS (sequential backward selection, top-down, eliminate one per step); generalized SBS; L-R selection (add $L$ features then eliminate $R$ features, repeat).",
      "7.3.3 Genetic algorithm (GA): a stochastic search ('evolutionary computing') from the 1960s–70s by John H. Holland (Michigan Ph.D. student; 'teaching computers how to have sex'); book Adaptation in Natural and Artificial Systems (MIT Press, 1975). Key factors in evolution: inheritance, variation (point mutation, asexual; recombination, sexual) and selection; GA uses variation-selection for optimisation.",
      "GA for choosing $d$ of $D$ features: encode a chromosome as a 0/1 string of $D$ elements; search space $C(D,d)$; find the fittest individual in the population; fitness function $f(m)$ is a separability metric; operations: inheritance, variation (point mutation, recombination/crossover, reversion, transposition, duplication), selection with probability $p(f(m))$.",
      "GA steps: (1) initialise a random population $P(0)$ of chromosomes at $t = 0$; (2) compute fitness of each chromosome; (3) sample according to selection probability $p(f(m))$ and reproduce (with variation) the next generation $P(t+1)$; (4) return to 2 until the stopping criterion (usually a fitness threshold) is met, then output the fittest chromosome."
    ]},
    { title: "7.4 Filter, wrapper and embedded methods for feature selection", points: [
      "Filter methods (two-step): select features with a stand-alone criterion, then classify with the selected features. Wrapper methods (recursive): classify with all features, select features according to classification performance, classify again with the selected features (loop). Embedded methods: selection is part of the classification algorithm, e.g. Lasso $\\min \\frac{1}{N} \\sum (y_i - w^\\top x_i)^2 + \\lambda \\lVert w \\rVert_1$.",
      "R-SVM and SVM-RFE are wrapper examples (Zhang et al., BMC Bioinformatics 7:197, 2006). R-SVM (Zhang and Wong, 2001): train an SVM, choose the gene subset giving best performance (training error is always zero, so use maximal separation, the distance between class means of the SVM output); for $f(x) = \\sum w_i x_i + b$ the separation of class means is $\\sum w_i (m_i^+ - m_i^-)$; rank genes by the contribution $c_i = w_i (m_i^+ - m_i^-)$; loop: select a subset, retrain SVM, re-rank.",
      "SVM-RFE (Guyon, Weston, Barnhill and Vapnik, Machine Learning 46:389–422, 2002): same recursive procedure but rank genes by their weight magnitude $c_i = w_i^2$ (the contribution to $\\lVert w \\rVert^2$, from $f(x) = \\operatorname{sgn}(w \\cdot x + b)$). Equivalently the criterion $w \\cdot (\\sum x^+ - \\sum x^-)$ versus $w \\cdot (\\text{mean}_+ - \\text{mean}_-)$.",
      "R-SVM vs SVM-RFE: the same recursive selection procedure with different ranking criteria: SVM-RFE ranks by $w_i^2$, R-SVM by $w_i (m_i^+ - m_i^-)$. Experiments show R-SVM is more robust to noise."
    ]},
    { title: "7.5 Feature extraction and the K-L transform", points: [
      "7.5.1 Extraction to maximise separability: $y = Wx$ with $W$ of size $m \\times D$; for the separability metrics $J_1 \\dots J_5$ find $W^* = \\arg\\max J(Wx)$. Solution: if the eigenvalues of $S_w^{-1} S_b$ are $\\lambda_1 \\ge \\lambda_2 \\ge \\dots \\ge \\lambda_D$, the best extraction matrix for $J_1 \\dots J_5$ consists of the eigenvectors $u_1, \\dots, u_m$ of $S_w^{-1} S_b$ with the $m$ largest eigenvalues ($W = [u_1, \\dots, u_m]^\\top$).",
      "7.5.2 Karhunen-Loève transform (KLT; Karhunen 1947, Loève 1948; also Hotelling transform, Hotelling 1933, and PCA). Idea: expand functions/vectors with an orthonormal basis and use expansion coefficients as the representation. Take the $m$ eigenvectors of $R = E[xx^\\top]$ with the largest eigenvalues to express $x$ so that the error is smallest among all orthogonal expansions: $x = \\sum_{j=1}^{\\infty} y_j u_j$, new features $y_j = u_j^\\top x$, $j = 1..m$.",
      "Properties of the K-L transform: (1) best compressive representation with minimal squared error; the eigenvalue $\\lambda_j$ of each new feature reflects its contribution (information magnitude), ordered $\\lambda_1 \\ge \\dots \\ge \\lambda_D$. (2) New features are uncorrelated: $E[y_i y_j] = \\lambda_i \\delta_{ij}$, i.e. covariance of $y$ is $\\Lambda = \\operatorname{diag}(\\lambda_1, \\dots, \\lambda_D)$ with $U = [u_1 \\dots u_D]$, $R = E[xx^\\top]$. (3) Minimal representation entropy $H_R = -\\sum \\tilde{\\lambda}_i \\log \\tilde{\\lambda}_i$ ($\\tilde{\\lambda}_i$ normalised eigenvalues): variance is best concentrated in the first few new features. (4) Minimal total entropy when selecting from the smallest eigenvalues (smallest variance means the mean best represents the set).",
      "KLT for classification: (1) eigen-decompose $R = E[xx^\\top]$ (second-order moment), or the covariance $\\Sigma = E[(x - \\mu)(x - \\mu)^\\top]$, or the within-class scatter $\\Sigma_w = \\sum_i P_i \\Sigma_i$ with $\\Sigma_i = E[(x - \\mu_i)(x - \\mu_i)^\\top]$, to remove correlation among features; (2) select the best subset of new coordinates for classification according to assumptions about where the classification information lies (large-variance directions are not necessarily the most discriminative)."
    ]},
    { title: "7.6 Assessment of feature-engineered classifiers", points: [
      "Question: where does the feature selection/extraction step belong in cross-validation? Case study: ALL/AML leukemia classification (Golub et al., Science 1999): (1) gene selection using their SNR statistic, (2) weighted-voting classification, (3) CV plus independent test. Result: CV error 5.26% (2/38 no-calls that would count as errors) but independent test error 14.7% (5/34): CV and test errors were very different.",
      "Two CV schemes: Scheme 1 (CV1): do gene selection on all $N$ samples first, then LOO train/test only the classifier; this can give biased, over-optimistic assessment unless $N$ is large. Scheme 2 (CV2): inside each LOO round train and test both the gene selector and the classifier (selection is part of training).",
      "R-SVM on ALL/AML with CV2 and independent test: CV2 error 1/38 (2.63%), test error 1/34 (2.94%) versus Golub et al.'s CV1 5.26% and test 14.7%. R-SVM reached better accuracy and CV2 error is a better estimate of test error.",
      "Artificial 'fake-class' data: two fake classes of 20 cases each generated from the same Gaussian model of 1000 simulated genes (no real class difference). With CV1 the error falls as fewer genes are selected: 1000 genes 0.5, 500: 0.275, 200: 0.1, 100: 0.025, 50: 0.025, 30: 0.025, 20: 0 — spurious. CV2 error stays around chance: 0.5, 0.5, 0.575, 0.475, 0.5, 0.475, 0.475.",
      "Significance via permutation test: even with no relation between features and classes you can get zero error with a chance of 16.8% under CV1 (R-SVM CV1 error 0, permutation p-value 0.168); with CV2, error 0.0263 has permutation p-value 0.000, i.e. less than 0.1% chance of error $\\le$ 2.63% if features and classes were unrelated.",
      "Take-home message: 'Think twice! Never take it for granted.'"
    ]}
  ],
  formulas: [
    ["Average between-class distance", "$\\displaystyle J_d = \\frac{1}{2} \\sum_i \\sum_j P_i P_j \\frac{1}{n_i n_j} \\sum_k \\sum_l \\delta(x_k^{(i)}, x_l^{(j)})$"],
    ["Fisher criterion", "$\\displaystyle J_F = \\frac{(\\tilde{m}_1 - \\tilde{m}_2)^2}{\\tilde{S}_1 + \\tilde{S}_2}$"],
    ["Scatter-based criteria", "$J_1 = \\operatorname{tr}(S_w + S_b);\\ J_2 = \\operatorname{tr}(S_w^{-1} S_b);\\ J_3 = \\ln|S_w^{-1} S_b|;\\ J_4 = \\operatorname{tr} S_b / \\operatorname{tr} S_w;\\ J_5 = |S_w + S_b| / |S_w|$"],
    ["Bhattacharyya distance", "$\\displaystyle J_B = -\\ln \\int \\sqrt{p(x \\mid \\omega_1) p(x \\mid \\omega_2)}\\, dx$"],
    ["Chernoff distance", "$\\displaystyle J_C = -\\ln \\int p^s(x \\mid \\omega_1) p^{1-s}(x \\mid \\omega_2)\\, dx$"],
    ["Divergence", "$\\displaystyle J_D = \\int [p(x \\mid \\omega_1) - p(x \\mid \\omega_2)] \\ln\\frac{p(x \\mid \\omega_1)}{p(x \\mid \\omega_2)}\\, dx$"],
    ["Shannon entropy", "$\\displaystyle H = -\\sum_i p_i \\log_2 p_i$"],
    ["Class entropy of a feature", "$\\displaystyle H = -\\sum_i P(\\omega_i \\mid x) \\log_2 P(\\omega_i \\mid x)$"],
    ["Number of feature subsets", "$\\displaystyle C(D,d) = \\frac{D!}{(D - d)!\\, d!}$"],
    ["Linear feature extraction", "$y = Wx$; $W$ = eigenvectors of $S_w^{-1} S_b$ with largest eigenvalues"],
    ["K-L expansion", "$\\displaystyle x = \\sum_j y_j u_j,\\quad y_j = u_j^\\top x,\\quad R = E[xx^\\top]$"],
    ["KLT decorrelation", "$E[yy^\\top] = U^\\top R U = \\Lambda = \\operatorname{diag}(\\lambda_1, \\dots, \\lambda_D)$"],
    ["R-SVM ranking", "$c_i = w_i (m_i^+ - m_i^-)$"],
    ["SVM-RFE ranking", "$c_i = w_i^2$"],
    ["Lasso (embedded)", "$\\displaystyle \\min_w \\frac{1}{N} \\sum (y_i - w^\\top x_i)^2 + \\lambda \\lVert w \\rVert_1$"]
  ],
  terms: [
    ["Feature selection", "Choosing $m_1$ of the $D$ original features."],
    ["Feature extraction / transformation", "Computing $m_2$ new features from the originals, e.g. $y = Wx$."],
    ["Class-separability criterion", "Metric (distance, overlap, entropy) used instead of error rate to score features."],
    ["Bhattacharyya / Chernoff / divergence", "Distribution-overlap measures between class-conditional densities."],
    ["Entropy (impurity)", "Shannon measure; lower class entropy given a feature means better separation."],
    ["Branch-and-bound feature search", "Optimal top-down tree search that needs a monotonic criterion."],
    ["Monotonic criterion", "Criterion that does not increase when features are removed."],
    ["SFS / SBS / L-R", "Sequential forward / backward / add-L-remove-R sub-optimal search."],
    ["Genetic algorithm", "Evolutionary stochastic search with chromosome, fitness, mutation, crossover, selection."],
    ["Filter / wrapper / embedded", "Selection before, around, or inside the classifier."],
    ["R-SVM", "Recursive SVM selection ranking by $w_i (m^+ - m^-)$."],
    ["SVM-RFE", "SVM recursive feature elimination ranking by $w_i^2$."],
    ["K-L transform / PCA / Hotelling", "Orthogonal expansion on eigenvectors of the correlation/covariance matrix."],
    ["Eigenvalue as information magnitude", "$\\lambda_i$ is the variance (contribution) of the $i$th new feature."],
    ["CV1 vs CV2", "Feature selection outside versus inside the cross-validation loop."],
    ["Selection bias", "Over-optimistic error when features are chosen using the test samples."],
    ["Permutation p-value", "Probability of equal or better performance when labels are unrelated to features."],
    ["Fake-class data", "Simulated classes without real difference, used to expose over-optimistic assessment."]
  ],
  takeaways: [
    "Feature selection/extraction needs a separability criterion and a search or transform algorithm; optimal search (BB) needs monotonic criteria, otherwise use sequential or genetic search.",
    "Always do feature selection inside the cross-validation loop (CV2); selecting features on all data first (CV1) gives over-optimistic error, as the fake-class experiment shows.",
    "Think twice! Never take it for granted."
  ]
};
