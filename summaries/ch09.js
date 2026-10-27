// Lecture 9 summary — Bayesian Classifiers
ML.summaries[9] = {
  overview: "Opens Part II (Probabilistic Learning Machines). Part I machines all sought deterministic solutions; Bayesian decision theory is model-based: it uses priors and class-conditional densities to make decisions. The lecture covers the minimal-error (MAP) Bayes classifier and its equivalent forms, naive Bayes, Gaussian Bayes classifiers and their special cases, a Markov-chain Bayes classifier for CpG islands, minimal-risk decisions with loss tables, the Neyman-Pearson criterion, and the role of the prior and the minimax criterion.",
  sections: [
    { title: "9.0 From deterministic to probabilistic machines", points: [
      "Part I (deterministic machines for supervised learning) covered pattern recognition/classification, regression and multivariable mapping: linear methods (linear regression, FLD, perceptron, MSE/Adaline, logistic regression) and nonlinear methods (nearest neighbor, MLP, SVM), plus feature selection/extraction and assessment. What they have in common: they all seek a deterministic solution of the task.",
      "Part II introduces probabilistic learning machines, starting with Bayesian classifiers."
    ]},
    { title: "9.1 Probabilistic view of classification", points: [
      "Guess the coin (a cent $\\omega_1$ vs a dime $\\omega_2$). Before any observation the basis of the guess is the prior probability: if $P(\\omega_1) > P(\\omega_2)$ assign $\\omega_1$, if $P(\\omega_1) < P(\\omega_2)$ assign $\\omega_2$. The error rate is $\\min\\{P(\\omega_1), P(\\omega_2)\\}$. Principle: minimise the error.",
      "After weighing the coin (e.g. $x = 2.4$ grams) the basis is the posterior probability $P(\\omega_i \\mid x)$: decide $\\omega_1$ if $P(\\omega_1 \\mid x=2.4) > P(\\omega_2 \\mid x=2.4)$. The error is then $\\min\\{P(\\omega_1 \\mid x), P(\\omega_2 \\mid x)\\}$.",
      "Posterior from Bayes' theorem (Bayes' law/rule): $P(A \\mid B) = P(B \\mid A)P(A)/P(B)$; $P(\\omega_i \\mid x) = p(x, \\omega_i)/p(x) = p(x \\mid \\omega_i)P(\\omega_i)/p(x)$. Here $p(x \\mid \\omega_i)$ is the conditional density of weight (the model for 'making the coin'), $P(\\omega_i)$ the prior, and $p(x)$ the density of weight of all coins, which does not affect the comparison of $\\omega_1$ and $\\omega_2$."
    ]},
    { title: "9.2 Minimal error Bayes classifier", points: [
      "Terms: samples $x \\in \\mathbb{R}^d$; states $\\omega_1 \\dots \\omega_c$; prior $P(\\omega_i)$; density (pooled) $p(x)$; class-conditional density $p(x \\mid \\omega_i)$; posterior $P(\\omega_i \\mid x)$. Error rate at $x$: $P(e \\mid x) = P(\\omega_2 \\mid x)$ if $x$ is assigned to $\\omega_1$, $P(\\omega_1 \\mid x)$ if assigned to $\\omega_2$. Average error rate $P(e) = \\int P(e \\mid x)p(x)\\,dx$; probability of correctness $P(c) = 1 - P(e)$.",
      "Problem: given $c$ classes, priors and class-conditional densities, find the decision rule minimising $P(e)$. Since $P(e \\mid x) \\ge 0$ and $p(x) \\ge 0$, it suffices to minimise $P(e \\mid x)$ for every $x$, giving the Bayesian decision rule for minimal error: if $P(\\omega_1 \\mid x) > P(\\omega_2 \\mid x)$ assign $x$ to $\\omega_1$, else $\\omega_2$ — Maximum A Posteriori (MAP).",
      "Calculation: $P(\\omega_i \\mid x) = p(x \\mid \\omega_i)P(\\omega_i) / \\sum_j p(x \\mid \\omega_j)P(\\omega_j)$. Error: $P(e) = P(\\omega_2)\\int_{R_1} p(x \\mid \\omega_2)\\,dx + P(\\omega_1)\\int_{R_2} p(x \\mid \\omega_1)\\,dx$, with decision regions $R_1$, $R_2$.",
      "Equivalent forms: (1) if $P(\\omega_i \\mid x) = \\max_j P(\\omega_j \\mid x)$ then $x \\in \\omega_i$; (2) if $p(x \\mid \\omega_i)P(\\omega_i) = \\max_j p(x \\mid \\omega_j)P(\\omega_j)$ then $x \\in \\omega_i$; (3) likelihood ratio $l(x) = p(x \\mid \\omega_1)/p(x \\mid \\omega_2)$ compared with the threshold $P(\\omega_2)/P(\\omega_1)$: $l(x) >$ threshold $\\to \\omega_1$; (4) log likelihood ratio $h(x) = -\\ln l(x) = -\\ln p(x \\mid \\omega_1) + \\ln p(x \\mid \\omega_2)$: $h(x) < \\ln[P(\\omega_1)/P(\\omega_2)] \\to \\omega_1$, else $\\omega_2$.",
      "Multi-class: choose the class with maximal posterior (or maximal $p(x \\mid \\omega_i)P(\\omega_i)$); error $P(e) = 1 - P(c) = 1 - \\sum_j P(\\omega_j)\\int_{R_j} p(x \\mid \\omega_j)\\,dx$."
    ]},
    { title: "9.3 Naive Bayes classifier", points: [
      "For high-dimensional features $x = [x_1, \\dots, x_d]^\\top$, estimating $p(x \\mid \\omega_i)$ is hard. Naive Bayes assumes conditional independence of the elements of $x$ given the class: $P(\\omega_i \\mid x) \\propto P(\\omega_i)p(x_1, \\dots, x_d \\mid \\omega_i) = P(\\omega_i)\\prod_{k=1}^{d} p(x_k \\mid \\omega_i)$.",
      "Represented as a graph with the class node pointing to each feature $x_1 \\dots x_d$. Homework 6 asks for a Naive Bayes experiment on ICU data."
    ]},
    { title: "9.4.1 Bayes classifiers for normal distributions", points: [
      "Univariate normal $\\mathcal{N}(\\mu, \\sigma^2)$: $p(x) = \\dfrac{1}{\\sqrt{2\\pi}\\,\\sigma} \\exp\\left(-\\dfrac{(x-\\mu)^2}{2\\sigma^2}\\right)$, $\\mu = E[x]$, $\\sigma^2 = E[(x-\\mu)^2]$. Multivariate $\\mathcal{N}(\\mu, \\Sigma)$: $p(x) = \\dfrac{1}{(2\\pi)^{d/2}|\\Sigma|^{1/2}} \\exp\\left(-\\frac{1}{2}(x-\\mu)^\\top \\Sigma^{-1} (x-\\mu)\\right)$, $\\mu = E[x]$, $\\Sigma = E[(x-\\mu)(x-\\mu)^\\top]$.",
      "General case: $p(x \\mid \\omega_i)$ is $\\mathcal{N}(\\mu_i, \\Sigma_i)$; discriminant $g_i(x) = \\ln[p(x \\mid \\omega_i)P(\\omega_i)] = -\\frac{d}{2}\\ln 2\\pi - \\frac{1}{2}\\ln|\\Sigma_i| - \\frac{1}{2}(x-\\mu_i)^\\top \\Sigma_i^{-1} (x-\\mu_i) + \\ln P(\\omega_i)$. Decision boundary $g_i(x) = g_j(x)$, a quadratic discriminant ($-\\frac{1}{2}[(x-\\mu_i)^\\top \\Sigma_i^{-1} (x-\\mu_i) - (x-\\mu_j)^\\top \\Sigma_j^{-1} (x-\\mu_j)] - \\frac{1}{2}\\ln(|\\Sigma_i|/|\\Sigma_j|) + \\ln(P(\\omega_i)/P(\\omega_j)) = 0$).",
      "Special case 1: $\\Sigma_i = \\sigma^2 I$ and equal priors: $g_i(x) = -\\frac{1}{2\\sigma^2}\\lVert x-\\mu_i \\rVert^2$, equivalently linear $g_i(x) = w_i^\\top x + b_i$ with $w_i = \\mu_i/\\sigma^2$, $b_i = -\\mu_i^\\top \\mu_i/(2\\sigma^2)$: a minimal distance classifier / template matching.",
      "Special case 2: $\\Sigma_i = \\sigma^2 I$ but unequal priors: same $w_i = \\mu_i/\\sigma^2$ and $b_i = -\\mu_i^\\top \\mu_i/(2\\sigma^2) + \\ln P(\\omega_i)$; the decision boundary moves toward the class with the smaller prior.",
      "Special case 3: common covariance $\\Sigma_i = \\Sigma$: $g_i(x) = w_i^\\top x + b_i$ with $w_i = \\Sigma^{-1}\\mu_i$ and $b_i = -\\frac{1}{2}\\mu_i^\\top \\Sigma^{-1} \\mu_i + \\ln P(\\omega_i)$: linear discriminant.",
      "How do I know my data are Gaussian? Reasoning (Central Limit Theorem: very likely Gaussian if affected by many factors with none dominating); visual checks (histograms, boxplots, QQ-plots); statistical tests ($\\chi^2$ goodness of fit, Kolmogorov-Smirnov, Lilliefors, Shapiro-Wilk)."
    ]},
    { title: "9.4.2 Bayes classifiers for discrete sequence data (CpG islands)", points: [
      "In the human genome the dinucleotide CG occurs about 1/5 as often as expected from the independent probabilities of C and G: the C is typically methylated, and methyl-C mutates to T with high chance, so CpG is rare. Methylation is suppressed in short stretches around the promoters of many genes, where CpG is abundant: CpG islands (a few hundred to a few thousand bases long).",
      "Deterministic definition (Gardiner-Garden and Frommer, 1987): length $> 200$ bp, $\\%(G+C) = (N(C)+N(G))/N > 50\\%$, CpG ratio (observed/expected) $= N(\\text{CpG}) / [N(C)/N \\times N(G)/N \\times N] > 0.60$.",
      "Probabilistic modelling: a sample is a DNA segment, a time series $x_1 \\dots x_n$ of symbols from the alphabet $\\{A, C, G, T\\}$; use a 1st-order Markov chain: $P(X_n = x_n \\mid X_1 = x_1, \\dots, X_{n-1} = x_{n-1}) = P(X_n = x_n \\mid X_{n-1} = x_{n-1})$, with transition probabilities $a_{st} = P(x_i = t \\mid x_{i-1} = s)$. Probability of a sequence: $P(x) = P(x_1)\\prod_{i=2}^{L} a_{x_{i-1} x_i}$. Begin and end states can be added (Durbin et al., Biological Sequence Analysis).",
      "Discrimination: denote CpG island as class $+$ and non-island as class $-$; build a Markov model for each, $a^+_{st} = c^+_{st} / \\sum_{t'} c^+_{st'}$ (counts from training data), $a^-_{st}$ likewise. Use the log-odds (log likelihood ratio) $S(x) = \\log[P(x \\mid +)/P(x \\mid -)] = \\sum_{i=1}^{L} \\log(a^+_{x_{i-1} x_i} / a^-_{x_{i-1} x_i}) = \\sum \\beta_{x_{i-1} x_i}$; if $S(x) > \\lambda$ decide CpG island, else non-CpG island (Bayesian decision with threshold $\\lambda$).",
      "Estimated transition tables (rows A,C,G,T to columns A,C,G,T): positive model: A 0.180 0.274 0.426 0.120; C 0.171 0.368 0.274 0.188; G 0.161 0.339 0.375 0.125; T 0.079 0.355 0.384 0.182. negative model: A 0.300 0.205 0.285 0.210; C 0.322 0.298 0.078 0.302; G 0.248 0.246 0.298 0.208; T 0.177 0.239 0.292 0.292.",
      "Log-likelihood ratios $\\beta_{st}$ ($\\log_2$): A: -0.740 0.419 0.580 -0.803; C: -0.913 0.302 1.812 -0.685; G: -0.624 0.461 0.331 -0.730; T: -1.169 0.573 0.393 -0.679 (note $\\beta_{CG} = 1.812$ is the largest). Length-normalised scores separate training CpG islands (dark grey histogram) from non-CpG regions (light grey) (Durbin et al., pp. 52)."
    ]},
    { title: "9.5 Minimal risk Bayes classifiers", points: [
      "Errors are not equal: recall sensitivity $P(T_+ \\mid D_+) = \\text{TP}/(\\text{TP}+\\text{FN})$, specificity $P(T_- \\mid D_-) = \\text{TN}/(\\text{TN}+\\text{FP})$, prevalence $D_+/(D_+ + D_-)$, discovery rate $P(D_+ \\mid T_+) = \\text{TP}/(\\text{TP}+\\text{FP})$, false discovery rate $P(D_- \\mid T_+) = \\text{FP}/(\\text{TP}+\\text{FP})$, accuracy. In reality what we care about is the cost of errors, not the count of errors.",
      "General decision problem: samples $x$; state space $\\Omega = \\{\\omega_1 \\dots \\omega_c\\}$; decision space $\\mathcal{A} = \\{\\alpha_1 \\dots \\alpha_k\\}$; loss $\\lambda(\\alpha_i, \\omega_j)$ for decision $\\alpha_i$ when the true state is $\\omega_j$, given in a decision (loss) table.",
      "Conditional risk (expected loss on $x$ for decision $\\alpha_i$): $R(\\alpha_i \\mid x) = E[\\lambda(\\alpha_i, \\omega_j) \\mid x] = \\sum_j \\lambda(\\alpha_i, \\omega_j)P(\\omega_j \\mid x)$, $i = 1 \\dots k$. Average (expected) risk of a decision rule $\\alpha(x)$: $R(\\alpha) = \\int R(\\alpha(x) \\mid x)p(x)\\,dx$, a functional of $\\alpha(\\cdot)$. Minimal risk decision: $\\min R(\\alpha)$; rule: $\\alpha = \\arg\\min_i R(\\alpha_i \\mid x)$, using the posterior $P(\\omega_j \\mid x) = p(x \\mid \\omega_j)P(\\omega_j) / \\sum_i p(x \\mid \\omega_i)P(\\omega_i)$.",
      "Two classes: choose $\\alpha_1$ ($x \\in \\omega_1$) if $\\lambda_{11}P(\\omega_1 \\mid x) + \\lambda_{12}P(\\omega_2 \\mid x) < \\lambda_{21}P(\\omega_1 \\mid x) + \\lambda_{22}P(\\omega_2 \\mid x)$, equivalently $(\\lambda_{21}-\\lambda_{11})P(\\omega_1 \\mid x) > (\\lambda_{12}-\\lambda_{22})P(\\omega_2 \\mid x)$, or likelihood ratio $l(x) = p(x \\mid \\omega_1)/p(x \\mid \\omega_2) > [P(\\omega_2)/P(\\omega_1)] \\cdot [(\\lambda_{12}-\\lambda_{22})/(\\lambda_{21}-\\lambda_{11})]$ (threshold of the likelihood ratio). When only error matters, $\\lambda_{11} = \\lambda_{22} = 0$ and $\\lambda_{12} = \\lambda_{21} = 1$ (0-1 loss), minimal risk becomes minimal error.",
      "Example 1 (minimal error): normal cells $P(\\omega_1) = 0.9$, disease $P(\\omega_2) = 0.1$; $p(x \\mid \\omega_1) = 0.2$, $p(x \\mid \\omega_2) = 0.4$. $P(\\omega_1 \\mid x) = 0.2 \\times 0.9/(0.2 \\times 0.9 + 0.4 \\times 0.1) = 0.818$, $P(\\omega_2 \\mid x) = 0.182$, so $x$ is normal ($\\omega_1$).",
      "Example 2 (minimal risk, same data, loss table $\\lambda_{11} = 0$, $\\lambda_{12} = 6$, $\\lambda_{21} = 1$, $\\lambda_{22} = 0$): $R(\\alpha_1 \\mid x) = \\lambda_{12}P(\\omega_2 \\mid x) = 6 \\times 0.182 = 1.092$; $R(\\alpha_2 \\mid x) = \\lambda_{21}P(\\omega_1 \\mid x) = 1 \\times 0.818 = 0.818$. Since $1.092 > 0.818$, choose $\\alpha_2$: $x$ is disease ($\\omega_2$). The cost asymmetry flips the decision."
    ]},
    { title: "9.6 Minimising one type of error conditional on the other (Neyman-Pearson)", points: [
      "Neyman-Pearson criterion: minimise the error on one class under a constraint on the error on the other: $\\min P_1(e)$ s.t. $P_2(e) = \\varepsilon$. Lagrangian $L = P_1(e) + \\lambda(P_2(e) - \\varepsilon) = (1 - \\lambda\\varepsilon) + \\int_{R_1} [\\lambda p(x \\mid \\omega_2) - p(x \\mid \\omega_1)]\\,dx$, where $R_1$ is the decision region of $\\omega_1$.",
      "At the boundary $t^*$ of $R_1$, $\\partial L / \\partial t^* = 0$ gives $\\lambda^* = p(x \\mid \\omega_1)/p(x \\mid \\omega_2)$ at $x = t^*$. Decision rule: if $\\lambda p(x \\mid \\omega_2) < p(x \\mid \\omega_1)$, i.e. $l(x) = p(x \\mid \\omega_1)/p(x \\mid \\omega_2) > \\lambda$, then $x \\in \\omega_1$, else $\\omega_2$ (a likelihood-ratio test again, with a threshold determined by the constraint).",
      "Solving for the threshold: with the likelihood ratio $l$ as variable, $P_2(e) = 1 - \\int_0^\\lambda p(l \\mid \\omega_2)\\,dl$, so solve numerically $\\int_0^\\lambda p(l \\mid \\omega_2)\\,dl = 1 - \\varepsilon$ (or find the proper threshold $\\lambda$ on the ROC curve)."
    ]},
    { title: "9.7 The importance of the prior and the minimax criterion", points: [
      "Prior example (Bohrer): who is a long-haired person? With $P(M) = P(W) = 0.5$: $P(M \\mid \\text{longhair}) = 0.02/(0.02+0.25) \\approx 0.07$, $P(W \\mid \\text{longhair}) = 0.93$, so decide Woman. In the line for the men's restroom with $P(M) = 0.98$, $P(W) = 0.02$: $P(M \\mid \\text{longhair}) = 0.0392/(0.0392+0.01) \\approx 0.80$, $P(W \\mid \\text{longhair}) \\approx 0.20$, so decide Man! The prior can reverse a decision.",
      "Minimax criterion for unknown priors: consider the worst case and minimise the maximum possible overall risk over priors. Treat $P(\\omega_1)$ as a variable; with $P(\\omega_2) = 1 - P(\\omega_1)$ the risk $R(P(\\omega_1))$ is linear in $P(\\omega_1)$ for a fixed decision rule: $R = \\lambda_{22} + (\\lambda_{12}-\\lambda_{22})\\int_{R_1} p(x \\mid \\omega_2)\\,dx + P(\\omega_1)\\left[(\\lambda_{11}-\\lambda_{22}) + (\\lambda_{21}-\\lambda_{11})\\int_{R_2} p(x \\mid \\omega_1)\\,dx - (\\lambda_{12}-\\lambda_{22})\\int_{R_1} p(x \\mid \\omega_2)\\,dx\\right]$.",
      "Minimax solution: choose the decision regions so that the coefficient of $P(\\omega_1)$ (the bracket) equals 0, so the risk does not depend on the prior: $R_{\\text{minimax}} = \\lambda_{22} + (\\lambda_{12}-\\lambda_{22})\\int_{R_1} p(x \\mid \\omega_2)\\,dx = \\lambda_{11} + (\\lambda_{21}-\\lambda_{11})\\int_{R_2} p(x \\mid \\omega_1)\\,dx$. An analytical solution can be hard to obtain but the idea is useful (Duda et al., p. 29)."
    ]},
    { title: "9.8 Discussion: model-based vs model-free, two-step Bayesian decision", points: [
      "Key difference between Bayesian decision and earlier methods (NN, SVM, …): Bayesian decision is model-based (a model of the data, i.e. the probability density function), while the earlier methods are model-free.",
      "Ideal situation for Bayesian decision: given the number of classes, priors $P(\\omega_i)$ and class-conditional densities $p(x \\mid \\omega_i)$. Usual situation: given the number of classes and a set of samples $\\mathcal{X}_i$ of each class. Two steps: (1) estimate $P(\\omega_i)$ and $p(x \\mid \\omega_i)$ from the samples; (2) plug the estimates $\\hat{P}(\\omega_i)$, $\\hat{p}(x \\mid \\omega_i)$ into the Bayesian decision. (Density estimation is the topic of the next chapter.)"
    ]}
  ],
  formulas: [
    ["Bayes' rule", "$\\displaystyle P(\\omega_i \\mid x) = \\frac{p(x \\mid \\omega_i)P(\\omega_i)}{p(x)},\\quad p(x) = \\sum_j p(x \\mid \\omega_j)P(\\omega_j)$"],
    ["Prior-only error", "$P(e) = \\min\\{P(\\omega_1), P(\\omega_2)\\}$"],
    ["MAP decision", "assign $x$ to $\\omega_1$ if $P(\\omega_1 \\mid x) > P(\\omega_2 \\mid x)$"],
    ["Average error", "$\\displaystyle P(e) = \\int P(e \\mid x)p(x)\\,dx = P(\\omega_2)\\int_{R_1} p(x \\mid \\omega_2)\\,dx + P(\\omega_1)\\int_{R_2} p(x \\mid \\omega_1)\\,dx$"],
    ["Likelihood ratio test", "$\\displaystyle l(x) = \\frac{p(x \\mid \\omega_1)}{p(x \\mid \\omega_2)} \\gtrless \\frac{P(\\omega_2)}{P(\\omega_1)}$"],
    ["Log likelihood ratio", "$\\displaystyle h(x) = -\\ln l(x),\\quad h(x) \\lessgtr \\ln\\frac{P(\\omega_1)}{P(\\omega_2)}$"],
    ["Naive Bayes", "$\\displaystyle P(\\omega_i \\mid x) \\propto P(\\omega_i)\\prod_{k=1}^{d} p(x_k \\mid \\omega_i)$"],
    ["Multivariate normal", "$\\displaystyle p(x) = (2\\pi)^{-d/2}|\\Sigma|^{-1/2} \\exp\\left(-\\frac{1}{2}(x-\\mu)^\\top \\Sigma^{-1} (x-\\mu)\\right)$"],
    ["Gaussian discriminant", "$\\displaystyle g_i(x) = -\\frac{1}{2}(x-\\mu_i)^\\top \\Sigma_i^{-1} (x-\\mu_i) - \\frac{1}{2}\\ln|\\Sigma_i| + \\ln P(\\omega_i)$ (+ const)"],
    ["$\\Sigma_i = \\sigma^2 I$, equal priors", "$\\displaystyle g_i(x) = -\\frac{\\lVert x-\\mu_i \\rVert^2}{2\\sigma^2} = w_i^\\top x + b_i,\\quad w_i = \\frac{\\mu_i}{\\sigma^2},\\ b_i = -\\frac{\\mu_i^\\top \\mu_i}{2\\sigma^2}$"],
    ["$\\Sigma_i = \\Sigma$", "$\\displaystyle w_i = \\Sigma^{-1}\\mu_i,\\quad b_i = -\\frac{1}{2}\\mu_i^\\top \\Sigma^{-1} \\mu_i + \\ln P(\\omega_i)$"],
    ["Markov chain sequence probability", "$\\displaystyle P(x) = P(x_1)\\prod_{i=2}^{L} a_{x_{i-1} x_i}$"],
    ["Transition estimate", "$\\displaystyle a^+_{st} = \\frac{c^+_{st}}{\\sum_{t'} c^+_{st'}}$"],
    ["CpG log-odds score", "$\\displaystyle S(x) = \\log\\frac{P(x \\mid +)}{P(x \\mid -)} = \\sum_i \\beta_{x_{i-1} x_i},\\quad \\beta_{st} = \\log\\frac{a^+_{st}}{a^-_{st}}$"],
    ["Conditional risk", "$\\displaystyle R(\\alpha_i \\mid x) = \\sum_j \\lambda(\\alpha_i, \\omega_j)P(\\omega_j \\mid x)$"],
    ["Expected risk", "$\\displaystyle R(\\alpha) = \\int R(\\alpha(x) \\mid x)p(x)\\,dx$"],
    ["Minimal-risk rule", "$\\alpha = \\arg\\min_i R(\\alpha_i \\mid x)$"],
    ["Two-class risk threshold", "$\\displaystyle l(x) \\gtrless \\frac{P(\\omega_2)}{P(\\omega_1)} \\cdot \\frac{\\lambda_{12}-\\lambda_{22}}{\\lambda_{21}-\\lambda_{11}}$"],
    ["Neyman-Pearson", "$\\min P_1(e)$ s.t. $P_2(e) = \\varepsilon$; decide $\\omega_1$ if $l(x) > \\lambda$"]
  ],
  terms: [
    ["Prior / posterior", "$P(\\omega_i)$ before observing $x$; $P(\\omega_i \\mid x)$ after."],
    ["Class-conditional density", "$p(x \\mid \\omega_i)$, distribution of features within class $\\omega_i$."],
    ["MAP", "Maximum a posteriori decision: pick the class with the largest posterior."],
    ["Likelihood ratio", "$p(x \\mid \\omega_1)/p(x \\mid \\omega_2)$, compared with a prior-and-loss-dependent threshold."],
    ["Naive Bayes", "Bayes classifier assuming features are conditionally independent given the class."],
    ["Quadratic discriminant", "Gaussian Bayes classifier with class-specific covariances."],
    ["Minimal distance classifier / template matching", "Gaussian case with $\\Sigma = \\sigma^2 I$ and equal priors."],
    ["CpG island", "Short genomic region with elevated CpG frequency near gene promoters."],
    ["Markov chain (1st order)", "Sequence model where each symbol depends only on the previous one."],
    ["Transition probability", "$a_{st} = P(x_i = t \\mid x_{i-1} = s)$."],
    ["Log-odds score", "Log ratio of sequence probabilities under two models."],
    ["Decision (loss) table", "Table of losses $\\lambda(\\alpha_i, \\omega_j)$."],
    ["Conditional risk / expected risk", "Expected loss at $x$ / averaged over $p(x)$."],
    ["0-1 loss", "$\\lambda = 0$ for correct, 1 for wrong; reduces minimal risk to minimal error."],
    ["Neyman-Pearson criterion", "Minimise one error with a fixed bound on the other."],
    ["Minimax criterion", "Minimise the worst-case risk over unknown priors."],
    ["Model-based vs model-free", "Bayes models the data density; NN/SVM do not."],
    ["Two-step Bayesian decision", "Estimate priors and densities from samples, then apply Bayes rule."]
  ],
  takeaways: [
    "The Bayes classifier minimises error by choosing the largest posterior; with unequal costs, minimise conditional risk instead; with a constraint on one error use Neyman-Pearson; with unknown priors consider minimax.",
    "All these rules reduce to a likelihood ratio test with different thresholds; the prior matters (the men's restroom example), so do not ignore it.",
    "Bayesian decision is model-based: in practice we must first estimate priors and class-conditional densities from samples."
  ]
};
