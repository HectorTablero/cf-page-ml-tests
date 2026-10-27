// Lecture 3 summary — Linear Learning Machines
ML.summaries[3] = {
  overview: "Part I (deterministic machines for supervised learning) starts here. The lecture builds the basic framework of a learning machine (model, training data, objective function, learning algorithm) through linear regression (OLS), Fisher's linear discriminant, the perceptron, the MSE/Adaline classifier, logistic regression (maximum likelihood, gradient descent), and their multi-class extensions (multi-class linear machine, multi-class LDA, softmax with cross-entropy).",
  sections: [
    { title: "3.1 Linear regression", points: [
      "Setup: predict a real value $y = f(x)$, e.g. a student's final score from weekly study hours (toy data of 14 students). Simple linear regression $y = w_0 + w_1 x$; multiple linear regression $y = w_0 + w_1 x_1 + \\dots + w_d x_d = \\sum_{i=0}^{d} w_i x_i = w^\\top x$ (with $x_0 = 1$). Alternative names: $y$ is the dependent/response/target/output variable (regressand); $x$ are independent/explanatory/predictor variables (regressors, features).",
      "Why 'regression': Sir Francis Galton (1822–1911) observed tall fathers have tall sons and short fathers short sons, but very tall fathers have sons not that tall (and very short fathers sons not that short): 'regression toward the mean'.",
      "Four basic elements of supervised learning (a machine needs a designer and teacher): model, training data, objective function, learning algorithm. For linear regression: model $f(x) = w^\\top x$; data $(x_1, y_1), \\dots, (x_N, y_N)$ with $x_j \\in \\mathbb{R}^{d+1}$, $y_j \\in \\mathbb{R}$; objective: minimise mean squared error (in-sample error) $E$; algorithm: closed form or gradient descent $w(k+1) = w(k) - \\rho_k \\nabla E$.",
      "OLS (ordinary least squares): $E(w) = \\frac{1}{N} \\sum_j (f(x_j) - y_j)^2 = \\frac{1}{N} \\lVert Xw - y \\rVert^2$. Setting the gradient $\\frac{2}{N} X^\\top (Xw - y) = 0$ gives the normal equation $X^\\top X w = X^\\top y$, so $w^* = (X^\\top X)^{-1} X^\\top y$ if $X^\\top X$ is invertible; $X^+ = (X^\\top X)^{-1} X^\\top$ is the pseudo-inverse (dimension $(d+1) \\times N$).",
      "Is this 'learning' or just an analytic solution? Least squares was published by Legendre (1805) and Gauss (1809), long before ML existed; as long as it builds the machine from data we are happy to call it learning.",
      "Invertibility: $X^\\top X$ is invertible iff $X$ has full column rank, i.e. features are linearly independent; usually true when $N \\gg d+1$. If not, a pseudo-inverse can still be defined but the solution is not unique. Remedies: remove redundancy (feature selection/transformation) or add criteria such as SVD or regularization.",
      "Evaluation: $R^2$ (goodness of fit, coefficient of determination) $= 1 - \\sum (y_i - \\hat{y}_i)^2 / \\sum (y_i - \\bar{y})^2 = 1 - $ unexplained/total variation $= \\sum (\\hat{y}_i - \\bar{y})^2 / \\sum (y_i - \\bar{y})^2$; for OLS $0 \\le R^2 \\le 1$ ($R^2 = 1$ perfect, $R^2 = 0$ baseline model predicting the average). For other regressions the same quantity lies in $(-\\infty, 1]$ and should no longer be called $R^2$. Examples: $R^2 = 0.147$ vs $0.865$.",
      "$R^2$ is not enough: model $y_i = w_0 + w^\\top x_i + \\varepsilon_i$ (deterministic fitted part plus stochastic error/residual/noise); $R^2$ is the percentage of variation explained but does not tell if the fit is adequate. Use residual plots: poor fit if residuals are not random.",
      "Significance of each coefficient: with $\\varepsilon_i \\sim \\mathcal{N}(0, \\sigma^2)$, $(\\hat{w}_j - w_j)/s_{\\hat{w}_j} \\sim t_{N-d-1}$, $j = 0, \\dots, d$, tests whether each $w_j$ really contributes."
    ]},
    { title: "3.2 Fisher's linear discriminant (FLD / LDA)", points: [
      "Linear classifiers are the simplest learning machines. Linear discriminant $g(x) = w^\\top x + w_0$; decision boundary $g(x) = 0$; rule $g(x) > 0 \\to \\omega_1$, $g(x) < 0 \\to \\omega_2$; equivalently $y = \\operatorname{sgn}(w^\\top x + w_0)$ with $+1$ for class A ($\\omega_1$) and $-1$ for class B ($\\omega_2$). This amounts to projecting to one dimension and deciding on the projection. Question: what is the best projection direction?",
      "R. A. Fisher (1890–1962): British statistician and geneticist ('the single most important figure in 20th century statistics'); contributed ANOVA, maximum likelihood, the F distribution, Fisher's method for meta-analysis, the 0.05 p-value cutoff and null hypothesis notion, Fisher's exact test, Fisher's discriminant analysis (1936); also made significant faults in the history of proving tobacco's harm (Pearl, The Book of Why). Books: The Genetical Theory of Natural Selection (1930), The Design of Experiments (1935).",
      "Idea: find $w$ that separates two classes best after projecting $y = w^\\top x$; within-class samples as close as possible, between-class means as far as possible.",
      "Quantities in the original space: class mean $m_i = \\frac{1}{N_i} \\sum_{x_j \\in X_i} x_j$; within-class scatter $S_i = \\sum (x_j - m_i)(x_j - m_i)^\\top$; total within-class scatter $S_w = S_1 + S_2$; between-class scatter $S_b = (m_1 - m_2)(m_1 - m_2)^\\top$. In the projected space: means $\\tilde{m}_i$, scatters $\\tilde{S}_i = \\sum (y_j - \\tilde{m}_i)^2$, $\\tilde{S}_w = \\tilde{S}_1 + \\tilde{S}_2$, $\\tilde{S}_b = (\\tilde{m}_1 - \\tilde{m}_2)^2$.",
      "Fisher criterion: $J_F(w) = (\\tilde{m}_1 - \\tilde{m}_2)^2 / (\\tilde{S}_1 + \\tilde{S}_2) = (w^\\top S_b w)/(w^\\top S_w w)$; $w^* = \\arg\\max J_F$. $J_F$ is invariant to the scale of $w$, so fix $w^\\top S_w w = c \\ne 0$ and maximise $w^\\top S_b w$: Lagrangian $L(w, \\lambda) = w^\\top S_b w - \\lambda (w^\\top S_w w - c)$.",
      "Setting $\\partial L / \\partial w = 0$ gives $S_w^{-1} S_b w^* = \\lambda w^*$: $w^*$ is an eigenvector of $S_w^{-1} S_b$. Since $S_b w = (m_1 - m_2)[(m_1 - m_2)^\\top w]$ is always in the direction of $(m_1 - m_2)$, only the direction matters and $w^* = S_w^{-1}(m_1 - m_2)$.",
      "Eigenvector/eigenvalue: $Av = \\lambda v$ (example $A = [[2,1],[1,2]]$ has eigenvalues 3 with $v = (1,1)$ and 1 with $v = (1,-1)$).",
      "Are we done? No: the goal is a classifier $y = \\operatorname{sgn}(w^\\top x + w_0)$, so we need the threshold $w_0$. Common choices: $w_0 = -\\frac{1}{2}(\\tilde{m}_1 + \\tilde{m}_2)$; $w_0 = -\\tilde{m}$ (overall mean of projections); $w_0 = -\\frac{1}{2}(\\tilde{m}_1 + \\tilde{m}_2)$ plus a term involving $\\ln[P(\\omega_1)/P(\\omega_2)]$ scaled by the sample sizes (prior-adjusted; the exact scaling is garbled in the slide text). Which to choose depends on domain situation/know-how, or choose the threshold with the ROC curve."
    ]},
    { title: "3.3 Perceptron", points: [
      "Perceptron (Rosenblatt, Cornell Aeronautical Laboratory report, Jan 1957): the first learning machine, 'the first machine that learns to classify', $y = \\operatorname{sgn}(\\sum w_i x_i + w_0)$. Called a learning machine because it is a machine and it can learn: it is not hard-coded in a von-Neumann program but modifiable from training data.",
      "Learning idea: when the machine makes an error, correct it (iterative learning). Objective $J(w)$ = number of training errors, optimised by basic gradient descent $w(t+1) = w(t) - \\eta \\nabla J$ until $\\lVert \\nabla J \\rVert <$ threshold.",
      "Augmented notation: $g(x) = w^\\top x + w_0 = \\alpha^\\top y$ with $y = [1; x]$ (augmented feature vector) and $\\alpha = [w_0; w]$ (augmented weight vector). Normalisation: $y_i' = -y_i$ if $y_i \\in \\omega_2$, $y_i$ otherwise, so all samples are correctly classified iff $\\alpha^\\top y_i' > 0$ for all $i$. Linearly separable: $\\exists \\alpha$ with $\\alpha^\\top y_i > 0$ for all $i$; otherwise non-separable.",
      "Perceptron criterion: $J_P(\\alpha) = \\sum_{y_j \\in Y_k} (-\\alpha^\\top y_j)$, where $Y_k$ is the set of samples misclassified by $\\alpha$ at step $k$. For separable data $\\min J_P(\\alpha^*) = 0$. $\\nabla J_P = \\sum (-y_j)$, so gradient descent gives $\\alpha(k+1) = \\alpha(k) + \\rho_k \\sum_{y_j \\in Y_k} y_j$, $\\rho_k$ the step size/learning rate.",
      "Algorithm, fixed-increment rule: initialise weights (e.g. zeros); for a sample $y_j$ with $\\alpha(k)^\\top y_j \\le 0$ (or $\\le b$ with a margin) set $\\alpha(k+1) = \\alpha(k) + y_j$; repeat for all samples until $J_P = 0$. Variable-increment rule: $\\rho_k = |\\alpha(k)^\\top y_j| / \\lVert y_j \\rVert^2$ (the slide's step-size formula).",
      "Solution vector: $\\alpha^*$ with $\\alpha^\\top y_i > 0$ for all $i$; the solution region is the set of all solution vectors in weight space. Margins: require $\\alpha^\\top y_i \\ge b > 0$.",
      "Perceptron Convergence Theorem: if the training samples are linearly separable, the perceptron algorithm converges to a solution vector in a finite number of updates.",
      "Discussion: how to tell the data are linearly separable? Observe the learning curve (error decreasing over time). If non-separable: force learning to stop by shrinking the learning rate, design linear methods that allow errors, or design nonlinear methods."
    ]},
    { title: "3.4 Minimum squared error (MSE) classifier", points: [
      "Question: what is the best linear classifier when errors are unavoidable? Idea: reuse the squared error from regression. We want $\\alpha^\\top y_i > 0$ for as many samples as possible, so introduce a target $b_i > 0$ for each sample and require $\\alpha^\\top y_i = b_i$, i.e. turn the inequalities into equations $Y\\alpha = b$ with $b = (b_1, \\dots, b_N)^\\top$.",
      "MSE criterion: $\\alpha^* = \\arg\\min J_S(\\alpha)$, $J_S(\\alpha) = \\lVert Y\\alpha - b \\rVert^2 = \\sum (\\alpha^\\top y_i - b_i)^2$. Solutions: pseudo-inverse $\\alpha^* = (Y^\\top Y)^{-1} Y^\\top b = Y^+ b$ with $Y^+ = (Y^\\top Y)^{-1} Y^\\top$; or gradient descent with $\\nabla J_S = 2 Y^\\top (Y\\alpha - b)$, giving the sample-wise update $\\alpha(k+1) = \\alpha(k) + \\rho_k (b_k - \\alpha(k)^\\top y_k) y_k$.",
      "This is the Widrow-Hoff algorithm / LMS / Adaline (Widrow & Hoff, Adaptive switching circuits, 1960; Widrow & Lehr 1990: 30 years of adaptive neural networks: Perceptron, Madaline, Backpropagation). Algorithm: normalise augmented vectors; initialise $k = 0$, $\\alpha(0) = 0$ and choose targets $b_i$; pick a sample $z_j$ and update $\\alpha(k+1) = \\alpha(k) + \\rho_k (b_j - \\alpha(k)^\\top z_j) z_j$; repeat until a stopping criterion is met.",
      "Choice of $b$ matters. If $b_i = N/N_1$ for $y_i \\in \\omega_1$ and $N/N_2$ for $y_i \\in \\omega_2$, the MSE solution equals the FLD solution (with $w_0 = -\\tilde{m}$, the overall mean). If $b_i = 1$ for all $i$, then as $N \\to \\infty$ the MSE solution best approximates (in minimal squared error $\\int (\\alpha^\\top y - g_0(x))^2 p(x)\\,dx$) the Bayesian discriminant $g_0(x) = P(\\omega_1 \\mid x) - P(\\omega_2 \\mid x)$, the optimal classifier when class densities are known."
    ]},
    { title: "3.5 Logistic regression", points: [
      "Motivation: regression for binary values. Examples: pass/fail from study hours (outputs 0/1) and presence of signs of coronary heart disease versus age. Plotting the percentage diseased per age group gives an S-shaped curve of probability rising from 0 to 1.",
      "Logistic (sigmoid, 'soft threshold') function: $P(y=1 \\mid x) = \\dfrac{e^{\\alpha+\\beta x}}{1 + e^{\\alpha+\\beta x}}$; multiple: $P = \\dfrac{e^{w^\\top x}}{1 + e^{w^\\top x}} \\triangleq \\theta(w^\\top x)$. 'Logistic' is not related to 'logic' (the lecturer prefers the transliteration translation, not 逻辑回归).",
      "Inverse: $\\operatorname{logit}(P) = \\ln[P/(1 - P)] = w_0 + w_1 x_1 + \\dots + w_p x_p = w^\\top x$ (log odds). odds $= P/(1 - P) = e^{w^\\top x}$. Interpretation of $w_i$: association between $x_i$ and the log-odds adjusted for the other $x$s, i.e. the increase in log-odds for a one-unit increase in $x_i$ with the others held constant.",
      "Three types of linear machines (Abu-Mostafa): perceptron (hard threshold output), linear regression (real output), logistic regression ($h(x) = \\theta(s)$, $s = w^\\top x$ the 'risk score' signal; $h$ estimates the probability of $y = 1$).",
      "Objective by likelihood: assume data $(x_j, y_j)$, $y_j \\in \\{-1, +1\\}$, were generated i.i.d. with $P(y \\mid x) = f(x)$ for $y = +1$ and $1 - f(x)$ for $y = -1$ (the original idea of a 'generative model'); estimate $f$ by $h(x) = \\theta(w^\\top x)$. Likelihood of an instance: $P(y_j \\mid x_j) = h(x_j)$ if $y_j = +1$ and $1 - h(x_j)$ otherwise; since $\\theta(-s) = 1 - \\theta(s)$, $P(y_j \\mid x_j) = \\theta(y_j w^\\top x_j)$. It is a function of the weights $w$ (the model), not of the data.",
      "Maximise the likelihood $L(w) = \\prod \\theta(y_j w^\\top x_j)$, i.e. minimise $E(w) = -\\frac{1}{N} \\ln L = \\frac{1}{N} \\sum \\ln(1 + e^{-y_j w^\\top x_j})$ (cross-entropy error). Gradient $\\nabla E = -\\frac{1}{N} \\sum \\dfrac{y_j x_j}{1 + e^{y_j w(k)^\\top x_j}}$.",
      "Algorithm: set $k = 0$, initialise $w(0)$ (all zeros works but random init from a zero-mean small-variance normal is safer); repeat compute gradient, update $w(k+1) = w(k) - \\eta \\nabla E$, until stopping criterion (iteration cap or small gradient); return $w$. No closed-form solution, so iterative learning.",
      "Framework comparison: perceptron minimises $J_P = \\sum_{\\text{misclassified}} (-\\alpha^\\top y_j)$; linear regression minimises $\\frac{1}{N} \\sum (w^\\top x_j - y_j)^2$; logistic regression minimises $\\frac{1}{N} \\sum \\ln(1 + e^{-y_j w^\\top x_j})$. General gradient descent: $w(k+1) = w(k) + \\eta \\hat{v}$, $\\hat{v} = -\\nabla E(w(k))$, $\\eta$ the learning rate (step size)."
    ]},
    { title: "3.6 Multi-category linear classifiers", points: [
      "All machines so far are binary. Approach 1: multi-class via binary classifiers, one-vs-rest (OVA: $\\omega_i$ vs non-$\\omega_i$) or pairwise ($\\omega_i$ vs $\\omega_j$). Challenges: need a code-book to index the binary classifiers, a voting scheme to combine them, and voting may give undefined results.",
      "Approach 2: multi-category linear discriminants. With $C$ categories define $C$ discriminants $g_i(x) = a_i^\\top y$ and assign $x$ to $\\omega_i$ if $g_i(x) > g_j(x)$ for all $j \\ne i$ (a 'multi-class linear machine', Duda et al.).",
      "Perceptron-like algorithm: if $y_k \\in \\omega_i$ but $a_i(k)^\\top y_k \\le a_j(k)^\\top y_k$ for some $j \\ne i$, then $a_i(k+1) = a_i(k) + \\rho_k y_k$, $a_j(k+1) = a_j(k) - \\rho_k y_k$, and $a_l(k+1) = a_l(k)$ for $l \\ne i, j$. It converges when the data are linearly separable.",
      "Multi-class Fisher's LDA: $S_w = \\sum_k \\sum_{x \\in \\omega_k} (x - m_k)(x - m_k)^\\top$, $S_b = \\sum_k n_k (m_k - m)(m_k - m)^\\top$; maximise $J(W) = |W^\\top S_b W| / |W^\\top S_w W|$; solution: the at most $c - 1$ eigenvector solutions of $S_b w = \\lambda S_w w$. It reduces to $\\le c - 1$ dimensions but does not itself give the classifier."
    ]},
    { title: "3.7 Multi-category logistic regression and softmax", points: [
      "Binary logistic regression classifier: weighted sum then logistic function then compare with a threshold. For multiclass: weighted sums then compare among peers (max) then class. Problem of max: outputs are no longer probabilities summing to 1.",
      "SoftMax (normalised exponential function) replaces max: $P(y = j \\mid x) = \\dfrac{e^{w_j \\cdot x}}{\\sum_{k=1}^{K} e^{w_k \\cdot x}}$, $j = 1, \\dots, K$. The binary logistic function is the two-class special case. (Lecturer's note: many random names in ML.)",
      "Cross-entropy loss as objective: loss $= -\\frac{1}{N} \\sum_i \\sum_j y_{i,j} \\log p_{i,j}$, where $p_{i,j}$ is the output probability of sample $i$ being class $j$ and $y_{i,j}$ the indicator of the correct class; this is the negative log-likelihood of the model for the samples, minimised by gradient descent.",
      "Summary of the lecture: linear regression and OLS, FLD, perceptron, MSE classifier (Adaline), logistic regression, multi-class linear machines, softmax and cross-entropy, gradient descent, likelihood, and the basic framework of machine learning (model, data, objective, algorithm). Homework 2: FLD study, logistic regression on ICU survival prediction."
    ]}
  ],
  formulas: [
    ["Linear model", "$\\displaystyle f(x) = \\sum_{i=0}^{d} w_i x_i = w^\\top x$"],
    ["Mean squared error", "$\\displaystyle E(w) = \\frac{1}{N} \\sum_j (f(x_j) - y_j)^2 = \\frac{1}{N} \\lVert Xw - y \\rVert^2$"],
    ["Normal equation / OLS", "$X^\\top X w = X^\\top y \\;\\Rightarrow\\; w^* = (X^\\top X)^{-1} X^\\top y = X^+ y$"],
    ["R²", "$\\displaystyle R^2 = 1 - \\frac{\\sum (y_i - \\hat{y}_i)^2}{\\sum (y_i - \\bar{y})^2}$"],
    ["Coefficient t-test", "$(\\hat{w}_j - w_j)/s_{\\hat{w}_j} \\sim t_{N-d-1}$"],
    ["Fisher criterion", "$\\displaystyle J_F(w) = \\frac{(\\tilde{m}_1 - \\tilde{m}_2)^2}{\\tilde{S}_1 + \\tilde{S}_2} = \\frac{w^\\top S_b w}{w^\\top S_w w}$"],
    ["FLD solution", "$S_w^{-1} S_b w^* = \\lambda w^* \\;\\Rightarrow\\; w^* = S_w^{-1}(m_1 - m_2)$"],
    ["Scatter matrices", "$S_w = S_1 + S_2,\\quad S_b = (m_1 - m_2)(m_1 - m_2)^\\top$"],
    ["Perceptron criterion", "$\\displaystyle J_P(\\alpha) = \\sum_{y \\in Y_k} (-\\alpha^\\top y)$"],
    ["Perceptron update", "$\\displaystyle \\alpha(k+1) = \\alpha(k) + \\rho_k \\sum_{y \\in Y_k} y$"],
    ["MSE criterion and solution", "$J_S(\\alpha) = \\lVert Y\\alpha - b \\rVert^2,\\quad \\alpha^* = (Y^\\top Y)^{-1} Y^\\top b = Y^+ b$"],
    ["Widrow-Hoff (LMS) update", "$\\alpha(k+1) = \\alpha(k) + \\rho_k (b_k - \\alpha(k)^\\top y_k) y_k$"],
    ["Logistic function", "$\\displaystyle \\theta(s) = \\frac{e^s}{1 + e^s},\\quad P(y=1 \\mid x) = \\theta(w^\\top x)$"],
    ["Logit (log odds)", "$\\displaystyle \\ln\\frac{P}{1 - P} = w^\\top x$"],
    ["Logistic regression objective", "$\\displaystyle E(w) = \\frac{1}{N} \\sum_j \\ln(1 + e^{-y_j w^\\top x_j})$"],
    ["Logistic gradient", "$\\displaystyle \\nabla E = -\\frac{1}{N} \\sum_j \\frac{y_j x_j}{1 + e^{y_j w^\\top x_j}}$"],
    ["Gradient descent", "$w(k+1) = w(k) - \\eta \\nabla E(w(k))$"],
    ["Multi-class LDA", "$S_b w = \\lambda S_w w$, at most $c - 1$ solutions"],
    ["Softmax", "$\\displaystyle P(y=j \\mid x) = \\frac{e^{w_j \\cdot x}}{\\sum_k e^{w_k \\cdot x}}$"],
    ["Cross-entropy loss", "$\\displaystyle -\\frac{1}{N} \\sum_i \\sum_j y_{ij} \\log p_{ij}$"]
  ],
  terms: [
    ["Regression toward the mean", "Galton's observation that extreme parents have offspring closer to the mean; origin of the word regression."],
    ["OLS", "Ordinary least squares, closed-form fit minimising squared error (Legendre 1805, Gauss 1809)."],
    ["Pseudo-inverse", "$X^+ = (X^\\top X)^{-1} X^\\top$, used to solve $Xw = y$ in the least-squares sense; needs full column rank for uniqueness."],
    ["R²", "Coefficient of determination, fraction of variance explained; not sufficient to show adequate fit."],
    ["Residual plot", "Plot of errors to check randomness; non-random residuals indicate poor fit."],
    ["Within-class scatter S_w", "Sum of per-class scatter matrices; Fisher wants it small after projection."],
    ["Between-class scatter S_b", "Scatter of class means; Fisher wants it large."],
    ["Eigenvector / eigenvalue", "$Av = \\lambda v$; Fisher's $w^*$ is an eigenvector of $S_w^{-1} S_b$."],
    ["Perceptron", "Rosenblatt's 1957 learning machine $y = \\operatorname{sgn}(w^\\top x + w_0)$."],
    ["Augmented vector", "$y = [1; x]$, $\\alpha = [w_0; w]$ so that $g(x) = \\alpha^\\top y$."],
    ["Linear separability", "Existence of $\\alpha$ with $\\alpha^\\top y_i > 0$ for all (normalised) samples."],
    ["Solution region", "Set of all weight vectors that classify all samples correctly."],
    ["Perceptron convergence theorem", "Finite convergence of the perceptron algorithm on separable data."],
    ["Adaline / Widrow-Hoff / LMS", "Sample-wise gradient algorithm for the MSE classifier."],
    ["Bayesian discriminant", "$g_0(x) = P(\\omega_1 \\mid x) - P(\\omega_2 \\mid x)$, optimal when densities are known."],
    ["Logistic (sigmoid) function", "$\\theta(s) = e^s/(1+e^s)$, a soft threshold mapping scores to probabilities."],
    ["Log odds (logit)", "$\\ln[P/(1-P)]$, linear in $x$ for logistic regression."],
    ["Likelihood", "Probability of the data as a function of model parameters; maximised in logistic regression."],
    ["Gradient descent", "Iterative minimisation $w \\leftarrow w - \\eta \\nabla E$ with learning rate $\\eta$."],
    ["One-vs-rest / pairwise", "Ways to build multi-class classifiers from binary ones."],
    ["Softmax", "Normalised exponential giving class probabilities summing to 1."],
    ["Cross-entropy loss", "Negative log-likelihood of the correct classes under softmax outputs."]
  ],
  takeaways: [
    "Every learning machine has four elements: a model, training data, an objective function and a learning algorithm; as long as the machine is built from data we call it learning, whether the solution is closed form (OLS) or iterative (perceptron, logistic regression).",
    "Different objective functions define different linear machines: number of errors (perceptron), squared error (regression, MSE/Adaline), negative log-likelihood (logistic regression, cross-entropy).",
    "FLD gives a projection direction $S_w^{-1}(m_1 - m_2)$, not yet a classifier: a threshold must still be chosen (domain knowledge or ROC)."
  ]
};
