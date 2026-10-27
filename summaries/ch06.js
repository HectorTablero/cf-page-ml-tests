// Lecture 6 summary — Support Vector Machines and Statistical Learning Theory
ML.summaries[6] = {
  overview: "Introduces the support vector machine as a large-margin classifier: the optimal hyperplane and its Lagrangian dual, the soft-margin (generalized) optimal hyperplane, the kernel trick and Mercer's theorem for nonlinear SVMs, training algorithms, multi-class and regression extensions, and kernel machines. It then gives a brief outline of Vapnik's statistical learning theory (risk, ERM, VC dimension, generalization bound, SRM) explaining why a large margin is good, and closes with regularization methods ($L_0$, $L_1$/Lasso, $L_2$, $L_q$, elastic net).",
  sections: [
    { title: "6.0 Motivation: which separating hyperplane is best?", points: [
      "Review quiz: gradient descent is used by logistic regression and MLP (not FLD, which is closed form, nor nearest neighbor); nonlinear classification is possible with MLP and nearest neighbor; false that the perceptron finds the 'optimal' solution on separable data (it finds some solution).",
      "Perceptron minimises $J_P(\\alpha) = \\sum_{\\text{misclassified}} (-\\alpha^\\top y_j)$ and has many solutions in the solution region (hyperplanes A, B, C, D, E, F in the figure). Which one is best, and why? This leads to the large margin idea."
    ]},
    { title: "6.1 Large margin and the optimal hyperplane", points: [
      "Definition (Vapnik): for samples $(x_1, y_1), \\dots, (x_l, y_l)$, $x \\in \\mathbb{R}^d$, $y \\in \\{+1, -1\\}$, separable by a hyperplane $(w \\cdot x) + b = 0$, the optimal hyperplane is the linear decision function $f(x) = \\operatorname{sgn}(w \\cdot x + b)$ with maximal margin between the vectors of the two classes among all hyperplanes that separate the classes without error. Separation: $y_i (w \\cdot x_i + b) > 0$.",
      "Normalisation (canonical form): $(w \\cdot x_i) + b \\ge 1$ if $y_i = 1$ and $\\le -1$ if $y_i = -1$, i.e. $y_i[(w \\cdot x_i) + b] \\ge 1$, $i = 1, \\dots, l$. The margin is then $2/\\lVert w \\rVert$. Support vectors (SVs) are the samples where equality holds.",
      "Primal problem: $\\min \\Phi(w) = \\frac{1}{2}(w \\cdot w)$ subject to $y_i[(x_i \\cdot w) + b] \\ge 1$, $i = 1, \\dots, l$ (maximising the margin $2/\\lVert w \\rVert$ = minimising $\\lVert w \\rVert^2$).",
      "Solution via the saddle point of the Lagrangian $L(w, b, \\alpha) = \\frac{1}{2}(w \\cdot w) - \\sum_i \\alpha_i \\{[(x_i \\cdot w) + b] y_i - 1\\}$, $\\alpha_i \\ge 0$ (min over $w, b$ and max over $\\alpha$). At the saddle point $\\partial L / \\partial b = 0$ gives $\\sum \\alpha_i^0 y_i = 0$ and $\\partial L / \\partial w = 0$ gives $w_0 = \\sum y_i \\alpha_i^0 x_i$, so $w_0$ is a linear combination of training samples.",
      "KKT (Kuhn-Tucker) condition: $\\alpha_i^0 \\{[(x_i \\cdot w_0) + b_0] y_i - 1\\} = 0$, so $\\alpha_i \\ne 0$ only when $y_i (x_i \\cdot w + b) = 1$, i.e. only the support vectors have non-zero coefficients in $w_0$.",
      "Dual problem: substitute $w_0$ into the Lagrangian: $\\max W(\\alpha) = \\sum \\alpha_i - \\frac{1}{2} \\sum_{i,j} \\alpha_i \\alpha_j y_i y_j (x_i \\cdot x_j)$ s.t. $\\alpha_i \\ge 0$ and $\\sum \\alpha_i y_i = 0$. At the solution $\\lVert w_0 \\rVert^2 = \\sum_{\\text{SVs}} \\alpha_i^0$ ($= 2W(\\alpha^0)$). Decision function $f(x) = \\operatorname{sign}\\left(\\sum_{\\text{SVs}} y_i \\alpha_i^0 (x_i \\cdot x) + b_0\\right)$, with $b_0 = -\\frac{1}{2}[(w_0 \\cdot x^*(1)) + (w_0 \\cdot x^*(-1))]$ using one support vector of each class.",
      "Questions raised: why 'optimal'? what if not separable? can we build optimal nonlinear machines like this? (answered in 6.2, 6.3 and 6.8)."
    ]},
    { title: "6.2 Generalized (soft-margin) optimal hyperplane", points: [
      "Non-separable case: the constraints cannot all be met. Conventional thinking would revise the model to minimise errors; alternative: keep the model but introduce slack variables $\\xi_i \\ge 0$, relaxing constraints to $y_i((w \\cdot x_i) + b) \\ge 1 - \\xi_i$. $F_\\sigma(\\xi) = \\sum \\xi_i^\\sigma$ reflects the degree of constraint violation (related to errors).",
      "Primal: $\\min \\Phi(w, \\xi) = \\frac{1}{2}(w \\cdot w) + C \\sum_i \\xi_i$ s.t. $y_i[(w \\cdot x_i) + b] - 1 + \\xi_i \\ge 0$, $\\xi_i \\ge 0$; the parameter $C$ controls the penalty on errors.",
      "Dual: same objective $W(\\alpha) = \\sum \\alpha_i - \\frac{1}{2} \\sum \\alpha_i \\alpha_j y_i y_j (x_i \\cdot x_j)$ s.t. $\\sum y_i \\alpha_i = 0$ and $0 \\le \\alpha_i \\le C$. Weights $w = \\sum \\alpha_i y_i x_i$; decision $f(x) = \\operatorname{sgn}\\left(\\sum \\alpha_i^* y_i (x_i \\cdot x) + b^*\\right)$. Complementarity: $\\alpha_i^0 \\{[(x_i \\cdot w_0) + b_0] y_i - 1 + \\xi_i\\} = 0$, so only some $\\alpha_i$ are non-zero; the support vectors also include wrongly classified samples, whose $\\alpha_i = C$."
    ]},
    { title: "6.3 Nonlinear classification via the kernel trick", points: [
      "Idea: map the input space to a feature space by a nonlinear transform $z = \\Phi(x)$ and find the optimal hyperplane there. Example: a 2nd-order polynomial discriminant $g(x) = c_0 + c_1 x + c_2 x^2$; with $z = [1\\ x\\ x^2]^\\top$ it is linear in $z$. For $X \\subset \\mathbb{R}^d$ a 2nd-order polynomial uses a feature space with $d(d+3)/2$ coordinates ($z = x_1 \\dots x_d$, $x_1^2 \\dots x_d^2$, and the $d(d-1)/2$ cross terms $x_i x_j$); a linear discriminant in feature space is a quadratic discriminant in input space.",
      "Two challenges: (1) technical: computation in feature space, e.g. a 4th or 5th order polynomial on about 200-dimensional data ($16 \\times 16$ pixels) needs billion-dimensional feature spaces (curse of dimensionality); (2) conceptual: will the optimal hyperplane still be good/generalise in feature space?",
      "Key observation: in the dual problem and decision function only inner products of the (transformed) vectors appear. Define the kernel $K(x_i, x_j) = \\Phi(x_i) \\cdot \\Phi(x_j)$; we can compute $K$ directly without computing or even defining $\\Phi$. Dual: $\\max Q(\\alpha) = \\sum \\alpha_i - \\frac{1}{2} \\sum \\alpha_i \\alpha_j y_i y_j K(x_i, x_j)$, s.t. $\\sum y_i \\alpha_i = 0$, $0 \\le \\alpha_i \\le C$; decision $f(x) = \\operatorname{sgn}\\left(\\sum \\alpha_i^* y_i K(x_i, x) + b^*\\right)$. A proper transform gives an optimal hyperplane in feature space; a proper kernel gives the optimal hyperplane defined on kernels.",
      "What is a proper kernel? It must be an inner product in some space. By Hilbert-Schmidt theory the inner product has an expansion $(z_1 \\cdot z_2) = \\sum_r a_r z_r(x_1) z_r(x_2) \\Leftrightarrow K(x_1, x_2)$, $a_r \\ge 0$. Mercer's theorem: a continuous symmetric $K(u, v)$ in $L_2(C)$ has an expansion $K(u, v) = \\sum_k a_k \\psi_k(u) \\psi_k(v)$ with positive coefficients $a_k > 0$ ($K$ describes an inner product in some feature space) iff $\\iint K(u, v) g(u) g(v)\\, du\\, dv > 0$ ($\\ge 0$) for all $g \\in L_2(C)$, $C$ a compact subset of $\\mathbb{R}^d$. Related ideas: RKHS (reproducing kernel Hilbert space).",
      "Most common kernels: inner product $K(x, x_i) = x \\cdot x_i$ (linear SVM); polynomial $K = (x \\cdot x_i + 1)^q$ (SVM version of a polynomial discriminant of order $q$); RBF $K = \\exp(-\\lVert x - x_i \\rVert^2 / \\sigma^2)$ (SVM version of an RBF network); sigmoid $K = \\tanh(v(x \\cdot x_i) + c)$ (SVM version of a 3-layer MLP with one hidden layer, with constraints on $v$ and $c$).",
      "Support vector network (Cortes & Vapnik, Machine Learning, 1995): output $y = \\operatorname{sign}\\left(\\sum_{i=1}^{s} \\alpha_i y_i K(x_i, x) + b\\right)$, a network whose hidden units compute kernels (inner products) with the $s$ support vectors $x_1 \\dots x_s$, weights $w_i = \\alpha_i y_i$. Intuition: templates, similarity, weighted voting (kernel = distance/correlation).",
      "Bell Labs USPS handwritten-digit experiments, test error: human 2.5%, decision tree 16.2%, 2-layer MLP 5.9%, 5-layer MLP 5.1%, SVM with three kernel types 4.0%, 4.1%, 4.1%."
    ]},
    { title: "6.4 SVM learning algorithms", points: [
      "Optimisation: $\\max W(\\alpha) = \\sum \\alpha_i - \\frac{1}{2} \\sum \\alpha_i \\alpha_j y_i y_j K(x_i, x_j)$ s.t. $\\sum y_i \\alpha_i = 0$, $0 \\le \\alpha_i \\le C$. It is a constrained quadratic programming problem (convex optimisation).",
      "Complexity does not depend on the dimensionality of the samples; the key component is the $l \\times l$ kernel matrix $K(x_i, x_j)$, which demands huge memory and computation for large sample sizes. Key idea of solutions: divide the problem over all samples into sub-problems with fewer samples (decomposition/chunking).",
      "Early references and software: Osuna, Freund, Girosi (MIT AI Memo 1602, 1997; face detection CVPR'97); Platt's sequential minimal optimization (SMO, 1999); SVMlight (Joachims); SVMTorch (Collobert and Bengio); LibSVM (Chang and Lin); old resource www.kernel-machines.org."
    ]},
    { title: "6.5 SVM for multi-class classification", points: [
      "SVM is binary. Example: Ramaswamy et al. (PNAS 2001) multi-class cancer diagnosis with microarray gene expression: 14 tumor classes, SVM with recursive feature elimination; SVM performed the best; implemented with multiple one-vs-all (OVA) binary classifiers.",
      "Problem with OVA: each SVM is built independently with its own scaling factor, so are the outputs of different SVMs comparable? This motivates a true multi-category SVM (Lee, Lin and Wahba, 2001, Univ. of Wisconsin tech. report 1043)."
    ]},
    { title: "6.6 SVM for regression (SVR) and 6.7 Kernel machines", points: [
      "SVR task: fit $f(x) = w \\cdot x + b$ to $(x_i, y_i)$, $y_i \\in \\mathbb{R}$. If all samples can be fitted within precision $\\varepsilon$, i.e. $y_i - w \\cdot x_i - b \\le \\varepsilon$ and $w \\cdot x_i + b - y_i \\le \\varepsilon$, minimise $\\frac{1}{2} \\lVert w \\rVert^2$ to get the optimal regression. Introduce $\\xi_i, \\xi_i^* \\ge 0$ to define the $\\varepsilon$-insensitive loss function; the same Lagrange technique gives the dual and the same kernel trick makes it nonlinear.",
      "Kernel machines idea: any linear method that involves only inner products of input vectors can be nonlinearized by the kernel trick. Since the kernel raises dimensionality, a large margin is desirable for generalization: 'large margin machines'.",
      "Examples: kernel Fisher discriminant (Mika et al. 1999), kernel MSE (Xu, Zhang, Li, IJCNN'01, a unified framework for KFD, LS-SVM and KRR), kernel pocket (large margin kernel pocket algorithm), kernel nearest neighbor (Yu, Ji, Zhang 2002)."
    ]},
    { title: "6.8 Outline of statistical learning theory (SLT)", points: [
      "Vladimir Vapnik (and Alexey Chervonenkis) developed SLT and SVM; Vapnik received the Franklin Institute Medal in Computer and Cognitive Science (2012).",
      "Function-estimation setting: loss $L(y, f(x, \\alpha))$; risk functional $R(\\alpha) = \\int L(y, f(x, \\alpha))\\, dF(x, y)$; goal: find $f(x, \\alpha_0)$ minimising $R(\\alpha)$ over $\\{f(x, \\alpha), \\alpha \\in \\Lambda\\}$ when the joint distribution $F(x, y)$ is unknown and only the training set $(x_1, y_1), \\dots, (x_l, y_l)$ is available.",
      "Three main learning problems: pattern recognition (indicator functions, 0-1 loss, risk = probability of classification error); regression estimation (squared loss $(y - f(x, \\alpha))^2$); density estimation (loss $L = -\\log p(x, \\alpha)$, i.i.d. data $x_1 \\dots x_n$).",
      "General setting: with $z = (x, y)$, minimise $R(\\alpha) = \\int Q(z, \\alpha)\\, dF(z)$, $\\alpha \\in \\Lambda$, with $F(z)$ unknown and an i.i.d. sample $z_1 \\dots z_l$ given.",
      "ERM (empirical risk minimization) inductive principle: replace $R$ by the empirical risk $R_{\\text{emp}}(\\alpha) = \\frac{1}{l} \\sum_i Q(z_i, \\alpha)$ and approximate the minimiser $Q(z, \\alpha_0)$ of expected risk by $Q(z, \\alpha_l)$ minimising the empirical risk. (MSE regression, the perceptron and SVM objectives are of this type.)",
      "Vapnik on two schools: applied analysis (minimising training errors is self-evident and needs no justification; find methods for constructing coefficients for all neurons) versus theoretical analysis (minimising training errors is not self-evident and needs justification; another inductive principle may generalise better; find the principle with the highest generalization ability and algorithms realising it).",
      "Four parts of SLT: (1) necessary and sufficient conditions for consistency of ERM (infinite samples); (2) rate of convergence (limited samples); (3) how to control the rate of convergence/generalization; (4) how to construct algorithms that control generalization. Six questions: definition of convergence of $R_{\\text{emp}}$ to $R$; is convergence guaranteed for ERM; necessary and sufficient conditions; difference between $R_{\\text{emp}}$ and $R$ with limited samples; how to control $R$ when only $R_{\\text{emp}}$ can be optimised; how SVM does it.",
      "Worst-case idea: average-case convergence $\\lim P\\{|R(\\alpha) - R_{\\text{emp}}(\\alpha)| > \\varepsilon\\} = 0$ does not imply that the optima converge; worst-case (uniform) convergence $\\lim P\\{\\sup_\\alpha |R(\\alpha) - R_{\\text{emp}}(\\alpha)| > \\varepsilon\\} = 0$ for all $\\varepsilon > 0$ guarantees that the optima converge.",
      "What we want: the true risk $R(\\alpha_l)$ of the minimiser of $R_{\\text{emp}}$, and how close it is to the minimal $\\inf R(\\alpha)$.",
      "VC dimension of a set of indicator functions (Vapnik and Chervonenkis 1968, 1971): the maximum number $h$ of vectors that can be separated into two classes in all $2^h$ ways by the set (shattered). Linear functions in $d$-D have VC dimension $d + 1$; the set of $\\sin()$ functions has infinite VC dimension.",
      "Main result: for indicator functions, with probability at least $1 - \\eta$, for all functions in the set $R(\\alpha) \\le R_{\\text{emp}}(\\alpha) + \\sqrt{[h(\\ln(2l/h) + 1) - \\ln(\\eta/4)]/l} = R_{\\text{emp}}(\\alpha) + \\Phi(h/l)$, $\\Phi$ monotonic. The bound is valid for finite VC dimension and can be loose when $h$ is very high.",
      "SRM (structural risk minimization): minimise both terms: empirical risk (depends on the specific function chosen by learning) and the confidence interval (depends on VC dimension, i.e. the machine design). Use nested structure $S_1 \\subset S_2 \\subset \\dots \\subset S_n$ with $h_1 \\le h_2 \\le \\dots \\le h_n$.",
      "Why largest margin is optimal: large margin then low VC dimension then low complexity then high generalization ability. Theorem: the set of canonical separating hyperplanes in $d$ dimensions with $\\lVert w \\rVert \\le A$ has VC dimension $h \\le \\min(R^2 A^2, d) + 1$, where $R$ is the radius of a sphere containing the data, so the VC dimension can be much smaller when the margin is controlled. This answers the conceptual issue: the optimal hyperplane in feature space can still generalise if the margin is controlled.",
      "Discussion: SVM = large-margin kernel machines, good for high-dimensional small-sample problems ('large p, small n'); open questions: choice of kernels, computation cost for big samples. SLT: Vapnik, 'Nothing is more practical than a good theory'; worst-case analysis; small-sample scenario; open questions: estimating VC dimension, learning theory for big data and deep learning."
    ]},
    { title: "6.9 Introduction to regularization methods", points: [
      "Ill-posed problem: $Af = F$, $f \\in \\mathcal{F}$, where small noise $\\lVert F - F_\\delta \\rVert < \\delta$ causes a large change in the solution; minimising $R(f) = \\lVert Af - F_\\delta \\rVert^2$ does not give a good solution. Regularization changes the objective to the regularized functional $R^*(f) = \\lVert Af - F_\\delta \\rVert^2 + \\lambda(\\delta)\\Omega(f)$, where $\\Omega(f)$ measures a desired property of the solution.",
      "SVM as ERM plus regularization: $\\min \\psi(w, \\xi) = \\frac{1}{2}(w \\cdot w) + C \\sum \\xi_i$, i.e. general form $\\min_f \\sum_i V(f(x_i), y_i) + \\lambda R(f)$: minimise a regularized loss function, regularized to ensure generalization.",
      "Family: $L_0$ regularization $\\min \\frac{1}{l} \\sum V(y_j, \\beta^\\top x_j) + \\lambda \\lVert \\beta \\rVert_0$; $L_1$ (Lasso, basis pursuit; Least Absolute Shrinkage and Selection Operator) $\\min \\frac{1}{l} \\sum (y_j - \\beta^\\top x_j)^2 + \\lambda \\lVert \\beta \\rVert_1$; $L_2$ (Tikhonov regularization) with $\\lambda \\lVert \\beta \\rVert^2$; $L_q$ with $\\lambda \\left(\\sum |\\beta_j|^q\\right)^{1/q}$; elastic net $\\min \\frac{1}{l} \\sum (y_j - \\beta^\\top x_j)^2 + \\lambda[\\alpha \\lVert \\beta \\rVert_1 + (1 - \\alpha)\\lVert \\beta \\rVert_2^2]$."
    ]}
  ],
  formulas: [
    ["Canonical form of separating hyperplane", "$y_i[(w \\cdot x_i) + b] \\ge 1,\\quad \\text{margin} = 2/\\lVert w \\rVert$"],
    ["Hard-margin primal", "$\\min \\frac{1}{2}(w \\cdot w)$  s.t.  $y_i[(x_i \\cdot w) + b] \\ge 1$"],
    ["Lagrangian", "$\\displaystyle L(w, b, \\alpha) = \\frac{1}{2}(w \\cdot w) - \\sum_i \\alpha_i \\{[(x_i \\cdot w) + b] y_i - 1\\},\\quad \\alpha_i \\ge 0$"],
    ["Saddle-point conditions", "$\\displaystyle \\sum_i \\alpha_i^0 y_i = 0,\\quad w_0 = \\sum_i y_i \\alpha_i^0 x_i$"],
    ["KKT condition", "$\\alpha_i^0 \\{[(x_i \\cdot w_0) + b_0] y_i - 1\\} = 0$"],
    ["Dual problem", "$\\displaystyle \\max W(\\alpha) = \\sum \\alpha_i - \\frac{1}{2} \\sum_{i,j} \\alpha_i \\alpha_j y_i y_j (x_i \\cdot x_j),\\quad \\alpha_i \\ge 0,\\ \\sum \\alpha_i y_i = 0$"],
    ["Decision function", "$\\displaystyle f(x) = \\operatorname{sign}\\left(\\sum_{\\text{SVs}} y_i \\alpha_i^0 (x_i \\cdot x) + b_0\\right)$"],
    ["Threshold", "$b_0 = -\\frac{1}{2}[(w_0 \\cdot x^*(1)) + (w_0 \\cdot x^*(-1))]$"],
    ["Soft-margin primal", "$\\displaystyle \\min \\frac{1}{2}(w \\cdot w) + C \\sum \\xi_i$  s.t.  $y_i[(w \\cdot x_i) + b] - 1 + \\xi_i \\ge 0,\\ \\xi_i \\ge 0$"],
    ["Soft-margin dual constraint", "$\\sum y_i \\alpha_i = 0,\\quad 0 \\le \\alpha_i \\le C$"],
    ["Kernel dual", "$\\displaystyle \\max Q(\\alpha) = \\sum \\alpha_i - \\frac{1}{2} \\sum \\alpha_i \\alpha_j y_i y_j K(x_i, x_j);\\quad f(x) = \\operatorname{sgn}\\left(\\sum \\alpha_i^* y_i K(x_i, x) + b^*\\right)$"],
    ["Kernel definition", "$K(x_i, x_j) = \\Phi(x_i) \\cdot \\Phi(x_j)$"],
    ["Mercer condition", "$\\displaystyle \\iint K(u, v) g(u) g(v)\\, du\\, dv \\ge 0$ for all $g \\in L_2(C)$"],
    ["Polynomial kernel", "$K(x, x_i) = (x \\cdot x_i + 1)^q$"],
    ["RBF kernel", "$\\displaystyle K(x, x_i) = \\exp\\left(-\\frac{\\lVert x - x_i \\rVert^2}{\\sigma^2}\\right)$"],
    ["Sigmoid kernel", "$K(x, x_i) = \\tanh(v(x \\cdot x_i) + c)$"],
    ["Risk functional", "$\\displaystyle R(\\alpha) = \\int Q(z, \\alpha)\\, dF(z)$"],
    ["Empirical risk", "$\\displaystyle R_{\\text{emp}}(\\alpha) = \\frac{1}{l} \\sum_i Q(z_i, \\alpha)$"],
    ["VC generalization bound", "$\\displaystyle R(\\alpha) \\le R_{\\text{emp}}(\\alpha) + \\sqrt{\\frac{h(\\ln(2l/h) + 1) - \\ln(\\eta/4)}{l}}$"],
    ["VC dimension of margin hyperplanes", "$h \\le \\min(R^2 A^2, d) + 1,\\quad \\lVert w \\rVert \\le A$"],
    ["L1 / L2 / elastic net", "$\\lambda \\lVert \\beta \\rVert_1  \\;/\\;  \\lambda \\lVert \\beta \\rVert_2^2  \\;/\\;  \\lambda[\\alpha \\lVert \\beta \\rVert_1 + (1 - \\alpha)\\lVert \\beta \\rVert_2^2]$"]
  ],
  terms: [
    ["Optimal hyperplane", "Separating hyperplane with maximal margin."],
    ["Margin", "Distance between the two classes' closest samples along $w$; $2/\\lVert w \\rVert$ in canonical form."],
    ["Support vector", "Training sample with non-zero $\\alpha_i$ (on the margin; also margin violators/errors in soft-margin SVM with $\\alpha_i = C$)."],
    ["Lagrange multiplier / dual problem", "$\\alpha_i$; the dual depends on data only through inner products."],
    ["KKT (Kuhn-Tucker) condition", "Complementary slackness: $\\alpha_i \\{y_i (w \\cdot x_i + b) - 1\\} = 0$."],
    ["Slack variable $\\xi_i$", "Allows a sample to violate the margin; penalised by $C$."],
    ["C parameter", "Penalty on errors in soft-margin SVM; also the upper bound of $\\alpha_i$."],
    ["Kernel trick", "Replace inner products by $K(x_i, x_j)$ to work implicitly in feature space."],
    ["Mercer theorem", "Condition under which $K$ is an inner product in some feature space."],
    ["RBF kernel", "Gaussian similarity kernel; SVM version of an RBF network."],
    ["Support vector network", "SVM viewed as a network with kernel hidden units over the support vectors."],
    ["SMO", "Sequential minimal optimization (Platt), a decomposition algorithm for SVM training."],
    ["One-vs-all (OVA)", "Multi-class via one binary SVM per class."],
    ["SVR and $\\varepsilon$-insensitive loss", "Support vector regression fitting within tolerance $\\varepsilon$."],
    ["Kernel machine", "Any linear method nonlinearised through inner products."],
    ["Risk functional / empirical risk", "Expected loss under unknown $F$ versus average loss on the training sample."],
    ["ERM", "Empirical risk minimization inductive principle."],
    ["VC dimension", "Largest number of points a function set can shatter; linear functions in $d$-D have $d + 1$."],
    ["SRM", "Structural risk minimization: minimise empirical risk plus VC confidence interval over nested function classes."],
    ["Regularization", "Add a penalty $\\lambda \\Omega(f)$ to the loss to control complexity ($L_0$, $L_1$/Lasso, $L_2$/Tikhonov, elastic net)."],
    ["Ill-posed problem", "Small data noise causes large solution change."]
  ],
  takeaways: [
    "Among the many separating hyperplanes choose the one with the largest margin; the dual form depends only on inner products, so kernels make it nonlinear without explicit high-dimensional mapping.",
    "SLT explains why: large margin means low VC dimension and small confidence interval, so structural risk is controlled (SRM). SVM is good for high-dimensional small-sample problems.",
    "SVM can be seen as ERM plus regularization; regularization is a general way to ensure generalization. Vapnik: nothing is more practical than a good theory."
  ]
};
