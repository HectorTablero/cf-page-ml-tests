// Lecture 2 summary — Pattern Classifiers and Their Assessment
ML.summaries[2] = {
  overview: "Introduces pattern recognition vocabulary (samples, features, classes, classifiers, training, supervised vs unsupervised) with a toy man/woman example, then covers how to assess classifiers: error rate, the confusion-matrix metrics, ROC and PR curves, multi-class metrics, test sets and cross-validation, the role of prevalence via Bayes' rule (the trisomy 13 story), and permutation tests for inferring real input-output relations.",
  sections: [
    { title: "2.1 Basic concepts in pattern recognition", points: [
      "Pattern recognition: humans turn observations into judgements; machines map measured features $x \\in \\mathbb{R}^d$ to class labels $y \\in \\{\\omega_1, \\omega_2, \\dots\\}$. ML for PR means letting machines learn pattern recognition skills.",
      "Toy example: classify man vs woman from two features, hair length ($x_1$) and Adam's apple size ($x_2$). A line $a \\cdot x_1 + b \\cdot x_2 + c = 0$ separates them: $g(x) > 0$ for one class (blue dots) and $g(x) < 0$ for the other (red dots).",
      "Sample: in statistics, a set of examples drawn from a population (its elements are sample points/instances/observations; sample size = number of instances). In everyday and CS usage 'a sample' often means one instance and 'sample set' the collection.",
      "Features are quantitative attributes of a sample relevant to the task; feature vectors live in a feature space and are the machine's input. A class is a subset of samples with a shared property, i.e. a region in feature space; class labels are the output.",
      "Classifier/discriminant: a function of the features that assigns samples to classes (the 'machine'), $y = f(x)$. Classification (decision) boundary: the boundary between class regions in feature space.",
      "Training/learning: deciding the variable (trainable) parameters of the classifier by an algorithm on training data; hyper-parameters are pre-defined, not trained. Known samples have labels, unknown samples do not, test samples are known samples pretended to be unknown to test the trained machine.",
      "Supervised learning/PR trains with known samples; unsupervised learning/PR uses only unknown samples (clustering). A typical PR system: object then sensor then feature extractor (selection/transformation, manifold learning) then classifier/predictor then output (decision, action). Supervised methods: FLD, perceptron, regression, logistic regression, ANN, SVM, decision tree/RF, Bayesian; unsupervised: k-means, hierarchical clustering, SOM, GMM. Deep learning is 'end-to-end' (CNN, RNN, LSTM, AE, DBN, RBM, GAN, VAE)."
    ]},
    { title: "2.2.1 Errors, precision and accuracy", points: [
      "Error: a sample on which the classifier is wrong. Error rate $= n/N$, where $n$ = number of errors and $N$ = number of samples (the literature sometimes calls the rate simply 'error'). Not all errors are equal: different mistakes have different costs.",
      "Diagnostic-test terms: positive (the disease/thing is there), negative (it is not). Confusion matrix: rows disease present / absent, columns test positive / negative, cells TP, FN, FP, TN.",
      "Hypothesis-testing view: $H_0$ vs $H_1$. Rejecting $H_0$ = declared positive. Type I error = false positive (rate $\\alpha = \\text{FP}/N_0$); type II error = false negative (rate $\\beta = \\text{FN}/N_1$). Sensitivity $= \\text{TP}/N_1 = 1 - \\beta$; specificity $= \\text{TN}/N_0 = 1 - \\alpha$.",
      "Metrics for binary classification: sensitivity (recall, detection rate), specificity, precision (PPV, $= \\text{TP}/(\\text{TP}+\\text{FP})$), accuracy, false discovery rate $\\text{FDR} = \\text{FP}/(\\text{TP}+\\text{FP})$, F1 score, and Matthews correlation coefficient MCC.",
      "Advice on jargon: understand the intuition and always write the definitions in explicit form to avoid confusion."
    ]},
    { title: "2.2.2 ROC curves and PR curves", points: [
      "A single result depends on the decision threshold, which trades off false positives against false negatives. To evaluate the classifier itself, sweep the threshold.",
      "ROC (Receiver Operating Characteristic) curve: plot sensitivity (TPR) against $1 - \\text{specificity}$ ($\\text{FPR} = \\alpha$) as the threshold varies. Example used: euthyroid vs hypothyroid diagnosis (Tape, Univ. of Nebraska).",
      "AUC (area under the curve): AUC $= 1$ is perfect, AUC $= 0.5$ is worthless (random guess). The name comes from signal detection theory in World War II and entered medicine in the 1970s.",
      "PR curve: precision (correct among all positive claims) versus recall (correct among all positive samples); useful with imbalanced classes."
    ]},
    { title: "2.2.3 Multi-class metrics", points: [
      "Challenge: with $c$ classes the confusion matrix is $c \\times c$; use accuracy $= \\frac{1}{N} \\sum 1(\\hat{y}_i = y_i)$ and error rate.",
      "Cohen's kappa uses the confusion matrix: $\\kappa = (p_o - p_e)/(1 - p_e)$, where $p_o$ is the accuracy and $p_e = \\sum_k r_k c_k / N^2$ from the sums $r_k$ of the $k$th row and $c_k$ of the $k$th column. Kappa corrects for models with strong biases.",
      "Per-class binary metrics (one class vs rest): precision, recall, $F1_k = 2\\text{TP}_k / (2\\text{TP}_k + \\text{FP}_k + \\text{FN}_k)$.",
      "Macro-average: unweighted mean of per-class metrics. Micro-average: pool TP, FP, FN over all classes first (every sample contributes equally). Weighted average: weight each class (e.g. by its size).",
      "Similarity-based metrics: Hamming loss (fraction of label mismatches) and Jaccard score $|\\hat{Y} \\cap Y| / |\\hat{Y} \\cup Y|$; for Hamming lower is better.",
      "Cross-entropy (log) loss $= -\\frac{1}{N} \\sum_i \\sum_k y_{i,k} \\log p_{i,k}$, the negative log-likelihood the model gives each sample."
    ]},
    { title: "2.3 Experiment design for assessing classifiers", points: [
      "Goal: estimate performance on all future samples. True error rate = expected error rate on future unknown data. Training error (apparent, re-substitution, empirical error) is measured on the training set and is optimistic.",
      "Independent test set of size $n$, not used in training: test error $\\hat{\\varepsilon} = k/n$ ($k$ wrong predictions) is an unbiased estimate of the true error, but its confidence interval depends on $n$, so reliable estimates need a large test set.",
      "Dilemma with limited data: more training data gives better expected performance but leaves a smaller test set (less confident assessment); a larger test set gives a better assessment but poorer trained machine.",
      "$n$-fold cross validation: split $N$ samples into $n$ subsets; for each round use 1 subset for testing and $n - 1$ for training; count errors over all $n$ rounds to get the CV error. Typical choices 3-, 5-, 10-fold.",
      "LOOCV (leave-one-out): $n = N$, each sample is the test set once, trained on $N - 1$ samples.",
      "CV is widely used for evaluating classifiers, is slightly conservative (almost unbiased estimate of a machine trained on $(n-1)/n$ of the data) and is also widely used to tune algorithms and hyper-parameters."
    ]},
    { title: "2.4 Error assessment and decision in real-world situations", points: [
      "Prenatal diagnosis story: a company advertised 99.9% accuracy for a trisomy test; a baby tested negative was born with trisomy 13 (Patau syndrome). The company argued the regulation only required detection rate (sensitivity) above 70%, so it was innocent.",
      "Accuracy and sensitivity do not answer what parents care about: the false omission rate $P(\\omega_+ \\mid \\text{test}-)$ and false discovery rate $P(\\omega_- \\mid \\text{test}+)$. The key missing factor is prevalence (prior probability) $P(\\omega_+) = P / (P + N)$; for Patau syndrome about 1/10000 to 1/21700.",
      "Hypothetical: $P + N = 100{,}000$ with $P = 10$. If $\\text{TP} = 0$, $\\text{FN} = 10$, $\\text{TN} = 99{,}990$, then $\\text{Acc} = 99.99\\%$, $\\text{Sn} = 0\\%$, $\\text{Sp} = 100\\%$; if $\\text{TP} = 7$, $\\text{FN} = 3$, $\\text{Acc} = 99.997\\%$, $\\text{Sn} = 70\\%$. Take-home: accuracy may mean nothing if prevalence is ignored.",
      "Bayes' rule converts sensitivity $\\text{Sn} = P(T_+ \\mid \\omega_+)$, specificity $\\text{Sp} = P(T_- \\mid \\omega_-)$ and prevalence into the quantities we care about: $P(\\omega_+ \\mid T_-) = \\dfrac{(1 - \\text{Sn})P(\\omega_+)}{(1 - \\text{Sn})P(\\omega_+) + \\text{Sp}(1 - P(\\omega_+))}$ and $P(\\omega_+ \\mid T_+) = \\dfrac{\\text{Sn} \\cdot P(\\omega_+)}{\\text{Sn} \\cdot P(\\omega_+) + (1 - \\text{Sp})(1 - P(\\omega_+))}$.",
      "Numbers: Patau case with $\\text{Sn} = 0.7$ and prior $0.00001$ gives $P(\\omega_+ \\mid T_-) \\approx 0.3\\, P(\\omega_+) = 0.000003$. Genetic test case: prevalence $10^{-6}$, sensitivity 100%, specificity 99.99% gives $P(\\omega_+ \\mid T_+) \\approx 1\\%$, about $10^4 P(\\omega_+)$; so a positive test still means only about 1% chance of disease. Discussion: whether to take the test, what to do if positive, whether infectiousness changes it, and what else matters for the decision."
    ]},
    { title: "2.5 Inferring relations from classification performance", points: [
      "AI4Science question: if a machine predicts $y$ from $x$ with accuracy 80% (or 70%, 90%), can we conclude a genuine relation exists between $x$ and $y$?",
      "Principle of data-based scientific inference: make a guess (alternative hypothesis) but assume it is wrong (null hypothesis); compare observed data with what is expected under $H_0$; if $H_0$ cannot explain it, accept the guess. p-value = probability of the observation under $H_0$; $p < 0.05$ is a 'psychological threshold', meaning the chance of being wrong (type I error) is 5%.",
      "The key question is: what would the error be if $H_0$ were true? Answer by a permutation test.",
      "Permutation test for ML performance: (1) apply the machine on the true data; (2) shuffle the class labels, let the machine learn on the permuted data as if real and record performance; repeat for a predefined number of rounds; (3) compare true-data performance with the permuted-data distribution to get the p-value."
    ]},
    { title: "2.6 Discussion", points: [
      "Competition scenario: task, data and assessment are pre-defined and the goal is to show 'I'm better'. Real-world scenario: the task must be defined, data collected and assessment experiments designed; the goal is to solve real-world problems.",
      "Homework 1: weekly summary, set up AI tools and Python, sign the ICF and baseline self-assessment, AI-assisted exercise on classification metrics and prevalence in decision making."
    ]}
  ],
  formulas: [
    ["Error rate", "$\\varepsilon = n / N$  ($n$ errors out of $N$ samples)"],
    ["Sensitivity (recall, TPR)", "$\\displaystyle \\text{Sn} = \\frac{\\text{TP}}{\\text{TP} + \\text{FN}} = 1 - \\beta$"],
    ["Specificity", "$\\displaystyle \\text{Sp} = \\frac{\\text{TN}}{\\text{TN} + \\text{FP}} = 1 - \\alpha$"],
    ["Type I / II error rates", "$\\displaystyle \\alpha = \\frac{\\text{FP}}{\\text{FP} + \\text{TN}},\\quad \\beta = \\frac{\\text{FN}}{\\text{TP} + \\text{FN}}$"],
    ["Precision (PPV)", "$\\displaystyle \\text{Pre} = \\frac{\\text{TP}}{\\text{TP} + \\text{FP}}$"],
    ["Accuracy", "$\\displaystyle \\text{Acc} = \\frac{\\text{TP} + \\text{TN}}{\\text{TP} + \\text{TN} + \\text{FP} + \\text{FN}}$"],
    ["False discovery rate", "$\\displaystyle \\text{FDR} = \\frac{\\text{FP}}{\\text{TP} + \\text{FP}}$"],
    ["F1 score", "$\\displaystyle F1 = \\frac{2 \\cdot \\text{Pre} \\cdot \\text{Rec}}{\\text{Pre} + \\text{Rec}} = \\frac{2\\text{TP}}{2\\text{TP} + \\text{FP} + \\text{FN}}$"],
    ["MCC", "$\\displaystyle \\text{MCC} = \\frac{\\text{TP} \\cdot \\text{TN} - \\text{FP} \\cdot \\text{FN}}{\\sqrt{(\\text{TP}+\\text{FP})(\\text{TP}+\\text{FN})(\\text{TN}+\\text{FP})(\\text{TN}+\\text{FN})}}$"],
    ["Cohen's kappa", "$\\displaystyle \\kappa = \\frac{p_o - p_e}{1 - p_e},\\quad p_e = \\sum_k r_k c_k / N^2$"],
    ["Cross-entropy loss", "$\\displaystyle -\\frac{1}{N} \\sum_i \\sum_k y_{i,k} \\log p_{i,k}$"],
    ["Test error estimate", "$\\hat{\\varepsilon} = k / n$  ($k$ wrong out of $n$ test samples)"],
    ["Prevalence", "$\\displaystyle P(\\omega_+) = \\frac{P}{P + N}$"],
    ["False omission rate (Bayes)", "$\\displaystyle P(\\omega_+ \\mid T_-) = \\frac{(1 - \\text{Sn})P(\\omega_+)}{(1 - \\text{Sn})P(\\omega_+) + \\text{Sp}(1 - P(\\omega_+))}$"],
    ["Positive predictive value (Bayes)", "$\\displaystyle P(\\omega_+ \\mid T_+) = \\frac{\\text{Sn} \\cdot P(\\omega_+)}{\\text{Sn} \\cdot P(\\omega_+) + (1 - \\text{Sp})(1 - P(\\omega_+))}$"]
  ],
  terms: [
    ["Sample / instance", "One observation; 'sample' in statistics is the whole set drawn from a population."],
    ["Feature space", "Space of feature vectors, the machine's input domain."],
    ["Classifier / discriminant", "Function $y = f(x)$ assigning samples to classes."],
    ["Decision boundary", "Border between class regions in feature space."],
    ["Hyper-parameter", "Pre-defined parameter, not learned in training."],
    ["Known / unknown / test samples", "Labeled; unlabeled; labeled samples held out to test."],
    ["Training (apparent) error", "Error on the training set; also re-substitution or empirical error."],
    ["True error rate", "Expected error on future unknown data."],
    ["Confusion matrix", "Table of TP, FN, FP, TN (or $c \\times c$ for multi-class)."],
    ["Type I / Type II error", "False positive / false negative."],
    ["Sensitivity / specificity", "Fraction of positives / negatives correctly identified."],
    ["Precision (PPV)", "Fraction of positive claims that are correct."],
    ["ROC curve and AUC", "Sensitivity vs $1 - \\text{specificity}$ over thresholds; AUC 1 perfect, 0.5 random."],
    ["PR curve", "Precision vs recall over thresholds."],
    ["Macro / micro / weighted average", "Ways to combine per-class metrics: equal class weight / pool samples / class-weighted."],
    ["n-fold CV and LOOCV", "Rotate test subset over $n$ folds; LOOCV has $n = N$."],
    ["Prevalence (prior)", "$P(\\omega_+)$, the base rate of the positive class."],
    ["Permutation test", "Shuffle labels repeatedly to build the null distribution of a performance measure and get a p-value."],
    ["p-value", "Probability of the observation (or more extreme) under the null hypothesis."]
  ],
  takeaways: [
    "Accuracy may mean nothing if prevalence is not considered; use Bayes' rule to get the quantities users actually care about (false omission rate, positive predictive value).",
    "Choose metrics deliberately and write definitions explicitly; for threshold-based classifiers evaluate the whole ROC/PR curve.",
    "Training error is optimistic; use an independent test set or cross-validation, and use permutation tests to decide whether a performance reflects a genuine input-output relation."
  ]
};
