// Lecture 8 summary — Decision Trees, Random Forest and Ensemble Learning
ML.summaries[8] = {
  overview: "Covers decision trees (ID3 with entropy and information gain, a worked 16-sample example, regression trees/CART), overfitting and pruning with Ockham's razor, random forests (bootstrapping plus random feature subsets, Breiman 2001), ensemble learning with weak classifiers and AdaBoost (Freund and Schapire 1997), and gradient boosting (GBDT, XGBoost). The common thread: simple, interpretable tree models become strong when many are combined democratically or sequentially.",
  sections: [
    { title: "8.1 Decision tree", points: [
      "Many everyday decisions are tree-like: medical diagnosis (fever? cough? then Covid-19 tests, lung check, throat check), marketing strategy, credit risk assessment, production control, policy making. A decision tree on nominal variables (e.g. gender then age $< 35$ or $\\ge 35$ then married or not) outputs class labels at leaves, and can be read as a set of inference rules. Question: can a machine learn such trees?",
      "Basic tree-growing algorithm: growtree(data): if data are not perfectly classified, find the 'best' splitting feature (attribute) $A$; for each value $a$ of $A$ create a child with data$_a$ = data restricted to $A = a$ and call growtree(data$_a$). The key question is what 'best' means.",
      "ID3 (Iterative Dichotomiser 3, Quinlan 1979) uses Shannon entropy (1949) as the impurity measure: $H = -\\sum_i p_i \\log_2 p_i$. Large entropy means high impurity (poor classification), small entropy means low impurity (good). Other impurity measures: entropy impurity, Gini impurity, classification error.",
      "Information gain chooses the node: for a node with $N$ samples, $N_1$ of class 1, $H(N, N_1) = -\\frac{N_1}{N} \\log_2 \\frac{N_1}{N} - \\frac{N - N_1}{N} \\log_2 \\frac{N - N_1}{N}$. Expanding by feature $A$ with values $a_1 \\dots a_k$ ($N_j$ samples with value $a_j$, $N_{j1}$ of class 1) gives the lower-node entropy $E(A) = \\sum_j \\frac{N_j}{N} H(N_j, N_{j1})$; $\\text{Gain}(A) = H(N, N_1) - E(A)$ (decrease of impurity). Pick the feature with maximum gain.",
      "Worked example (16 samples with age, sex, wealth, buying; 4 buyers): $H(16, 4) = 0.8113$. Age ($< 35$: 6 samples with 1 yes; $> 35$: 10 with 3 yes): $E(\\text{age}) = \\frac{6}{16} H(6, 1) + \\frac{10}{16} H(10, 3) = 0.7946$, $\\text{Gain}(\\text{age}) = 0.0167$. $\\text{Gain}(\\text{sex}) = 0.0972$ (F: 9 samples 1 yes; M: 7 samples 3 yes). $\\text{Gain}(\\text{wealth}) = 0.0177$ (Low 6/1 yes, Mid 7/2 yes, High 3/1 yes). Maximum gain is sex, so sex is the root.",
      "Next level: for the male branch $H(7, 3) = 0.9852$, $\\text{Gain}(\\text{age}) = 0.9852$ (age separates it perfectly), $\\text{Gain}(\\text{wealth}) = 0.688$. For the female branch $H(9, 1) = 0.5032$, $\\text{Gain}(\\text{age}) = 0.2222$, $\\text{Gain}(\\text{wealth}) = 0.5032$ (wealth separates perfectly). Final tree: Sex; Male then Age ($< 35$ No, $> 35$ Yes); Female then Wealth (Low/Mid No, High Yes). Rules: if male and not too young, Yes; if female and not wealthy, No.",
      "Regression tree (CART): same idea as a classification tree, but splits are chosen to minimise the sum of squared errors $\\sum (y_i - \\bar{y}_{\\text{region}})^2$; each leaf predicts the mean of its samples."
    ]},
    { title: "8.2 Overfitting and tree pruning", points: [
      "Toy example: deciding whether to play tennis from outlook, humidity, temperature, wind. A deep tree can produce rules like 'if outlook sunny, humidity normal, but temperature not mild then play' — the risk of overfitting if the tree grows too deep. 'Too much of a good thing can backfire': training error keeps falling with tree size while test error rises (compare the VC bound $R \\le R_{\\text{emp}} + \\Phi(h/l)$).",
      "Regularized form: $R^*(f) = R_{\\text{emp}}(f) + \\lambda \\Omega(f)$ (penalise tree complexity).",
      "Ockham's razor: William of Ockham (1285–1347), 'Non sunt multiplicanda entia praeter necessitatem' (entities are not to be multiplied beyond necessity), the law of parsimony; Einstein: 'Everything should be made as simple as possible, but not simpler.' In ML: prefer simple models over complex ones when the sample size is limited.",
      "Solution 1, pruning: stop growing in time (threshold on the information gain value or its significance), or grow the full tree then prune (pruning based on a validation set, or the MDL principle, Minimum Description Length). Solution 2: introduce 'democracy' in decision making, i.e. many trees."
    ]},
    { title: "8.3 Random forest", points: [
      "Random Forest (Leo Breiman, Machine Learning 45:5–32, 2001; Breiman 1928–2005). Idea of democracy (Greek 'rule by people'): reduce the risk of a single decision maker; many decision trees should be better than one. But this fails if the voters are not independent (misled by the same sources) or the sampling is biased, so the voting trees should be independent.",
      "How to get many independent trees from one dataset? Bootstrapping (from 'pulling oneself up by one's bootstraps', 1834): in statistics, random sampling with replacement, e.g. resampling to estimate a mean and reduce variance of the estimate.",
      "RF method: generate multiple trees by bootstrapping, i.e. choosing $N$ times with replacement from the $N$ training cases; at each node of each tree, randomly choose $m$ variables and compute the best split on only those $m$ variables; grow each tree without pruning; the RF classifier outputs the class that is the mode (majority vote) of the individual trees' outputs.",
      "Open question raised: how to evaluate the contribution of each feature (variable) in an RF?"
    ]},
    { title: "8.4 Ensemble learning and AdaBoost", points: [
      "Ways to improve a classifier: better features, better classifier, transform samples to a new space, add prior and contextual information, get more data, or boost existing methods.",
      "Basic consideration: building a strong classifier is hard but weak classifiers (just better than chance, e.g. calling any big red blob or any round object an 'apple') are easy. Can we combine weak classifiers? 'Three humble shoemakers brainstorming will make a great statesman' (三个臭皮匠顶个诸葛亮).",
      "Combining classifiers: $h_1(x), \\dots, h_T(x)$ with voting weights $\\alpha_t$: $f(x) = \\alpha_1 h_1(x) + \\dots + \\alpha_T h_T(x)$; prediction $y = \\operatorname{sign}(f(x))$. Weights should be higher for more reliable classifiers; $h_t$ may be simple (e.g. single-feature classifiers).",
      "AdaBoost (Freund and Schapire, 1997): treat all samples equally at first and build a simple weak classifier; maintain a weight distribution over training samples reflecting how hard they are to classify; misclassified examples get larger weights in the next round (more attention); after each classifier is built, adjust sample weights and record the classifier's quality (its voting weight); after $T$ rounds stop and let all weak classifiers vote.",
      "Toy example (Chen Yu / Veksler slides): round errors $\\varepsilon_1 = 0.30$, $\\varepsilon_2 = 0.21$, $\\varepsilon_3 = 0.14$ give classifier weights $\\alpha_1 = 0.42$, $\\alpha_2 = 0.65$, $\\alpha_3 = 0.92$ (consistent with $\\alpha_t = \\frac{1}{2} \\ln\\frac{1 - \\varepsilon_t}{\\varepsilon_t}$); the final classifier is $\\operatorname{sgn}[0.42 \\operatorname{sgn}(x_1 - 3) + 0.65 \\operatorname{sgn}(x_1 - 7) + 0.92 \\operatorname{sgn}(x_2 - 4)]$ with decision stumps on single features.",
      "Pros: good generalization, boosting increases margins, fast and simple, only one parameter $T$, flexible (works with many classifiers), only needs a weak learner better than chance. Cons: may not work if the weak learner is too complex (overfitting), e.g. boosting an SVM or ANN; sensitive to noise (wrong labels) and may over-emphasise noisy samples.",
      "Improved boosting: gradient boosting such as GBDT (Gradient Boosting Decision Tree), XGBoost (eXtreme Gradient Boosting), LightGBM (Light Gradient Boosting Machine)."
    ]},
    { title: "8.5 Gradient boosting and XGBoost", points: [
      "Random forest versus boosting: RF makes many random trees and sums (votes) them; boosting starts from a naïve weak model and adds new, improved models over multiple rounds (evaluate loss, build a new model, ensemble new and old).",
      "AdaBoost puts more weight on error samples in the new model; GBDT uses the gradient of the loss to find a better new model.",
      "Gradient tree boosting builds decision trees (CARTs) iteratively using predictive residuals (target minus prediction): in each round a new tree is fit to the residuals (negative gradients) of the current ensemble; each tree moves the model in the right direction and updates are based on a loss gradient. Update: $F_t(x) = F_{t-1}(x) + h(x, \\cdot)$; pseudo-residual $r_i = -\\partial L(y_i, F(x_i)) / \\partial F(x_i)$ evaluated at $F_{t-1}$, and for squared loss equals $y_i - F_{t-1}(x_i)$. Reference: Friedman, Greedy function approximation: a gradient boosting machine, Annals of Statistics, 2001.",
      "XGBoost (Chen and Guestrin, KDD'16): the most popular engineering implementation of gradient boosting, an optimised library of high efficiency, flexibility and portability pushing the extreme of machines' computation limits. Techniques: regularized objective function and approximation with first- and second-order gradient statistics of the loss.",
      "Additive model $\\hat{y}^{(t)} = \\hat{y}^{(t-1)} + f_t(x)$; objective at round $t$: $L^{(t)} = \\sum_i l(y_i, \\hat{y}_i^{(t-1)} + f_t(x_i)) + \\Omega(f_t) \\approx \\sum_i \\left[g_i f_t(x_i) + \\frac{1}{2} h_i f_t^2(x_i)\\right] + \\Omega(f_t)$, with $g_i = \\partial l(y_i, \\hat{y}^{(t-1)}) / \\partial \\hat{y}^{(t-1)}$ and $h_i = \\partial^2 l / \\partial (\\hat{y}^{(t-1)})^2$.",
      "The lecturer showed an example of his own AI-assisted learning dialogue with ChatGPT on gradient tree boosting (questions about the first single-node model, how to compute gradients, depth of later trees, why not start with a multi-node CART, when to stop, and the motivations for XGBoost), as a model for productive prompting. Homework 5: learn XGBoost principles (boosting, weak learners, regularization), when it works or not, and experiment on ICU data with different hyperparameters. A call for AAL case examples (AI mistakes and corrections, beautiful examples, smart prompting) is collected in December."
    ]}
  ],
  formulas: [
    ["Entropy", "$\\displaystyle H = -\\sum_i p_i \\log_2 p_i$"],
    ["Node entropy", "$\\displaystyle H(N, N_1) = -\\frac{N_1}{N} \\log_2 \\frac{N_1}{N} - \\frac{N - N_1}{N} \\log_2 \\frac{N - N_1}{N}$"],
    ["Expected entropy after split", "$\\displaystyle E(A) = \\sum_j \\frac{N_j}{N} H(N_j, N_{j1})$"],
    ["Information gain", "$\\text{Gain}(A) = H(N, N_1) - E(A)$"],
    ["Regression-tree split criterion", "$\\displaystyle \\text{minimise } \\sum_{i \\in \\text{region}} (y_i - \\bar{y})^2$"],
    ["Regularized risk", "$R^*(f) = R_{\\text{emp}}(f) + \\lambda \\Omega(f)$"],
    ["Ensemble vote", "$\\displaystyle f(x) = \\sum_t \\alpha_t h_t(x),\\quad \\hat{y} = \\operatorname{sign}(f(x))$"],
    ["AdaBoost classifier weight", "$\\displaystyle \\alpha_t = \\frac{1}{2} \\ln\\frac{1 - \\varepsilon_t}{\\varepsilon_t}$  (matches $0.30 \\to 0.42$, $0.21 \\to 0.65$, $0.14 \\to 0.92$)"],
    ["Gradient boosting update", "$\\displaystyle F_t(x) = F_{t-1}(x) + h(x)$, $h$ fits $r_i = -\\frac{\\partial L(y_i, F)}{\\partial F}$ at $F_{t-1}$"],
    ["Squared-loss residual", "$r_i = y_i - F_{t-1}(x_i)$"],
    ["XGBoost additive model", "$\\hat{y}^{(t)} = \\hat{y}^{(t-1)} + f_t(x)$"],
    ["XGBoost objective", "$\\displaystyle L^{(t)} \\approx \\sum_i \\left[g_i f_t(x_i) + \\frac{1}{2} h_i f_t^2(x_i)\\right] + \\Omega(f_t)$"],
    ["XGBoost statistics", "$g_i = \\partial_{\\hat{y}} l(y_i, \\hat{y}^{(t-1)}),\\quad h_i = \\partial^2_{\\hat{y}} l(y_i, \\hat{y}^{(t-1)})$"]
  ],
  terms: [
    ["Decision tree", "Classifier made of feature tests at nodes and class labels at leaves; readable as rules."],
    ["ID3", "Quinlan's 1979 algorithm that grows trees by maximal information gain."],
    ["Entropy / impurity", "Shannon measure of class mixture; Gini impurity and classification error are alternatives."],
    ["Information gain", "Reduction of entropy achieved by a split."],
    ["Regression tree / CART", "Tree with real-valued leaves chosen to minimise squared error."],
    ["Overfitting", "Fitting training data too closely so test performance degrades; deep trees overfit."],
    ["Pruning", "Stopping tree growth early or cutting a full tree back, using validation or MDL."],
    ["MDL", "Minimum Description Length principle for choosing a simple model."],
    ["Ockham's razor", "Prefer the simpler explanation or model when data are limited."],
    ["Bootstrap", "Random sampling with replacement."],
    ["Random forest", "Ensemble of trees from bootstrap samples with random feature subsets at each node, combined by majority vote."],
    ["Weak classifier / weak learner", "Classifier only slightly better than chance."],
    ["AdaBoost", "Boosting that reweights samples and weights classifiers by accuracy."],
    ["Boosting", "Sequentially adding models that correct earlier ones."],
    ["GBDT", "Gradient Boosting Decision Tree: trees fitted to negative gradients (residuals)."],
    ["XGBoost / LightGBM", "Efficient regularized implementations of gradient boosting."],
    ["Decision stump", "One-feature threshold classifier used as weak learner."]
  ],
  takeaways: [
    "Decision trees are interpretable and easy to learn greedily with information gain, but they overfit; control complexity by pruning (Ockham's razor) or by combining many trees.",
    "Random forest reduces variance by averaging independent-ish trees (bootstrap plus random feature subsets); boosting builds a strong learner from weak ones sequentially (AdaBoost reweights samples, gradient boosting fits residuals).",
    "Boosting with too-complex weak learners or noisy labels can fail; the weak learner only needs to beat chance."
  ]
};
