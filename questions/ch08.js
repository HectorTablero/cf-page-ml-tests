// Lecture 8 — Decision Trees, Random Forests and Ensembles (format: see lectures.js)
ML.questions[8] = {
  easy: [
    { q: "ID3 chooses the splitting attribute at a node with the…", o: ["*largest information gain", "smallest information gain", "largest number of values", "smallest entropy of the parent node"] },
    { q: "Which can be used as impurity measures when growing decision trees?", o: ["*Entropy", "*Gini impurity", "*Misclassification error", "Euclidean distance"] },
    { q: "Random Forest builds each tree from…", o: ["*a bootstrap sample: $N$ draws with replacement from the $N$ training cases", "a disjoint subset of the training samples", "the full training set without resampling", "the misclassified samples of the previous tree"] },
    { q: "For classification, a Random Forest outputs…", o: ["*the mode (majority vote) of the trees' classes", "the prediction of the deepest tree", "the average leaf depth", "the class of the first tree"] },
    { q: "In AdaBoost, after a round of training, misclassified samples…", o: ["*get larger weights in the next round", "get smaller weights", "are removed", "keep the same weights"] },
    { q: "In boosting, a weak learner only needs to be…", o: ["*better than chance", "perfect on the training set", "a deep neural network", "linear"] },
    { q: "Ockham's razor in machine learning suggests…", o: ["*preferring simpler models when the sample size is limited", "always using the most complex model", "using as many features as possible", "never pruning trees"] },
    { q: "Can decision trees be used for regression?", o: ["*Yes, regression trees (CART) choose splits that minimize the squared error", "No, only for classification", "Only with nominal targets", "Only after one-hot coding the target"] },
    { q: "In gradient tree boosting, each new tree is fitted to…", o: ["*the residuals (negative gradient of the loss) of the current ensemble", "the original targets", "a bootstrap sample of the features", "random labels"] },
    { q: "XGBoost stands for…", o: ["*eXtreme Gradient Boosting", "eXtended Graph Boosting", "eXact Gaussian Boosting", "eXplainable Gradient Bagging"] },
    { q: "True or false: the decisions of a decision tree can be read as a set of rules.", o: ["*True", "False"] },
    { q: "True or false: a tree node whose samples all belong to one class has maximum entropy.", o: ["True", "*False"] },
    { q: "True or false: all trees of a random forest are trained on exactly the same samples and compare the same features at every node.", o: ["True", "*False"] }
  ],
  medium: [
    { x: "math", q: "A node has 16 samples, 4 “yes” and 12 “no”. What is its entropy?", o: ["*$\\approx 0.811$ bits", "$\\approx 0.250$ bits", "$\\approx 1.000$ bit", "$\\approx 0.500$ bits"] },
    { x: "math", q: "In AdaBoost, a weak classifier with weighted error $\\varepsilon = 0.3$ gets voting weight $\\alpha = \\tfrac{1}{2} \\ln \\dfrac{1 - \\varepsilon}{\\varepsilon} \\approx {}$…", o: ["*$0.42$", "$0.30$", "$0.85$", "$0.70$"] },
    { q: "Which are ways to avoid overfitting in decision trees mentioned in the lecture?", o: ["*Stop growing when the information gain (or its significance) falls below a threshold", "*Grow the full tree and then prune it using validation data", "*Prune by the Minimum Description Length (MDL) principle", "Grow until every leaf holds a single sample"] },
    { q: "Which statement about Random Forest is correct?", m: 1, o: ["*At each node, the best split is searched among a random subset of $m$ variables", "It splits the samples randomly into disjoint groups, one per tree", "Each tree uses all variables at every node", "Trees are built one after another to correct earlier errors"] },
    { q: "How do Random Forest and boosting differ in how they build their trees?", o: ["*RF builds many independent random trees and combines them; boosting adds new models round by round to improve on the current ensemble", "RF builds trees sequentially; boosting builds them independently", "Both build exactly one tree", "Boosting uses bootstrap samples; RF never resamples"] },
    { q: "Which are weaknesses of AdaBoost listed in the lecture?", o: ["*It may not work if the weak learner is too complex, e.g. an SVM or ANN", "*It is sensitive to noise such as wrong labels", "It has many hyper-parameters to tune", "It cannot be combined with other classifiers"] },
    { q: "Compared with plain gradient boosting, XGBoost…", o: ["*uses a regularized objective and a second-order (gradient and Hessian) approximation of the loss", "replaces trees with neural networks", "uses bootstrap sampling instead of residuals", "only works for classification"] },
    { q: "A bootstrap sample of size $N$ is drawn with replacement from $N$ cases ($N$ large). About what fraction of the original cases appear in it at least once?", o: ["*$\\approx 63.2\\%$", "$\\approx 50\\%$", "$100\\%$", "$\\approx 36.8\\%$"] },
    { q: "A regression tree (CART) chooses each split to minimize…", o: ["*the sum of squared errors within the child nodes", "the entropy of the targets", "the number of leaves", "the Gini impurity of the targets"] },
    { q: "Why should the trees in a Random Forest be close to independent?", o: ["*Voting reduces errors only when the voters' errors are not strongly correlated", "Independent trees train faster", "Correlated trees cannot be combined", "Independence guarantees zero training error"] },
    { q: "True or false: AdaBoost gives larger weights to the samples that the previous weak learner misclassified.", o: ["*True", "False"] },
    { q: "True or false: the trees of a random forest must be trained one after another, because each tree corrects the previous one.", o: ["True", "*False"] },
    { q: "True or false: pruning a decision tree can raise its training error and still lower its test error.", o: ["*True", "False"] }
  ],
  hard: [
    { x: "math", q: "A parent node has 16 samples (4 “yes”). Splitting on Sex gives F: 9 samples (1 “yes”) and M: 7 samples (3 “yes”), with $I(9,1) \\approx 0.503$ and $I(7,3) \\approx 0.985$. What is $\\mathrm{Gain}(\\text{Sex})$?", o: ["*$\\approx 0.097$", "$\\approx 0.017$", "$\\approx 0.311$", "$\\approx 0.714$"] },
    { q: "A weak classifier in AdaBoost has weighted error $\\varepsilon = 0.5$. What is its voting weight $\\alpha = \\tfrac{1}{2} \\ln \\dfrac{1 - \\varepsilon}{\\varepsilon}$?", o: ["*$0$, it gets no say", "$0.5$", "$1$", "Infinite"] },
    { q: "What is the Gini impurity $1 - \\sum_i p_i^2$ of a node with two equally frequent classes?", o: ["*$0.5$", "$1$", "$0.25$", "$0$"] },
    { q: "In gradient boosting with squared loss $L = \\tfrac{1}{2}\\left(y - F(x)\\right)^2$, the negative gradient with respect to $F(x)$ is…", o: ["*$y - F(x)$, the residual", "$F(x) - y$", "$\\left(y - F(x)\\right)^2$", "$1$"] },
    { q: "XGBoost approximates the objective of round $t$ as $\\sum_i \\left[g_i f_t(x_i) + \\tfrac{1}{2} h_i f_t(x_i)^2\\right] + \\Omega(f_t)$. What are $g_i$ and $h_i$?", o: ["*The first and second derivatives of the loss with respect to the previous prediction", "The tree depth and number of leaves", "The sample weight and the label", "The learning rate and the regularization strength"] },
    { q: "Why is “Random Forest randomly splits the samples into multiple groups to build multiple trees” false?", m: 1, o: ["*RF draws a bootstrap sample (with replacement, overlapping) for each tree, not disjoint groups", "RF uses only one tree", "RF does not use samples, only features", "RF builds trees on the misclassified samples"] },
    { x: "off", q: "With squared loss, what is the very first model in gradient tree boosting usually?", o: ["*A single-node tree that predicts the mean of all targets", "A fully grown tree", "A random tree", "A linear regression"] },
    { q: "Why does a very deep, unpruned decision tree tend to overfit?", o: ["*Its deepest rules fit noise and special cases in the training data", "*Its training error goes to nearly zero while its capacity (complexity) grows", "It has high bias", "It ignores the training data"] },
    { x: "math", q: "For a bootstrap sample of size $N$ from $N$ cases, what is the probability that a given case is never drawn ($N$ large)?", o: ["*$(1 - 1/N)^N \\approx e^{-1} \\approx 0.368$", "$1/N$", "$0.5$", "$e^{-2} \\approx 0.135$"] },
    { q: "A decision tree is grown on 16 customers to predict whether they buy. At the root, the information gains are Sex $\\approx 0.097$, Wealth $\\approx 0.018$ and Age $\\approx 0.017$. Which statement is correct?", o: ["*Sex becomes the root, and the tree-growing step is repeated on each child", "Age becomes the root because it has two values", "Wealth becomes the root because it has the most values", "No split is made because all gains are below $0.1$"] },
    { q: "True or false: in boosting, each weak learner only needs to be better than random guessing.", o: ["*True", "False"] },
    { q: "True or false: a vote among many identical trees is as helpful as a vote among many independent trees of the same quality.", o: ["True", "*False"] }
  ]
};
