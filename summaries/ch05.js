// Lecture 5 summary — Classical Artificial Neural Networks
ML.summaries[5] = {
  overview: "Reviews the history of perceptrons and neural networks (Rosenblatt, Minsky and Papert's criticism, the AI winter, symbolism vs connectionism, cybernetics) and then develops the multi-layer perceptron (MLP) and the back-propagation (BP) algorithm, its representation power, use for classification (one-hot, softmax, cross-entropy) and regression, application examples, and practical tips for structure design and training. MLP with BP is the foundation of deep learning.",
  sections: [
    { title: "5.1 A brief history", points: [
      "Perceptron controversy: at a 1958 US Navy press conference Rosenblatt made claims about the perceptron that caused heated controversy; the New York Times reported on them. Minsky and Papert's book Perceptrons: An Introduction to Computational Geometry (MIT Press, 1969) criticised perceptrons, and the book is said to have 'killed' them.",
      "When did AI start? Many say 1956 at the Dartmouth Workshop, which is not exactly true; the term 'Artificial Intelligence' was coined by John McCarthy in 1955 (Dartmouth proposal: every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it).",
      "AI winter (1960s–1980s): winter for connectionism but summer for symbolism, GOFAI (good old-fashioned AI): AI based on high-level human-readable symbolic representations, logic and search; the dominant paradigm from mid-1950s to late 1980s (reasoning, problem solving, knowledge representation). Most successful example: expert systems, e.g. MYCIN (Stanford, 1972, 600 production rules), CADUCEUS (Pittsburgh, 1980s, diagnose up to 1000 diseases); also IBM Deep Blue (1997) and IBM Watson (2011).",
      "McCulloch-Pitts model (1943): because of the 'all-or-none' character of nervous activity, neural events can be treated with propositional logic; neurons are units of logic calculation. It later evolved into $y = \\operatorname{sgn}(\\sum w_i x_i + w_0)$.",
      "Cybernetics movement (1940s–50s): understanding living and artificial systems through information processing and transfer rather than energy transfer; 'control and communication in the animal and the machine'; figures include Turing, McCulloch, Shannon, Wiener, von Neumann and Craik. Norbert Wiener, Cybernetics (1948): feedback is essential for machines and animals; 'Information is information, not matter or energy'. Wiener worked at Tsinghua from 08/1935 to 06/1936 (teaching Fourier series/transform, studying electronic filters, analog computers and feedback) and called 1935 the turning point of his career.",
      "Two schools of the 1940s–60s: connectionism (neuron model McCulloch and Pitts 1943, cybernetics Wiener 1948, Hebb's cell-assemblies/Hebb rule 1949, Rosenblatt's perceptron 1957 and Principles of Neurodynamics 1962; Rosenblatt: a perceptron would learn to do anything it was possible to program it to do) versus symbolism/logic programming (McCarthy 1955, Dartmouth 1956, represented by Minsky and Papert; 'No machine can learn to recognize X unless it possesses, at least potentially, some scheme for representing X'; 'One simply cannot learn enough by studying learning by itself').",
      "Why did the book kill the perceptron? A single perceptron cannot solve linearly non-separable problems (e.g. XOR). These can be implemented with multiple neurons in layers (early multilayer perceptrons), but nobody knew how to train them, and this approach 'virtually died out' for about 20 years (1960s–1980s). Why gradient descent failed: with sign activations, gradients for the middle layers cannot be computed. Solution: replace sign by a differentiable activation function $f$."
    ]},
    { title: "5.2 MLP with the BP algorithm", points: [
      "MLP (multi-layer perceptron) is the most popular artificial neural network. Discriminant: $g_k(x) \\equiv y_k = f\\left(\\sum_j w_{jk}\\, f\\left(\\sum_i w_{ij} x_i + w_{j0}\\right) + w_{k0}\\right)$ with $f$ the activation function, e.g. sigmoid $f(\\alpha) = 1/(1 + e^{-\\alpha})$.",
      "Kolmogorov theorem: any continuous function $g(x)$ on the unit hypercube $I^n$ ($I = [0,1]$, $n \\ge 2$) can be written $g(x) = \\sum_{j=1}^{2n+1} \\Xi_j\\left(\\sum_i \\Psi_{ij}(x_i)\\right)$ for properly chosen functions $\\Xi_j$ and $\\Psi_{ij}$.",
      "Representation power (universal approximation): an MLP can implement any continuous function from input to output given a sufficient number of hidden units, a proper activation function and weights (Duda, Hart & Stork).",
      "Making an MLP needs: the structure (number of layers and nodes per layer; input = feature vectors; output = real values or vectors), coding according to the task, an activation function (sigmoid), and a training algorithm (gradient descent). Framework: model $g(x)$; data $(x_j, y_j)$; objective $E = \\frac{1}{2} \\sum_j (g(x_j) - y_j)^2$; algorithm $w(k+1) = w(k) - \\rho_k \\nabla E$. The difficulty is computing $\\partial E / \\partial w$ for all layers.",
      "Back-propagation (BP) of the error: LeCun 1986; Rumelhart, Hinton and Williams 1986; Parker 1985. Uses the chain rule for derivatives. Steps: forward (compute output from input, input nodes then hidden then output), compare (discrepancy between output and desired), backward (propagate the error back, output then hidden then input), adapt (adjust weights by the errors). It is gradient descent on the MSE.",
      "Pseudo-code for BP with sigmoid nodes: (1) initialise weights with small random values, $t = 0$; (2) apply a training sample $x \\in \\mathbb{R}^n$ with desired output $D = [d_1, \\dots, d_m]^\\top$; (3) forward calculation $y_l = f\\left(\\sum_k w_{kl}\\, f\\left(\\sum_j w_{jk}\\, f\\left(\\sum_i w_{ij} x_i\\right)\\right)\\right)$; (4) adjust weights layer by layer from the output layer: $w_{ij}^l(t+1) = w_{ij}^l(t) - \\eta \\delta_j^l x_i^{l-1}$, where for the output layer $\\delta_j = -y_j(1 - y_j)(d_j - y_j)$ and for hidden layers $\\delta_j^l = x_j^l (1 - x_j^l) \\sum_k \\delta_k^{l+1} w_{jk}^{l+1}(t)$; (5) loop with another sample until the stop criterion. Sigmoid derivative $f'(\\alpha) = f(\\alpha)(1 - f(\\alpha))$."
    ]},
    { title: "5.2b What tasks can MLP do", points: [
      "MLP is a general nonlinear learning machine usable for classification, regression and generation. Structure: a 3-layer MLP (one hidden layer) can form any convex decision region; a 4-layer MLP (two hidden layers) can form any connected or disconnected decision regions.",
      "Classification: two classes with output 0 vs 1; multi-class with multi-dimensional output and one-hot (1-of-C) coding, e.g. $[1,0,0]$, $[0,1,0]$, $[0,0,1]$, with softmax output $\\hat{y}_j = e^{w_j \\cdot O_h} / \\sum_k e^{w_k \\cdot O_h}$.",
      "Likelihood on $x_i$: $L(W) = P(y_i \\mid x_i; W) = e^{f_{y_i}} / \\sum_k e^{f_k}$, $y_i$ the correct class; cross-entropy loss $E_i = -\\log P(y_i \\mid x_i; W) = -f_{y_i} + \\log \\sum_k e^{f_k}$.",
      "Other activation functions: sigmoid, tanh, ReLU (rectified linear unit), softmax at the output."
    ]},
    { title: "5.3 MLP as a neural network", points: [
      "Biological neuron: cell body, dendrites, axon, synapses. Mathematical model: the TLU (threshold logic unit) neuron of McCulloch and Pitts (1943). From M-P model to perceptron: learnable connections (Hebb and others) and feedback correction (Wiener and others); Rosenblatt 1957 (nerve nets).",
      "General structure of ANNs in the 1980s: a large number of simple computing units (nodes) connected as a network to perform a function, with parameters (connection weights) learnable from data by a learning algorithm. Three key aspects: the connection structure, the activation function of neurons, the learning algorithm.",
      "ANN families of the 1980s: feedback NN (Hopfield net 1982, RBM/Hinton 1983), competitive learning NN (Self-Organizing Map, Kohonen 1982–84), feedforward NN with BP (MLP, a.k.a. fully-connected network FCN; Rumelhart, Hinton and Williams 1986; LeCun 1986; Parker 1985).",
      "Related statistical methods (Duda et al.): projection pursuit $z = \\sum_j w_j f_j(v_j^\\top x + u_{j0}) + w_0$, generalized additive models $z = f\\left(\\sum_i f_i(x_i) + w_0\\right)$, and multivariate adaptive regression splines (MARS); MLP is the neural analogue $g_k(x) = f\\left(\\sum_j w_{jk}\\, f\\left(\\sum_i w_{ij} x_i + w_{j0}\\right) + w_{k0}\\right)$."
    ]},
    { title: "5.4 Application examples", points: [
      "Besides classification, MLPs do nonlinear regression/function estimation, time series prediction, and the autoencoder for data compression/representation ($\\hat{x} = f(h(x)) \\approx x$).",
      "ALVINN: MLP for autonomous driving and navigation in the 1990s.",
      "Qian and Sejnowski (J. Mol. Biol. 1988): MLP to predict the secondary structure of globular proteins.",
      "Khan et al. (Nature Medicine 2001) and Gruvberger et al. (Cancer Res 2001): ANN for cancer classification with gene expression data: 4 classes, one output per class, a set of NN models then voting, PCA for feature extraction."
    ]},
    { title: "5.5 MLP structure design and algorithm tuning", points: [
      "Although an MLP can represent any continuous function, building a good one requires balancing capacity and generalization: under-fitting (cannot fit the training data) versus over-fitting (fits training data but fails on new data).",
      "Learning curves and validation set: test error does not always decrease with training error; use a validation set to spot overfitting during training; training error itself may not decrease monotonically.",
      "Common BP problems: slow convergence, oscillating learning curve, overfitting. Possible reasons: improper structure or activation function, insufficient or improper training samples, improper initial values or learning rates, improper pre-processing, need for a better training strategy, poor problem setting, or bad luck.",
      "Training protocols: stochastic training (SGD: samples chosen randomly, weights updated with each sample), batch training (all samples presented before learning, one epoch), mini-batch training (a group of samples per update), on-line training (each sample presented once only), learning with queries (network output selects new training samples; later called active learning).",
      "Practical techniques: activation function (sigmoid, tanh, ReLU); feature scaling/standardization/normalization; target values such as 0.1 vs 0.9 instead of 0 vs 1; proper-range uniform initialization; augmented pseudo samples (noisy, invariant 'manufactured', balancing); number of hidden units/layers matched to problem complexity (rule of thumb about $n/10$ weights per sample), pruning and regularization; optimal learning rate $\\eta_{\\text{opt}} = \\left(\\dfrac{\\partial^2 J}{\\partial w^2}\\right)^{-1}$ per weight for a quadratic objective; momentum $w(t+1) = w(t) + (1 - \\alpha)\\Delta w_{\\text{bp}}(t) + \\alpha(w(t) - w(t-1))$; weight decay $w_{\\text{new}} = w_{\\text{old}}(1 - \\epsilon)$, equivalent to gradient descent with regularization $J_{\\text{reg}}(w) = J(w) + c \\cdot w^\\top w$, an $L_2$ penalty with $c$ proportional to $\\epsilon/\\eta$ (exact constant garbled in the slide text); stopping criteria (stop before overfitting or gradient vanishing, use a validation set); hints (augmented output units) and pretraining.",
      "Summary: MLP and the BP algorithm are the foundation of deep learning. Homework 3: derive the BP algorithm for an MLP with softmax and ReLU (advanced: derive the cross-entropy loss) and an MLP experiment on ICU survival prediction."
    ]}
  ],
  formulas: [
    ["MLP model", "$\\displaystyle g_k(x) = f\\left(\\sum_j w_{jk}\\, f\\left(\\sum_i w_{ij} x_i + w_{j0}\\right) + w_{k0}\\right)$"],
    ["Sigmoid", "$\\displaystyle f(\\alpha) = \\frac{1}{1 + e^{-\\alpha}},\\quad f'(\\alpha) = f(\\alpha)(1 - f(\\alpha))$"],
    ["Kolmogorov theorem", "$\\displaystyle g(x) = \\sum_{j=1}^{2n+1} \\Xi_j\\left(\\sum_{i=1}^{d} \\Psi_{ij}(x_i)\\right)$"],
    ["MLP objective", "$\\displaystyle E = \\frac{1}{2} \\sum_j (g(x_j) - y_j)^2$"],
    ["Gradient descent", "$w(k+1) = w(k) - \\rho_k \\nabla E$"],
    ["BP weight update", "$w_{ij}^l(t+1) = w_{ij}^l(t) - \\eta\\, \\delta_j^l x_i^{l-1}$"],
    ["BP delta, output layer", "$\\delta_j = -y_j(1 - y_j)(d_j - y_j)$"],
    ["BP delta, hidden layer", "$\\displaystyle \\delta_j^l = x_j^l (1 - x_j^l) \\sum_k \\delta_k^{l+1} w_{jk}^{l+1}$"],
    ["Softmax output", "$\\displaystyle \\hat{y}_j = \\frac{e^{w_j \\cdot O_h}}{\\sum_k e^{w_k \\cdot O_h}}$"],
    ["Cross-entropy for one sample", "$\\displaystyle E_i = -\\log P(y_i \\mid x_i; W) = -f_{y_i} + \\log \\sum_k e^{f_k}$"],
    ["Optimal learning rate (quadratic J)", "$\\displaystyle \\eta_{\\text{opt}} = \\left(\\frac{\\partial^2 J}{\\partial w^2}\\right)^{-1}$"],
    ["Momentum", "$w(t+1) = w(t) + (1 - \\alpha)\\Delta w_{\\text{bp}}(t) + \\alpha(w(t) - w(t-1))$"],
    ["Weight decay", "$w_{\\text{new}} = w_{\\text{old}}(1 - \\epsilon)$"]
  ],
  terms: [
    ["McCulloch-Pitts neuron (1943)", "Threshold logic unit; neurons as units of logic calculation."],
    ["Perceptron controversy", "Rosenblatt's 1958 claims and Minsky and Papert's 1969 critique, leading to the AI winter for connectionism."],
    ["GOFAI / symbolism", "Good old-fashioned AI based on symbols, logic and search; expert systems like MYCIN."],
    ["Cybernetics", "Wiener 1948: control and communication in animal and machine; feedback and information."],
    ["Connectionism", "School modelling intelligence with networks of simple neuron-like units."],
    ["MLP", "Multi-layer perceptron / fully-connected feedforward network with differentiable activations."],
    ["Back-propagation (BP)", "Chain-rule gradient descent that propagates output error back through layers."],
    ["Universal approximation", "An MLP with enough hidden units can implement any continuous function."],
    ["One-hot (1-of-C) coding", "Target vector with a single 1 for the correct class."],
    ["Softmax and cross-entropy", "Normalised exponential output and its negative log-likelihood loss."],
    ["ReLU", "Rectified linear unit activation."],
    ["Under-fitting / over-fitting", "Cannot fit training data / fits training data but fails on new data."],
    ["Validation set", "Held-out data to detect overfitting and decide stopping."],
    ["SGD, batch, mini-batch, on-line", "Protocols for how many samples are used per weight update."],
    ["Momentum", "Adds a fraction of the previous weight change to speed and smooth training."],
    ["Weight decay", "Shrinks weights each step, equivalent to $L_2$ regularization."],
    ["Self-Organizing Map / Hopfield net", "Competitive-learning and feedback NNs of the 1980s."],
    ["Autoencoder", "MLP trained to reproduce its input, for compression/representation."]
  ],
  takeaways: [
    "Replacing the hard sign by a differentiable activation made multi-layer training possible via BP; MLP plus BP is the foundation of deep learning.",
    "MLPs can represent any continuous function, so the real issue is capacity versus generalization: use validation sets, regularization and sound training practices."
  ]
};
