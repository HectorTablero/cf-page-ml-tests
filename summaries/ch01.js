// Lecture 1 summary — Introduction
ML.summaries[1] = {
  overview: "Introduces the idea of data-based machine learning: what a learning machine is, the four tasks machines are asked to learn (recognition/prediction, discovery, decision making, generation), the two basic modes (supervised and unsupervised learning) plus reinforcement learning, and a historical map of the many lineages of ML methods.",
  sections: [
    { title: "1.1 What is machine learning?", points: [
      "Learning (Wikipedia): the process of acquiring new, or modifying existing, knowledge, behaviors, skills, values or preferences. Machines can learn from knowledge (knowledge-based learning) or from data (data-based learning); machine learning in the current context means data-based machine learning.",
      "A learning machine in the mathematical sense: output $y = f(x)$, where the input $x$ is a set of numerical or nominal variables, vectors or matrices (often called features) and the output is a label, value, choice, decision or prediction.",
      "$f$ can be a closed-form function, a decision rule, or a black-box function (e.g. a deep neural network). Learning is the process of fitting $f$ from data via a learning algorithm: either a closed-form solution or iterative updates.",
      "Data may be known (with known expected output) or unknown (without known output).",
      "Relations among AI, pattern recognition (PR), ML, deep learning (DL) and LLMs were shown as nested/overlapping fields inside AI and automated systems."
    ]},
    { title: "1.2 What tasks are machines supposed to learn?", points: [
      "Four tasks for learning machines/AI: recognition/prediction (e.g. face recognition), discovery (e.g. clustering), decision making (e.g. gaming), generation (e.g. chatbots, AIGC).",
      "Typical scenario: a system of unknown mechanism maps observed features $x$ to an attribute of interest $y$; the learning machine learns $\\hat{y} = f(x)$ from data and outputs a prediction or guess.",
      "Two basic ML tasks: supervised learning (training with known data $D$, output known) and unsupervised learning (only data with unknown output).",
      "Another task, taking actions, is reinforcement learning: a machine makes a series of moves from an initial state to a final result and learns from rewards/penalties by playing example games.",
      "Generation: given observed instances from a system, the machine is trained to produce new instances. Example: machines learn to 'fake' patient statements, synthetic electronic medical records (EMR) of lung cancer and pneumonia patients generated from real EMR (Guan et al., IEEE BIBM 2018); also fake videos."
    ]},
    { title: "1.3 The lineages of ML methods", points: [
      "There are many ML methods: regression, neural nets (CNN, RNN, LSTM), SVM, manifold learning (t-SNE), random forest, EM, Bayesian inference, graphical models, HMM, Transformers, VAE, k-means and hierarchical clustering, and so on.",
      "They come from multiple evolutionary lineages. Neural line: M-P neuron model (1943), Hebb's rule (1949), Perceptron (1956), Hubel and Wiesel's visual-perception work (1958 to 1983), Neocognitron (1980), Hopfield net (1982), MLP with back-propagation (1986), LeNet (1990), AlexNet (2012).",
      "Probabilistic/other line: Bayes net (1985), RBM (1985), reinforcement learning (1911 to 1948, 1970s, 1990s, 2000s, 2010s).",
      "Language/generative line: NNLM (2003), semi-supervised learning in NLP (2005), deep AE and deep belief net (2006), word2vec (2013), seq2seq (2014), VAE and GAN (2014), attention (2015), diffusion (2015), Transformers (2017), ViT (2020), DDPM (2020), BERT/GPT/GPT-2/GPT-3, ChatGPT/GPT-4/DALL-E/Sora/GPT-4o, and 'World Model?'."
    ]}
  ],
  formulas: [
    ["Learning machine", "$y = f(x)$  (output $y$ from input features $x$)"],
    ["Learning as fitting", "$f \\leftarrow \\text{learn}(\\text{data})$, by closed-form solution or iterative updates"],
    ["Prediction", "$\\hat{y} = f(x)$"],
    ["Late penalty", "$\\text{score} \\times (1 - 0.1 \\times \\text{days late})$"]
  ],
  terms: [
    ["Machine learning", "Letting machines acquire/modify knowledge or skills; here, learning from data."],
    ["Learning machine", "A function $y = f(x)$ (closed-form, rule-based or black-box) whose parameters are set by a learning algorithm."],
    ["Features", "The numerical or nominal variables/vectors/matrices that are the machine's input."],
    ["Supervised learning", "Learning from known data whose expected output is given."],
    ["Unsupervised learning", "Learning from data without known output (e.g. clustering)."],
    ["Reinforcement learning", "Learning a series of actions from rewards/penalties by playing example games."],
    ["Generation", "Learning to produce new instances similar to observed ones (chatbots, AIGC, synthetic EMR)."],
    ["Knowledge-based vs data-based learning", "Learning from encoded knowledge versus learning from data."],
    ["Perceptron (1956)", "Early neural learning machine in the neural lineage."],
    ["Back-propagation MLP (1986)", "Multilayer perceptron trained by BP, a milestone of the neural lineage."],
    ["Transformer (2017)", "Attention-based architecture behind BERT, GPT and modern LLMs."]
  ],
  takeaways: [
    "Machine learning is about learning a mapping from data; the four tasks are recognition/prediction, discovery, decision making and generation.",
    "ML has many methods that come from several historical lineages: a neural line (from the M-P neuron to AlexNet), a probabilistic line (Bayes nets, RBMs, reinforcement learning) and a language/generative line (from NNLM to Transformers and GPTs)."
  ]
};
