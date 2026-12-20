// Lecture 1 — Introduction (format: see lectures.js)
ML.questions[1] = {
  easy: [
    { q: "In the current context of the course, “machine learning” mainly refers to which kind of learning?", o: ["*Data-based learning", "Knowledge-based learning from expert rules", "Hard-coded programming", "Symbolic logic reasoning"] },
    { q: "In a learning machine $y = f(x)$, the input $x$ is usually called the…", o: ["*features", "class labels", "hyper-parameters", "loss"] },
    { q: "Clustering is an example of which of the four tasks for learning machines?", o: ["*Discovery", "Recognition / prediction", "Decision making", "Generation"] },
    { q: "A chatbot that produces new text (AIGC) belongs to which task?", o: ["*Generation", "Discovery", "Recognition / prediction", "Decision making"] },
    { q: "In supervised learning, the machine is trained with…", o: ["*known samples, whose expected outputs are given", "only unknown samples without outputs", "only rewards received after a sequence of moves", "expert rules and no data"] },
    { q: "Which are among the four tasks for learning machines listed in the lecture?", o: ["*Recognition / prediction", "*Discovery", "*Decision making", "*Generation", "Compilation"] },
    { q: "Learning to play a game from example plays, with rewards or penalties on the final results, is called…", o: ["*Reinforcement learning", "Unsupervised clustering", "Linear regression", "Feature selection"] },
    { q: "Face recognition is an example of which task?", o: ["*Recognition / prediction", "Discovery", "Generation", "Decision making"] },
    { q: "True or false: supervised learning needs training samples whose outputs (labels or target values) are known.", o: ["*True", "False"] },
    { q: "True or false: machine learning is a subfield of deep learning.", o: ["True", "*False"] },
    { q: "True or false: clustering is a typical supervised learning task.", o: ["True", "*False"] }
  ],
  medium: [
    { q: "According to the lecture, which can serve as the function $f(\\cdot)$ of a learning machine?", o: ["*Closed-form functions", "*Decision rules", "*Black-box functions such as deep neural networks", "Only functions that have a closed-form inverse"] },
    { q: "Following the lecture's diagram of AI, ML, PR, DL and LLMs, which statement is correct?", m: 1, o: ["*Deep learning is part of machine learning", "AI is part of machine learning", "Deep learning contains machine learning as a sub-field", "Machine learning and AI do not overlap"] },
    { q: "How can the parameters of a learning machine be obtained from data?", o: ["*By a closed-form solution", "*By iterative updates", "They are always set by hand and never changed by data", "Only by exhaustive random search"] },
    { q: "In unsupervised learning, which data are used in the learning process?", o: ["*Only unknown samples, without known outputs", "Only known samples with labels", "Labeled samples plus rewards", "Only the test set"] },
    { q: "A machine trained on real electronic medical records that then writes realistic synthetic (“fake”) patient records illustrates which task?", o: ["*Generation", "Discovery", "Decision making", "Feature selection"] },
    { q: "Which pairing of task and example matches the lecture?", o: ["*Decision making — gaming", "Discovery — face recognition", "Generation — clustering", "Recognition — chatbot"] },
    { q: "Which statements describe the output $y$ of a learning machine in the lecture's view?", o: ["*It can be a class label, a value, a choice, a decision or a prediction", "*It is what the machine produces from the input $x$", "It must always be a single real number", "It must always be a probability"] },
    { q: "True or false: a learning machine can be a black box: the mapping $f$ does not need a closed-form expression.", o: ["*True", "False"] },
    { q: "True or false: in reinforcement learning, the learner is told the correct action for every state.", o: ["True", "*False"] },
    { q: "True or false: generating new images or text counts as a machine learning task, alongside prediction, discovery and decision making.", o: ["*True", "False"] }
  ],
  hard: [
    { q: "Which of these came first historically?", o: ["*The McCulloch–Pitts (M-P) neuron model", "Hebb's rule", "Rosenblatt's perceptron", "The Hopfield network"] },
    { q: "Which sequence is in correct chronological order?", o: ["*M-P neuron → Hebb's rule → Perceptron → MLP with back-propagation", "Perceptron → M-P neuron → Hebb's rule → MLP with back-propagation", "Hebb's rule → Perceptron → M-P neuron → MLP with back-propagation", "M-P neuron → Perceptron → MLP with back-propagation → Hebb's rule"] },
    { x: "off", q: "According to the course timeline, which of these appeared in 2014?", o: ["*VAE", "*GAN", "*seq2seq", "Transformers", "AlexNet"] },
    { x: "off", q: "Which of these appeared before the year 2000?", m: 1, o: ["*LeNet", "word2vec", "Deep autoencoder (deep AE)", "The attention mechanism"] },
    { q: "A shop groups its customers by purchase behavior without any labels, then uses past churn records to train a model that predicts whether a new customer will leave. Which tasks are involved?", o: ["*Discovery", "*Recognition / prediction", "Generation", "Decision making"] },
    { q: "What makes a system a “learning machine” in the sense of this course?", o: ["*Its function or parameters are built from data by a learning algorithm", "It contains a neural network", "It runs on a GPU", "It uses rules written by human experts"] },
    { x: "off", q: "Transformers (2017) and ViT (2020) built on which idea listed for 2015 in the course timeline?", o: ["*Attention", "Hebb's rule", "Back-propagation", "Bayes nets"] },
    { q: "True or false: if the parameters of a model are computed from data by a closed-form formula rather than by iteration, this does not count as learning.", o: ["True", "*False"] },
    { q: "True or false: the same samples can be used for supervised or unsupervised learning, depending on whether their labels are used.", o: ["*True", "False"] }
  ]
};
