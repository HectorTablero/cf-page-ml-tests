// Lecture 1 summary — Introduction
ML.summaries[1] = {
  overview: "Introduces the course and the idea of data-based machine learning: what a learning machine is, the four tasks machines are asked to learn (recognition/prediction, discovery, decision making, generation), the two basic modes (supervised and unsupervised learning) plus reinforcement learning, and a historical map of the many lineages of ML methods that the syllabus will cover.",
  sections: [
    { title: "1.0 Course logistics", points: [
      "Course 80250993-200 Machine Learning, Fall 2026, instructor Xuegong Zhang (Dept. of Automation, Tsinghua); working language in class is English (it is an EMI course, not an English course); homework and exams may be answered in Chinese or English.",
      "Assessment: about 40% homework, 15% classroom performance, 5% mid-term test (closed-book), 40% final exam (closed-book, one cheatsheet allowed). Classroom performance comes from RainClassroom questions / random roll-call (scored by participation, not accuracy); 1 point is lost for each lecture missed.",
      "AAL (AI-Assisted Learning): students choose at the start, by signing the ICF (Informed Consent Form), whether to take part. If yes, use AI following each assignment's guidelines; if no, do not use AI in any form in homework. Free AI tools are good enough.",
      "AI warning: always apply critical thinking to AI output (hallucinations, biases, missed points); all mistakes made by AI count as your mistakes. Directly handing assignments to AI is prohibited and counts as misconduct; designing good prompts is a skill to practise.",
      "Honor code: peer discussion is welcome but homework must be done independently (with your AI partner); required data must be submitted and accurate; plagiarism and other misconduct get negative scores.",
      "Homework: PDF or zip submitted to WebLearning with everything needed to reproduce. Recurring task each week: a half-A4-page summary of key points plus a personal takeaway, which must NOT be summarised by AI (full score if done, zero if AI used). Weekly assignment types: (1) math principles and derivations, (2) computing experiments on real data, (3) comparative analysis of experiments, (4) extended studies. 'Advanced Requirements' can earn about 10% extra.",
      "Late penalty: unauthorised late submission loses 10% of the score per delayed day (e.g. 80 points earned, 3 days late: $80 \\times (1 - 0.1 \\times 3) = 56$; 7 days late: 24). Get written permission in advance from a TA for valid delays.",
      "Prerequisites: calculus, linear algebra, probability and statistics, basic programming (Python, C/C++, R or Matlab). Slide tags: R extra reading, W Wikipedia/AI study, H homework point, D in-class discussion, A advanced self-study."
    ]},
    { title: "1.1 What is machine learning?", points: [
      "Learning (Wikipedia): the process of acquiring new, or modifying existing, knowledge, behaviors, skills, values or preferences. Machines can learn from knowledge (knowledge-based learning) or from data (data-based learning); this course concerns data-based machine learning.",
      "A learning machine in the mathematical sense: output $y = f(x)$, where the input $x$ is a set of numerical or nominal variables, vectors or matrices (often called features) and the output is a label, value, choice, decision or prediction.",
      "$f$ can be a closed-form function, a decision rule, or a black-box function (e.g. a deep neural network). Learning is the process of fitting $f$ from data via a learning algorithm: either a closed-form solution or iterative updates.",
      "Data may be known (with known expected output) or unknown (without known output).",
      "Relations among AI, pattern recognition (PR), ML, deep learning (DL) and LLMs were shown as nested/overlapping fields inside AI and automated systems; the lecture asked students to discuss the relation of ML and AI."
    ]},
    { title: "1.2 What tasks are machines supposed to learn?", points: [
      "Four tasks for learning machines/AI: recognition/prediction (e.g. face recognition), discovery (e.g. clustering), decision making (e.g. gaming), generation (e.g. chatbots, AIGC).",
      "Typical scenario: a system of unknown mechanism maps observed features $x$ to an attribute of interest $y$; the learning machine learns $\\hat{y} = f(x)$ from data and outputs a prediction or guess.",
      "Two basic ML tasks: supervised learning (training with known data $D$, output known) and unsupervised learning (only data with unknown output). Student homework examples from the previous PR course were shown for both.",
      "Another task, taking actions, is reinforcement learning: a machine makes a series of moves from an initial state to a final result and learns from rewards/penalties by playing example games.",
      "Generation: given observed instances from a system, the machine is trained to produce new instances. Example: machines learn to 'fake' patient statements, synthetic electronic medical records (EMR) of lung cancer and pneumonia patients generated from real EMR (Guan et al., IEEE BIBM 2018); also fake videos."
    ]},
    { title: "1.3 Syllabus and the lineages of ML", points: [
      "There are many ML methods: regression, neural nets (CNN, RNN, LSTM), SVM, manifold learning (t-SNE), random forest, EM, Bayesian inference, graphical models, HMM, Transformers, VAE, k-means and hierarchical clustering, and so on.",
      "They come from multiple evolutionary lineages. Neural line: M-P neuron model (1943), Hebb's rule (1949), Perceptron (1956), Hubel and Wiesel's visual-perception work (1958 to 1983), Neocognitron (1980), Hopfield net (1982), MLP with back-propagation (1986), LeNet (1990), AlexNet (2012).",
      "Probabilistic/other line: Bayes net (1985), RBM (1985), reinforcement learning (1911 to 1948, 1970s, 1990s, 2000s, 2010s).",
      "Language/generative line: NNLM (2003), semi-supervised learning in NLP (2005), deep AE and deep belief net (2006), word2vec (2013), seq2seq (2014), VAE and GAN (2014), attention (2015), diffusion (2015), Transformers (2017), ViT (2020), DDPM (2020), BERT/GPT/GPT-2/GPT-3, ChatGPT/GPT-4/DALL-E/Sora/GPT-4o, and 'World Model?'.",
      "Course aim: help learners build a systematic understanding of the basic principles and major methods of ML and gain basic skills to use or develop ML methods in various fields. Basic learners aim for basic but systematic understanding and hands-on experience; advanced learners aim for deep visionary understanding, critical thinking and the ability to design ML solutions.",
      "Course goals: basic concepts of ML, pattern recognition and AI; basic mathematical development of major ML methods; basic ideas of a broad range of methods; critical AI literacy in academic learning and research. It is meant to be a balanced course for everyone (equity rather than equality)."
    ]}
  ],
  formulas: [
    ["Learning machine", "$y = f(x)$  (output $y$ from input features $x$)"],
    ["Learning as fitting", "$f \\leftarrow \\text{learn}(\\text{data})$, by closed-form solution or iterative updates"],
    ["Prediction", "$\\hat{y} = f(x)$"],
    ["Late penalty", "$\\text{score} \\times (1 - 0.1 \\times \\text{days late})$"]
  ],
  terms: [
    ["Machine learning", "Letting machines acquire/modify knowledge or skills; in this course, learning from data."],
    ["Learning machine", "A function $y = f(x)$ (closed-form, rule-based or black-box) whose parameters are set by a learning algorithm."],
    ["Features", "The numerical or nominal variables/vectors/matrices that are the machine's input."],
    ["Supervised learning", "Learning from known data whose expected output is given."],
    ["Unsupervised learning", "Learning from data without known output (e.g. clustering)."],
    ["Reinforcement learning", "Learning a series of actions from rewards/penalties by playing example games."],
    ["Generation", "Learning to produce new instances similar to observed ones (chatbots, AIGC, synthetic EMR)."],
    ["Knowledge-based vs data-based learning", "Learning from encoded knowledge versus learning from data."],
    ["AAL", "AI-Assisted Learning, an opt-in policy under the ICF."],
    ["ICF", "Informed Consent Form signed to choose AAL participation."],
    ["EMI course", "English-Medium Instruction: English is the working language, but the course is not an English course."],
    ["Perceptron (1956)", "Early neural learning machine in the neural lineage."],
    ["Back-propagation MLP (1986)", "Multilayer perceptron trained by BP, a milestone of the neural lineage."],
    ["Transformer (2017)", "Attention-based architecture behind BERT, GPT and modern LLMs."]
  ],
  takeaways: [
    "Machine learning is about learning a mapping from data; the four tasks are recognition/prediction, discovery, decision making and generation.",
    "ML has many methods from several historical lineages; the course aims for a balanced, systematic understanding together with critical use of AI in learning."
  ]
};
