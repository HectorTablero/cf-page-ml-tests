// Lecture registry. index.html loads only this file; it then loads
// questions/chNN.js and summaries/chNN.js for every lecture listed here.
// To add a lecture: add an entry below and create those two files.
window.ML = {
  lectures: [
    { ch: 1, title: "Introduction", date: "2026-09-14" },
    { ch: 2, title: "Pattern Classifiers and Their Assessment", date: "2026-09-14" },
    { ch: 3, title: "Linear Learning Machines", date: "2026-09-15" },
    { ch: 4, title: "Nonlinear and Nearest-Neighbor Classifiers", date: "2026-09-28" },
    { ch: 5, title: "Classical Artificial Neural Networks", date: "2026-09-28" },
    { ch: 6, title: "Support Vector Machines and Statistical Learning Theory", date: "2026-09-29" },
    { ch: 7, title: "Feature Selection and Extraction", date: "2026-10-12" },
    { ch: 8, title: "Decision Trees, Random Forests and Ensembles", date: "2026-10-12" },
    { ch: 9, title: "Bayesian Classifiers", date: "2026-10-13" },
    { ch: 10, title: "Probability Density Estimation", date: "2026-10-13" },
    { ch: 11, title: "Hidden Markov Models and Graphical Models", date: "2026-10-26" },
    { ch: 12, title: "Manifold Learning", date: "2026-10-27" },
    { ch: 13, title: "Mixture Models and the EM Algorithm", date: "2026-10-27" },
    { ch: 14, title: "Clustering: Unsupervised Pattern Recognition", date: "2026-11-09" },
    { ch: 15, title: "Classical Unsupervised Neural Networks", date: "2026-11-09" },
    { ch: 16, title: "Starting of Deep Neural Networks", date: "2026-11-10" },
    { ch: 17, title: "Convolutional Neural Networks", date: "2026-11-10" },
    { ch: 18, title: "RNN & LSTM", date: "2026-11-23" },
    { ch: 19, title: "Language Models, Transformers & GPTs", date: "2026-11-24" },
    { ch: 20, title: "Reinforcement Learning", date: "2026-12-07" },
    { ch: 21, title: "Generative Models: VAE, GAN and Diffusion", date: "2026-12-07" },
    { ch: 22, title: "Vision and Multi-modal Models", date: "2026-12-08" }
  ],
  // Filled by the lecture files:
  //   ML.questions[N] = { easy: [...], medium: [...], hard: [...] }
  //   ML.summaries[N] = { overview, sections, formulas, terms, takeaways }
  // Question: { q: "text", o: ["*correct option", "wrong option", ...], m: 1 }
  //   - Prefix correct options with "*". Options are shuffled for every exam, except True/False.
  //   - Two or more "*" options make a "select all that apply" question.
  //   - m: 1 shows "select all that apply" even when only one option is correct.
  //   - x: "adv" (needs a grey mountain slide), x: "math" (calculator work, derivations, long formulas)
  //     or x: "off" (names, dates, benchmark figures, anecdotes) marks a question that "Exclude advanced content" leaves out. No x means exam content.
  //   - IDs such as C3-H07 come from list position, so append new questions at the end.
  questions: {},
  summaries: {}
};
