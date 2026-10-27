// Lecture 10 summary — Probability Density Estimation
ML.summaries[10] = {
  overview: "Bayesian decision is optimal only if the densities are known, but in practice we only have training data. This lecture covers how to estimate densities from samples: parametric estimation by maximum likelihood and by Bayesian estimation (with the Gaussian example, iterative Bayesian learning and Bayesian inference), and non-parametric estimation by histograms, the $k$-nearest-neighbor method and the Parzen-window (kernel density estimation) method.",
  sections: [
    { title: "10.1 Introduction", points: [
      "Recall: Bayesian decision is optimal if we know the density ('once we know the density we know everything'), but we don't; we only have training data. So we must estimate density functions from data.",
      "Parametric estimation: samples $\\mathcal{X}$ are i.i.d. from a density $p(x) = p(x \\mid \\theta)$ of known form in which only the parameters $\\theta$ are unknown; the task of estimating $p(x)$ becomes estimating $\\theta$. Two approaches: maximum likelihood estimation and Bayesian estimation.",
      "Non-parametric estimation: samples are i.i.d. from a density $p(x)$ of unknown form (no $p(x \\mid \\theta)$); estimate $p(x)$ directly from samples."
    ]},
    { title: "10.2 Maximum likelihood estimation", points: [
      "Setting: (1) samples $\\mathcal{X}_i$, $i = 1 \\dots c$, are i.i.d. from $p(x \\mid \\omega_i)$; (2) $p(x \\mid \\omega_i)$ has the form $p(x \\mid \\theta_i)$ with only $\\theta_i$ unknown; (3) $\\theta_i$ is an unknown deterministic vector; (4) samples contain information only about the parameters of their own class. Task: estimate $\\theta_i$ from the samples.",
      "Likelihood function $l(\\theta) = p(\\mathcal{X} \\mid \\theta) = p(x_1, \\dots, x_N \\mid \\theta) = \\prod_i p(x_i \\mid \\theta)$; log-likelihood $H(\\theta) = \\ln l(\\theta)$. ML estimate $\\hat{\\theta} = \\arg\\max H(\\theta)$.",
      "If the likelihood is continuous and differentiable, $\\hat{\\theta}$ solves $\\nabla_\\theta H(\\theta) = 0$, where $\\nabla_\\theta = [\\partial/\\partial\\theta_1, \\dots, \\partial/\\partial\\theta_s]^\\top$.",
      "For a Gaussian, the ML estimates are the sample mean $\\hat{\\mu} = \\hat{\\theta}_1 = \\frac{1}{N}\\sum x_k$ and $\\hat{\\sigma}^2 = \\hat{\\theta}_2 = \\frac{1}{N}\\sum (x_k - \\hat{\\mu})^2$. However $\\hat{\\sigma}^2$ with $1/N$ is biased; the unbiased estimator is $\\hat{\\sigma}^2 = \\frac{1}{N-1}\\sum (x_k - \\hat{\\mu})^2$."
    ]},
    { title: "10.3 Bayesian estimation", points: [
      "Setting differs from ML in point (3): the parameters $\\theta_i$ are random vectors with a prior density $p(\\theta_i)$, rather than unknown deterministic vectors.",
      "Principle: minimal risk estimation. Loss $\\lambda(\\hat{\\theta}, \\theta)$, e.g. squared error $(\\theta - \\hat{\\theta})^2$. Expected risk $R = \\iint \\lambda(\\hat{\\theta}, \\theta)p(x, \\theta)\\,d\\theta\\,dx = \\int R(\\hat{\\theta} \\mid x)p(x)\\,dx$ with conditional risk $R(\\hat{\\theta} \\mid x) = \\int_\\Theta \\lambda(\\hat{\\theta}, \\theta)p(\\theta \\mid x)\\,d\\theta$; given a training set, $R(\\hat{\\theta} \\mid \\mathcal{X}) = \\int_\\Theta \\lambda(\\hat{\\theta}, \\theta)p(\\theta \\mid \\mathcal{X})\\,d\\theta$. Bayesian estimate $\\hat{\\theta} = \\arg\\min R(\\hat{\\theta} \\mid \\mathcal{X})$.",
      "It can be proven that with squared loss the Bayesian estimate is the conditional expectation (posterior mean): $\\hat{\\theta} = E[\\theta \\mid x] = \\int \\theta\\, p(\\theta \\mid x)\\,d\\theta$, or $\\hat{\\theta} = E[\\theta \\mid \\mathcal{X}] = \\int_\\Theta \\theta\\, p(\\theta \\mid \\mathcal{X})\\,d\\theta$.",
      "Method: (1) set the prior $p(\\theta)$; (2) write the joint conditional density $p(\\mathcal{X} \\mid \\theta) = \\prod_i p(x_i \\mid \\theta)$; (3) compute the posterior $p(\\theta \\mid \\mathcal{X}) = p(\\mathcal{X} \\mid \\theta)p(\\theta) / \\int_\\Theta p(\\mathcal{X} \\mid \\theta)p(\\theta)\\,d\\theta$ (analogous to computing $P(\\omega_i \\mid x)$ from the likelihood and prior); (4) compute the expectation $\\hat{\\theta} = \\int \\theta\\, p(\\theta \\mid \\mathcal{X})\\,d\\theta$.",
      "Relation to ML: ML maximises the likelihood $l(\\theta) = p(\\mathcal{X} \\mid \\theta)$; the posterior is $p(\\theta \\mid \\mathcal{X}) = p(\\mathcal{X} \\mid \\theta)p(\\theta) / \\int p(\\mathcal{X} \\mid \\theta)p(\\theta)\\,d\\theta$, and MAP estimation maximises the posterior (the slide also notes the Bayesian estimate as the posterior mean $\\hat{\\theta} = \\int \\theta\\, p(\\theta \\mid \\mathcal{X})\\,d\\theta$).",
      "Step-wise (iterative) Bayesian estimation: $p(\\mathcal{X}^N \\mid \\theta) = p(x_N \\mid \\theta)p(\\mathcal{X}^{N-1} \\mid \\theta)$, so when a new sample arrives $p(\\theta \\mid \\mathcal{X}^N) = p(x_N \\mid \\theta)p(\\theta \\mid \\mathcal{X}^{N-1}) / \\int p(x_N \\mid \\theta)p(\\theta \\mid \\mathcal{X}^{N-1})\\,d\\theta$ with $p(\\theta \\mid \\mathcal{X}^0) = p(\\theta)$. The iterative process of 'Bayesian learning': $p(\\theta) \\to p(\\theta \\mid x_1) \\to p(\\theta \\mid x_1, x_2) \\to \\dots$",
      "Gaussian example (1D): data from $p(x \\mid \\mu) \\sim \\mathcal{N}(\\mu, \\sigma^2)$ with $\\mu$ unknown and $\\sigma^2$ known; prior $p(\\mu) \\sim \\mathcal{N}(\\mu_0, \\sigma_0^2)$. Bayesian estimate $\\hat{\\mu} = \\dfrac{N\\sigma_0^2}{N\\sigma_0^2 + \\sigma^2} m_N + \\dfrac{\\sigma^2}{N\\sigma_0^2 + \\sigma^2} \\mu_0$, with $m_N = \\frac{1}{N}\\sum x_i$. Intuition (integrating data with knowledge): when data evidence is strong, data dominate; when prior knowledge is strong, the data are largely ignored.",
      "Estimating the density of $x$ directly: $p(x \\mid \\mathcal{X}) = \\int p(x \\mid \\theta)p(\\theta \\mid \\mathcal{X})\\,d\\theta$. For the 1D Gaussian case $p(x \\mid \\mathcal{X}) \\sim \\mathcal{N}(\\mu_N, \\sigma^2 + \\sigma_N^2)$ with $\\mu_N = \\dfrac{N\\sigma_0^2}{N\\sigma_0^2 + \\sigma^2} m_N + \\dfrac{\\sigma^2}{N\\sigma_0^2 + \\sigma^2} \\mu_0$ and $\\sigma_N^2 = \\dfrac{\\sigma_0^2 \\sigma^2}{N\\sigma_0^2 + \\sigma^2}$; note the increase of variance ($\\sigma^2 + \\sigma_N^2$) due to the estimation of $\\mu$.",
      "Why estimate density? To make decisions: $p(x \\mid \\omega_i) = \\int p(x \\mid \\theta_i)p(\\theta_i \\mid \\mathcal{X}_i)\\,d\\theta$, $P(\\omega_i \\mid x) = p(x \\mid \\omega_i)P(\\omega_i) / \\sum_j p(x \\mid \\omega_j)P(\\omega_j)$. The cycle: model + prior + data then model estimation then decision; more data refine it: Bayesian learning / Bayesian inference.",
      "Bayesian inference view of learning: $P(\\text{hypothesis} \\mid \\text{data}) = P(\\text{data} \\mid \\text{hypothesis})P(\\text{hypothesis}) / \\sum_h P(h)P(\\text{data} \\mid h)$. (The lecture illustrated it with the search for Malaysia Airlines flight MH370, lost 8 March 2014.) Machine learning from the probabilistic view = inference of hypotheses from data: Bayesian learning estimates the posteriors of all hypotheses given the data (MAP); maximum likelihood finds the hypothesis that best explains the data (ML)."
    ]},
    { title: "10.4 Non-parametric estimation", points: [
      "Parametric estimation depends on the model. To check whether data are normal: histograms, boxplots, QQ-plots, and statistical tests ($\\chi^2$ goodness-of-fit, Kolmogorov-Smirnov, Lilliefors, Shapiro-Wilk). To make data normal use transformations (log, Box-Cox). If there is no good model, forget the model and do non-parametric estimation.",
      "10.4.1 Histograms: the simplest non-parametric estimate and a graphical representation of density. (1) Divide each dimension of $x \\in E^d$ into $k$ intervals (bins), forming $k^d$ cubes; (2) count the samples $q_i$ falling in cube $i$; (3) estimate the density of the cube as $q_i/(NV)$, $N$ total samples and $V$ the cube volume.",
      "Why it works: the probability that $x$ falls in region $\\mathcal{R}$ is $P_\\mathcal{R} = \\int_\\mathcal{R} p(x)\\,dx \\approx p(x)V$ for small $\\mathcal{R}$ (volume $V$) if $p$ is continuous. The probability that $k$ of $N$ samples fall in $\\mathcal{R}$ is binomial $P_k = C(N,k) P_\\mathcal{R}^k (1 - P_\\mathcal{R})^{N-k}$; $E[k] = N \\cdot P_\\mathcal{R}$; so $\\hat{P}_\\mathcal{R} = k/N$ and $\\hat{p}(x) = k/(NV)$ if $\\mathcal{R}$ is very small.",
      "How small is 'small'? Theory: with unlimited samples take a sequence of regions $\\mathcal{R}_1, \\mathcal{R}_2, \\dots$ containing $x$, with volume $V_n$ and $k_n$ samples; $p_n(x) = (k_n/N)/V_n$. For $p_n(x)$ to converge to $p(x)$ three conditions are required: (1) $\\lim V_n = 0$, (2) $\\lim k_n = \\infty$, (3) $\\lim k_n/N = 0$. Two ways to satisfy them: specify the volume $V_n$ (Parzen-window method) or enclose $k_n$ samples ($k_n$-nearest-neighbor method).",
      "10.4.2 $k_n$-nearest neighbor method: $p_n(x) = (k_n/N)/V_n$ where $V_n$ is the volume of the smallest region around $x$ containing $k_n$ samples. Conditions $\\lim k_n = \\infty$ and $\\lim k_n/n = 0$ are necessary and sufficient for $p_n(x)$ to converge to $p(x)$ in probability at all points where $p$ is continuous. A typical choice: $k_n = \\sqrt{N}$.",
      "10.4.3 Parzen-window method (Parzen-Rosenblatt window, kernel density estimation KDE): use a kernel $k(x, x_i)$ to control the small region; estimate $\\hat{p}(x) = \\frac{1}{N}\\sum_{i=1}^{N} k(x, x_i)$, where $k(x, x_i)$ measures the contribution of sample $x_i$ to $p(x)$.",
      "With $\\mathcal{R}_n$ a $d$-dimensional hypercube of edge $h_n$ ($V_n = h_n^d$) and the window function $\\varphi(u) = 1$ if $|u_j| \\le 1/2$ ($j = 1 \\dots d$) and 0 otherwise, the number of samples in the cube centred at $x$ is $k_n = \\sum \\varphi((x - x_i)/h_n)$, and $p_n(x) = \\frac{1}{N}\\sum \\frac{1}{V_n} \\varphi((x - x_i)/h_n)$. Other windows are allowed if $\\varphi(u) \\ge 0$ and $\\int \\varphi(u)\\,du = 1$ (it is a density), $\\sup \\varphi(u) < \\infty$ (bounded) and $\\lim_{\\lVert u \\rVert \\to \\infty} \\varphi(u)\\prod u_i = 0$ (shrinks quickly to zero). For a density continuous at $x$, convergence further needs $\\lim V_n = 0$ and $\\lim N V_n = \\infty$.",
      "Popular kernels: hypercube $k(x, x_i) = 1/h^d$ if $|x_j - x_{ij}| \\le h/2$ for all $j$, else 0; Gaussian $k(x, x_i) = \\dfrac{1}{\\sqrt{2\\pi}\\,\\rho} \\exp\\left(-\\dfrac{(x-x_i)^2}{2\\rho^2}\\right)$ (in $d$ dimensions $(2\\pi)^{-d/2}\\rho^{-d}|Q|^{-1/2} \\exp\\left(-\\frac{1}{2}(x-x_i)^\\top Q^{-1} (x-x_i)/\\rho^2\\right)$); hypersphere $k(x, x_i) = V^{-1}$ if $\\lVert x - x_i \\rVert \\le \\rho$, else 0.",
      "Choice of window size: large for small sample sizes, small for large sample sizes, e.g. $\\rho = N^{-\\eta/d}$, $\\eta \\in (0, 1)$."
    ]}
  ],
  formulas: [
    ["Likelihood", "$\\displaystyle l(\\theta) = p(\\mathcal{X} \\mid \\theta) = \\prod_i p(x_i \\mid \\theta),\\quad H(\\theta) = \\ln l(\\theta)$"],
    ["ML estimate", "$\\hat{\\theta} = \\arg\\max H(\\theta),\\quad \\nabla_\\theta H(\\theta) = 0$"],
    ["Gaussian ML mean/variance", "$\\displaystyle \\hat{\\mu} = \\frac{1}{N}\\sum x_k,\\quad \\hat{\\sigma}^2 = \\frac{1}{N}\\sum (x_k - \\hat{\\mu})^2$"],
    ["Unbiased variance", "$\\displaystyle \\hat{\\sigma}^2 = \\frac{1}{N-1}\\sum (x_k - \\hat{\\mu})^2$"],
    ["Bayesian estimate (squared loss)", "$\\displaystyle \\hat{\\theta} = E[\\theta \\mid \\mathcal{X}] = \\int \\theta\\, p(\\theta \\mid \\mathcal{X})\\,d\\theta$"],
    ["Posterior of parameter", "$\\displaystyle p(\\theta \\mid \\mathcal{X}) = \\frac{p(\\mathcal{X} \\mid \\theta)p(\\theta)}{\\int p(\\mathcal{X} \\mid \\theta)p(\\theta)\\,d\\theta}$"],
    ["Iterative Bayesian update", "$\\displaystyle p(\\theta \\mid \\mathcal{X}^N) = \\frac{p(x_N \\mid \\theta)p(\\theta \\mid \\mathcal{X}^{N-1})}{\\int p(x_N \\mid \\theta)p(\\theta \\mid \\mathcal{X}^{N-1})\\,d\\theta}$"],
    ["Gaussian posterior mean", "$\\displaystyle \\mu_N = \\frac{N\\sigma_0^2}{N\\sigma_0^2 + \\sigma^2} m_N + \\frac{\\sigma^2}{N\\sigma_0^2 + \\sigma^2} \\mu_0$"],
    ["Gaussian posterior variance", "$\\displaystyle \\sigma_N^2 = \\frac{\\sigma_0^2 \\sigma^2}{N\\sigma_0^2 + \\sigma^2}$"],
    ["Predictive density", "$\\displaystyle p(x \\mid \\mathcal{X}) = \\int p(x \\mid \\theta)p(\\theta \\mid \\mathcal{X})\\,d\\theta \\sim \\mathcal{N}(\\mu_N, \\sigma^2 + \\sigma_N^2)$"],
    ["Histogram / small-region estimate", "$\\displaystyle \\hat{p}(x) = \\frac{k}{NV}$"],
    ["Binomial law", "$P_k = C(N,k) P_\\mathcal{R}^k (1 - P_\\mathcal{R})^{N-k},\\quad E[k] = N \\cdot P_\\mathcal{R}$"],
    ["Convergence conditions", "$V_n \\to 0,\\quad k_n \\to \\infty,\\quad k_n/N \\to 0$"],
    ["$k_n$-NN density", "$\\displaystyle p_n(x) = \\frac{k_n/N}{V_n},\\quad \\text{typical } k_n = \\sqrt{N}$"],
    ["Parzen window estimate", "$\\displaystyle p_n(x) = \\frac{1}{N}\\sum_i \\frac{1}{V_n} \\varphi\\left(\\frac{x - x_i}{h_n}\\right),\\quad V_n = h_n^d$"],
    ["Kernel density estimate", "$\\displaystyle \\hat{p}(x) = \\frac{1}{N}\\sum_i k(x, x_i)$"]
  ],
  terms: [
    ["Parametric estimation", "Density form known, estimate its parameters $\\theta$."],
    ["Non-parametric estimation", "No assumed density form; estimate $p(x)$ directly from samples."],
    ["Maximum likelihood estimation", "Choose $\\theta$ maximising the probability of the observed data; $\\theta$ is deterministic."],
    ["Log-likelihood", "$H(\\theta) = \\ln l(\\theta)$, easier to maximise."],
    ["Bayesian estimation", "Treat $\\theta$ as random with a prior; estimate from the posterior (posterior mean under squared loss)."],
    ["Prior / posterior of $\\theta$", "$p(\\theta)$ before data, $p(\\theta \\mid \\mathcal{X})$ after."],
    ["MAP estimation", "Maximum a posteriori estimate of $\\theta$."],
    ["Bayesian learning / inference", "Iteratively updating the posterior as data arrive."],
    ["Conjugate-style Gaussian update", "Posterior mean is a weighted average of the sample mean and the prior mean."],
    ["Histogram", "Bin counts divided by $N \\cdot V$."],
    ["$k_n$-nearest neighbor density estimate", "Fix the sample count $k_n$, let the volume vary."],
    ["Parzen window / KDE", "Fix the window volume, count samples via a kernel."],
    ["Window width $h$ (or $\\rho$)", "Smoothing parameter: large for few samples, small for many."],
    ["Biased estimator", "$\\hat{\\sigma}^2$ with $1/N$ underestimates variance; use $1/(N-1)$."],
    ["Box-Cox / log transform", "Transformations to make data closer to normal."]
  ],
  takeaways: [
    "Bayesian decision needs the densities, so the real task is density estimation: with a known model form use ML ($\\theta$ deterministic) or Bayesian estimation ($\\theta$ random with a prior); with no good model use non-parametric methods.",
    "Bayesian estimation integrates data with prior knowledge: strong data dominate, strong priors dominate when data are scarce; more data refine the posterior.",
    "Non-parametric estimates need the region volume to shrink while the number of samples in it grows ($V_n \\to 0$, $k_n \\to \\infty$, $k_n/N \\to 0$): fix $V$ for Parzen windows, fix $k$ for $k_n$-NN."
  ]
};
