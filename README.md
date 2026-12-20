# ML mock exams

A static study site for Tsinghua's Machine Learning course (80250993, Fall 2026). It has three tabs:

- **Mock exams**: pick one or more lectures, a difficulty and a number of questions, then sit a seeded multiple-choice exam. Each exam has a code, such as `3-H-10-48213`, that rebuilds the same exam. "Exclude advanced content" leaves out questions not expected in the final, and adds `-CORE` to the code. An unfinished exam is kept in the browser, so after a refresh or a later visit the main page offers to continue it with your answers so far.
- **Past results**: submitted exams are saved in the browser's `localStorage`. You can reopen any of them, and each comes with a note on the questions you missed, ready to paste into Claude.
- **Lecture summaries**: notes for each lecture, with a formulas box, key terms and take-home messages.

There is no build step. Open `index.html` in a browser or serve the folder with any static host. Formulas are rendered by MathJax from a CDN.

## Layout

```
index.html          the whole app (HTML, CSS, JS)
lectures.js         lecture registry and the data format, documented in its comments
questions/chNN.js   ML.questions[N] = { easy, medium, hard }
summaries/chNN.js   ML.summaries[N] = { overview, sections, formulas, terms, takeaways }
```

## Adding a lecture

1. Add `{ ch, title, date }` to `lectures.js`.
2. Create `questions/chNN.js` and `summaries/chNN.js`.
3. Append new questions at the end of a level: question IDs such as `C3-H07` come from their position in the list.

Tag a question `x: "adv"` if answering it needs a slide with the grey mountain background, `x: "math"` if it needs a calculator, a derivation or a long formula, or `x: "off"` if it only tests recall of names, dates, benchmark figures or anecdotes. "Exclude advanced content" leaves them all out.

In a question, prefix the correct options with `*`; two or more correct options make it a "select all that apply" question. Math goes between `$...$`. The files are JavaScript, so LaTeX backslashes must be doubled (`\\frac`), and a literal dollar sign must not appear in text.
