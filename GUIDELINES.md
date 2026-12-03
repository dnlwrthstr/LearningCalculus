# GUIDELINES.md

The specification every notebook in this repository follows. Read it before creating or editing a notebook.

The repository teaches calculus in three collections:

- `coursera/00_derivatives/` … `coursera/05_newtons_method/` — one notebook per video of Coursera's *Calculus for Machine Learning and Data Science*, one numbered folder per topic.
- `hypersklill/` — topic notebooks (sets and functions, limits, derivatives, integrals), one numbered folder per topic. The folder names keep their original spelling (`hypersklill`, `02_derivaties`).
- `my_learning/` — personal reference notes (derivative tables, differentiation rules, loss optimization); they keep a lighter structure.

The course's own labs and assignments (`coursera/C2_W*.ipynb` with their helper files and `data/`) are kept as delivered and do not follow this spec.

---

## Golden Rule

Every notebook should help the learner **understand**, **see** and **apply** the concept — every result is derived, computed, plotted or checked, not only stated.

---

## Teaching Style

### Tone

- Clear, structured, precise.
- Beginner-friendly but not simplistic.
- Practical: every derivative, limit or integral is worked by hand *and* checked in code.

### Explain concepts in layers

For each topic:

1. Intuition
2. Formal definition
3. Worked examples, by hand
4. Python implementation (symbolic and numerical)
5. Visual explanation
6. Exercises with solutions
7. Summary

### Build on what came before

Refer to earlier notebooks explicitly and by name ("the power rule of `05_some_common_derivatives_higher_degree_polynomials.ipynb`"), with relative links where it helps. Never promise a later topic as "coming soon": name and link the notebook, or leave the promise out.

---

## Notebook Structure

Every notebook is a sequence of numbered `## N.` sections, numbered consecutively, in this order:

### Title cell

`# Title` and a paragraph saying what the notebook teaches, usually followed by a short "This notebook explains:" list. A Coursera notebook names the lecture it is transcribed from: "A guided notebook transcribed and expanded from the Coursera *Calculus for Machine Learning and Data Science* lecture *"Gradients"* (Week 2 — Gradients and Gradient Descent)."

The title cell describes the notebook, not how it was made: no remarks about templates or the tools that wrote it.

### 1. Introduction

Why the topic matters, and what the learner will be able to do afterwards. A Coursera notebook usually opens with a short quote from the lecture.

### Topic sections

The body: one numbered section per idea, each moving from intuition to definition to a worked example (`## 3. Worked example: …`) to code. Code checks every hand computation, symbolically with SymPy and numerically with numpy (a difference quotient for a derivative, a table of values approaching the point for a limit, a Riemann sum for an integral). The visualizations come last.

### The whole story on one page

The last cell before the exercises embeds the concept sheet (see *Concept Sheets*):

```markdown
### The whole story on one page

Everything above in a single sheet: …

<img src="img/NN_name.png" alt="Concept sheet for this notebook" width="900">
```

### Exercises

Exercises in three levels, under `### Basic`, `### Intermediate` and `### Advanced`:

- **Basic** — direct application.
- **Intermediate** — multi-step reasoning.
- **Advanced** — interpretation, proof, or building something new.

### Solutions / Checks

A full solution for every exercise: the reasoning in markdown with every step shown, followed by code that confirms the answer.

### Conclusion (or Summary)

A short recap of the key results, and a sentence leading into the next notebook's topic.

### Appendix — Source transcript

Coursera notebooks end with the lecture transcript the notebook was built from, under `## Appendix — Source transcript` (unnumbered).

---

## Libraries

```python
import numpy as np
import pandas as pd            # tables of results, when useful
import matplotlib.pyplot as plt
import sympy as sp             # symbolic derivatives, limits and integrals
```

numpy, matplotlib and SymPy cover almost everything; pandas for tables. Other libraries (plotly, scikit-learn, jax) appear only in the course labs and where a notebook explains why it needs them.

---

## Checking the Mathematics

A notebook does not only state a result; it checks it.

- **Symbolically**: SymPy reproduces every derivative, limit and integral computed by hand.
- **Numerically**: a difference quotient, a sequence of values or a Riemann sum agrees with the symbolic result.
- **Worked examples**: every number in a worked example is reproduced by code.
- **Solutions**: when a solution claims to confirm something, the code must actually exercise it.

---

## Markdown Rules

- Use headings generously, numbered as above.
- Use bullet lists for clarity; keep paragraphs short.
- Use LaTeX for formulas: inline `$ax^2+bx+c$`, display

```markdown
$$
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}
$$
```

- Use code spans for code, file names and amounts of money.

**Currency dollar signs**: never write a literal `$` (or `\$`, or `&#36;`) in markdown prose — PyCharm's renderer pairs it with the next math `$` and swallows the text between as LaTeX. Write amounts as code spans (`` `$1` ``, `` `$22,000` ``), and keep the `$` symbol out of LaTeX formulas entirely (write `= 5`, not `= \$5`; the surrounding prose carries the currency).

---

## Prose That Matches the Outputs

Every number and every claim in the prose must agree with what the code prints and plots.

- After changing code, re-execute and reread every sentence that describes its output.
- Seed every random generator (`np.random.default_rng(42)`), and quote simulated or iterated numbers only from seeded, deterministic runs.
- Timings change from machine to machine: describe them as a trend, never as exact milliseconds.

---

## Code Rules

- Every code cell should run independently where practical, given the imports cell.
- Prefer readable variable names; use comments sparingly but clearly.
- Avoid unnecessary abstraction and dense one-liners.

Good:

```python
x = np.linspace(-5, 5, 400)
y = x**2
```

Avoid:

```python
a=np.linspace(-5,5,400);b=a**2
```

### numpy 1.x and 2.x

The notebooks are executed under numpy 1.x (Anaconda) and run interactively under numpy 2.x (the PyCharm virtualenv). Write code that works in both:

- if the notebook uses `np.trapezoid`, keep the shim in the imports cell:

  ```python
  # numpy < 2 fallback: np.trapezoid was called np.trapz
  if not hasattr(np, "trapezoid"):
      np.trapezoid = np.trapz
  ```

- avoid APIs removed in numpy 2.0: `np.trapz`, `np.in1d`, `np.row_stack`.

---

## Visualization Rules

Use matplotlib.

- A readable figure size
- A title and axis labels
- A grid where it helps reading values
- A legend whenever there is more than one series
- Mark the points the text talks about (the tangent point, the extremum, the root)

Template:

```python
plt.figure(figsize=(8, 5))
plt.plot(x, y, label="f(x)")
plt.title("Function Plot")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
```

---

## Concept Sheets

Most notebooks embed a one-page concept sheet, `<folder>/img/<name>.png` (1600 × 1000). The sheets are generated by `scripts/make_*_concept_images.py`, one script per folder or group of notebooks, with a shared style in `scripts/viz_style.py`. Each script recomputes every number on its sheets from the notebook's data and seeds and asserts it against the value the notebook prints. Committed notebooks carry no outputs, so those values are copied into the script as constants.

After changing a number or a phrase that a sheet shows, update those values in the script and rerun it.

---

## Quality Checklist

Before finishing:

- The notebook JSON is valid (`nbformat.validate`).
- The notebook executes end to end without errors.
- All cells render; math formatting is correct; there are no literal `$` amounts in prose.
- The `## N.` sections are numbered consecutively.
- Every number and claim in the prose matches the outputs.
- Every hand computation is checked symbolically and numerically, as described in *Checking the Mathematics*.
- Every exercise has a solution with explanatory prose.
- Every internal reference and link points to the right place.
- The concept sheet is up to date.
- Outputs are not committed (an nbstripout filter strips them; see `README.md`).
