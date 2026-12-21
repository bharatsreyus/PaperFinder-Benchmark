# How to edit and build the report

Everything is LaTeX. The files:

| File | What it is |
|---|---|
| `main.tex` | The whole report text, tables and equations |
| `references.bib` | The reference list (BibTeX) |
| `figures/fig_taxonomy.tex` | Figure 1, taxonomy tree (TikZ) |
| `figures/fig_findpapers.tex` | Figure 2, how Find Papers works (TikZ) |
| `figures/fig_agent_loop.tex` | Figure 4, our agent as a search loop with a real example (TikZ) |
| `figures/fig_recall.tex` | Figure 3, Recall@k curve (pgfplots) |
| `figures/fig_calibration.tex` | Figure 5, estimate against reality (pgfplots) |
| `figures/fig_tuning.tex` | Appendix C, tuning curve (pgfplots) |
| `figures/fig_five_systems.tex` | Appendix A, flows of the five other systems (TikZ) |
| `figures/fig_llm_mode.tex` | Appendix E, the LLM-driven mode (TikZ) |
| `figures/fig_agent.tex`, `fig_agent_layers.tex`, `fig_agent_worked.tex` | Other drafts of Figure 4 (A, C, D in `figure4_drafts.pdf`). To use one, change `\input{figures/fig_agent_loop}` in `main.tex` |
| `acl.sty`, `acl_natbib.bst` | Official ACL style files. Do not edit |
| `main.pdf` | The compiled report |

## Build

**Overleaf (easiest):** New Project, Upload Project, upload `report.zip`, set `main.tex` as the main
document, compiler pdfLaTeX. Press Recompile.

**On your PC** (needs TeX Live or MiKTeX):

    pdflatex main
    bibtex main
    pdflatex main
    pdflatex main

## The semantic score

Near the top of `main.tex` there is one line:

    \newcommand{\semanticScore}{0.331}

It fills the abstract, the main results table and the results text. Change it there if the number changes.

## Common edits

- **Bold the best score in a table:** write `\best{0.892}`.
- **Rubric headings:** `\csub{C2.3}{Evaluation}` prints a subsection with the dark-red rubric tag.
  The main sections are named after the objectives (O1, O2, O3).
- **Change a number in a plot:** open the plot's file (`fig_recall`, `fig_calibration` or `fig_tuning`). Every curve is a list of
  `(x,y)` points typed in plain text.
- **Change text in a diagram:** open the figure file and edit the text inside `{...}` of a `\node`.
  Positions are the `at (x,y)` values in centimetres.
- **Add a reference:** add an entry to `references.bib`, cite it with `\citep{key}` (in brackets)
  or `\citet{key}` (as part of the sentence), then run the four build commands.
- **Colours:** defined once near the top of `main.tex` (`\definecolor`).

## Page limit and appendix

The limit is 6 pages without references. The body now fills pages 1 to 6 exactly, the references
start at the top of page 7, and the appendix (A to G) comes after the references. There is no spare
room: if you add a sentence to the body, remove one of the same length, then check that the
"References" heading is still at the top of page 7. Extra detail belongs in the appendix, which has
no limit. To hand in without the appendix, delete everything from `\clearpage` + `\appendix` to
just before `\end{document}` and remove the "Appendix" mentions in the body.

## Things to check before you submit

- The title is a working title. Change the `\title{...}` line at the top of the text.
- Section 8 ("How I Used AI Tools") is a draft. Make it match how you really worked, and name any
  other tools you used.
- `references.bib`: the Chapman (1951) entry could not be checked against a database (it is a 1951
  monograph). The details are the ones commonly cited. All other paper entries were checked.
- The repository link in the references must be public (or shared) for the reader.
- A link to the 5-minute video is not in the report. Add it at the end of C2.2 (Working System) if you want.
