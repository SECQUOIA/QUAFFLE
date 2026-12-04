# QUAFFLE Journal Manuscript (`papers/QUAFFLE_Journal_2026/`)

Dual-format LaTeX source for the QUAFFLE manuscript, supporting both **IOP *Machine Learning: Science and Technology* (`iopart.cls`)** and **arXiv preprint (`article.cls`)** builds from a single `main.tex`.

## Files tracked here

- `main.tex`: Dual-format LaTeX manuscript source (`\mlsttrue` for IOP MLST, `\def\FORCEARXIV{1}` for arXiv; `\ifshowmarkup` controls `\david{...}` and `\anvil{...}` markup).
- `references.bib`: Audited BibTeX bibliography.
- `iopart.cls`, `iopart10.clo`, `iopart12.clo`, `iopams.sty`, `iopart-num.bst`: IOP formatting and bibliography style files.
- `figures/`: The 9 figure files referenced by `main.tex`.
- `main_mlst.pdf` and `main_arxiv.pdf`: Compiled IOP MLST and arXiv PDFs matching the current `main.tex` and `references.bib`.
- `MAJOR_COMMENTS_AND_NOTES.md`: Checklist of `\anvil{...}` placeholders, resolved coauthor comments, and dated revision notes.

Third-party downloaded reference PDFs (`papers/references/`), historical drafts (`papers/historical/`), local archives (`QUAFFLE_*.zip`), and LaTeX build byproducts (`*.aux`, `*.bbl`, `*.blg`, `*.log`, `*.out`) remain `.gitignore`d and are never committed.

## Reproducible local build

From `papers/QUAFFLE_Journal_2026/`:

```bash
# IOP MLST format (produces main.pdf -> copy to main_mlst.pdf)
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

# arXiv preprint format (produces main_arxiv.pdf)
pdflatex -interaction=nonstopmode -jobname=main_arxiv '\def\FORCEARXIV{1}\input{main.tex}'
bibtex main_arxiv
pdflatex -interaction=nonstopmode -jobname=main_arxiv '\def\FORCEARXIV{1}\input{main.tex}'
pdflatex -interaction=nonstopmode -jobname=main_arxiv '\def\FORCEARXIV{1}\input{main.tex}'
```

Before public journal or arXiv source submission, strip `MAJOR_COMMENTS_AND_NOTES.md`, compiled PDFs, and `% \TODO` / `% \yirang` / `% ADDRESSED` comments from `main.tex`, and set `\showmarkupfalse` (or pass `\def\HIDEMARKUP{1}`).
