# Midterm report

Build from this directory with the supplied MLSys 2024 style:

```bash
pdflatex -interaction=nonstopmode -halt-on-error midterm_report.tex
bibtex midterm_report
pdflatex -interaction=nonstopmode -halt-on-error midterm_report.tex
pdflatex -interaction=nonstopmode -halt-on-error midterm_report.tex
```

The generated `midterm_report.pdf` is the submission artifact. The source uses
the same title, affiliation, and anonymous author treatment as the submitted
proposal source. `forloop.sty` is a minimal compatibility copy of the standard
counter-loop interface required by `mlsys2024.sty`; the course archive omitted
that dependency and the cluster TeX installation does not provide it.

