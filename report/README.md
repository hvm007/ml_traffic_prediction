# Report

`PID4_TrafficIN.pdf` is the project report (11 pages); `report.tex` is its LaTeX source. Figures are in `figures/`;
`make_results_figure.py` draws `figures/results_overview.png` from `preprocessed_outputs/model_results.csv` and
`model_bootstrap_ci.csv`.

Rebuild after editing (any TeX Live with `pdflatex`; run twice so references are resolved):

    cd report
    pdflatex report.tex && pdflatex report.tex
    copy report.pdf PID4_TrafficIN.pdf      (Windows)   or   cp report.pdf PID4_TrafficIN.pdf
