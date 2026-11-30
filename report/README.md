# Report

`PID4_TrafficIN.pdf` is the project report (8 pages); `report.tex` is its LaTeX source. Figures are in `figures/`:
`make_results_figure.py` draws `figures/results_overview.png` from `preprocessed_multiyear_outputs/model_results.csv` and
`model_bootstrap_ci.csv`; `make_analysis_figures.py` draws the error-analysis and SHAP figures (`analysis_E_*`, `analysis_F_*`);
the `eda3y_*` and `03_*` figures come from the preprocessing and EDA notebooks in `preprocessed_multiyear_outputs/figures/`.

Rebuild after editing (any TeX Live with `pdflatex`; run twice so references are resolved):

    cd report
    pdflatex report.tex && pdflatex report.tex
    cp report.pdf PID4_TrafficIN.pdf        (Windows: copy report.pdf PID4_TrafficIN.pdf)
