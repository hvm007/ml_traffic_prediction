# Report

`report.tex` is the source of the report; `Traffic_Prediction_Report.pdf` is the compiled result (15 pages). Figures are in `figures/`.

Rebuild after editing (any TeX Live with `pdflatex`; run twice so the table of contents is correct):

    cd report
    pdflatex report.tex && pdflatex report.tex

The "Team members" line on the title page is left blank: fill it in `report.tex` and rebuild.
