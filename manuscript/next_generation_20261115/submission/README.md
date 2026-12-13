# Masked Cross-Channel Reconstruction with Lag-Aligned Fractional Fourier Features for Multivariate Anomaly Detection

Use main.tex as the root document. All tables, figures and citations needed for the article and its four appendices are local. Compile from this directory with Tectonic, or run XeLaTeX twice. The engine needs its normal LaTeX packages. No experimental code, data, attachment, Pandoc installation or bibliography processor is needed for this direct build.

    tectonic main.tex

The editable opening is Abstract-and-contributions.tex. The remaining text and the rendered author–year reference list are in main.tex. The cited BibTeX records are included for migration to a journal style. When editing the direct build, reconcile changes to the reference list and references.bib. The repository generator instead uses the extended bibliography and the Markdown source.

The three main tables are editable inputs in tables/. Compile the separate preview there with the following command.

    tectonic main_tables.tex

The editable figures have SVG companions in the source archive. The two event panels are retrospective illustrations. The supplemental archive includes the corresponding per-event measurements. No author, funding, venue or disclosure information has been inferred. The editorial templates in the source archive are preserved separately from the files included by main.tex.
