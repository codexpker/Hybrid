# Masked Reconstruction with Lagged Cross-Channel Context for Multivariate Anomaly Detection

IEEE journal manuscript V3.1 · English · DN-Read · frozen research revision `cd23ca268f1bb430b8540cef08d6b6c2652ced30`

- [Manuscript](DN-Read-V3.1.pdf) · [Supplement](DN-Read-V3.1-Supplement.pdf) · [一页中文修订清单](Revision-V3.1-zh.pdf) · [中文作者审阅说明](AUTHOR_REVIEW_zh.md)
- [Claims and evidence](CLAIM_EVIDENCE_MAP.md) · [Validation](VALIDATION.md) · [Rendered page fingerprints](verification.txt)
- [Numerical inputs](data/sources.csv) · [Method and score provenance](data/external_registry.csv) · [Editable table rows](tables/) · [Vector figures](fig/)

## Build in an extracted copy

Use Python 3.12 with the packages below and Tectonic on PATH. The first Tectonic run may download standard TeX packages. The prepared source includes all numbers, generated table rows and five PDF figures. No repository checkout, account, private data, model or GPU is required.

```sh
python -m pip install -r requirements.txt
python -B build.py
```

With a previously populated Tectonic cache use `python -B build.py --offline`. Add `--tex-only` to compile the included artwork and tables without regenerating them. The latter still uses PyMuPDF for validation. Outputs are `build/main.pdf`, `build/supplement.pdf` and `build/verification.txt`. Keep assertions enabled. The two named PDFs beside this README are the reviewed copies.

For an existing full TeX Live installation, the equivalent typesetting sequence from this directory is given below. It uses IEEEtran, its BibTeX style, fontspec and the packages in `style.tex`. The validated build used Tectonic. Times New Roman was available there. With TeX Gyre Termes as fallback, check pagination and the bibliography column break again.

```sh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
xelatex supplement.tex
xelatex supplement.tex
```

The Chinese change sheet is separate from the English manuscript build. Rebuild it with `tectonic --outdir build revision_zh.tex` after installing Microsoft YaHei or Noto Sans CJK SC. Its reviewed PDF is included. The original V3 is preserved at [7b35b62](https://github.com/codexpker/Hybrid/tree/7b35b62b6188e580f86ec8f7f806b0f0cc0065fb/paper/ieee_v3).

## Edit or trace a result

Edit `main.tex` and `sections/` for the paper, `supplement.tex` for the appendix and `style.tex` for shared definitions. Change generated table formatting in `tables.py`. Change artwork in `figures.py`. Both scripts read the local data snapshot. `data/SHA256SUMS` protects the numerical inputs. The results tables keep public, restricted coverage and adaptation endpoints separate.

`snapshot.py` documents the export from the original repository. `extract_curves.py` reduces the authorized archived score banks to the event traces for Fig. 4. These provenance utilities are outside the build. Re-extraction requires access to the original archives. The release contains ranks aggregated for display and experiment summaries. It does not redistribute raw sensor records, trained weights or proprietary fonts.

The audit and author notes are working materials. Before sending files to a journal, review the identity and redistribution choices in the author notes.
