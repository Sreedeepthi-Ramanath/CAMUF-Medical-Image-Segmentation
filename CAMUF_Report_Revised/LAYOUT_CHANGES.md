# Layout revision

Rebuilt using latexmk -pdf thesis.tex. The revised PDF has 52 pages versus 77 in the uploaded PDF. No text-empty pages remain. The final build reports no unresolved references/citations or overfull boxes. All pages were reviewed as rendered contact sheets, with selected pages inspected at larger scale.

Changes: allow chapters on either page; remove explicit blank-page commands and the duplicate Abstract chapter heading; reduce chapter-opening whitespace and paragraph/float spacing; allow figures to share pages with prose; remove automatic section float barriers; top-align float-only pages; use shorter List of Figures entries; remove the empty Listings page and placeholder-only Additional Figures and Tables appendix; remove the duplicate standalone declaration reminder (retain the declaration placeholder); fix ch:related cross-reference; allow file paths to wrap; hide hyperlink borders; use English bibliography settings; remove unused algorithm/algorithmic/pgfgantt dependencies; fix cover-title overflow and move footer blocks into the page; fix the region/slice/patient sentence punctuation. The substantive scientific claims, tables and figure data were retained.

The landscape qualitative plate is placed after the Chapter 6 prose to prevent forced page breaks from interrupting the discussion. All figure references update automatically. University branding and main typography are retained. No compliance with an unseen university formatting policy is claimed.

Remaining submission items: second-advisor placeholder, submission-date confirmation, official signed declaration. The abstract and bibliography were not scientifically re-audited in this layout-only pass.

Compile the included thesis.tex (not an individual chapter). Requirements: pdfLaTeX, BibTeX, standard LaTeX packages including microtype, xurl, pdflscape and the packages loaded by thesisclass.cls.
