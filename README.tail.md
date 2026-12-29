
## Build the book yourself

The text lives in `chapters/`. `build.py` runs every code cell, and writes the website, the notebooks and the scripts.

```bash
(cd tools && npm install)
pip install -r requirements.txt markdown pygments nbformat nbclient ipykernel black playwright pymupdf
python build.py            # website, notebooks, scripts
python tools/pdf.py        # PDF, needs Google Chrome
```

## About

Put together by Riasad Rahman Rakib, December 2026, with the help of Claude (an AI model by Anthropic). The text and code are original. Nearly all data are artificial. See the [About page](https://r-rakib.github.io/optimization-from-zero/about.html) for what was checked and what was not. Found a mistake? Please open an issue.
