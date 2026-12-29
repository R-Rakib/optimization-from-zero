# Optimization from Zero

**Operations research and supply chains for research.** An interactive book that takes you from your first small model to the methods of today's papers. 36 chapters, easy English, code explained line by line, free solvers only, and a "Going deeper" section in every chapter for intermediate and advanced readers.

- **Read online (interactive):** https://r-rakib.github.io/optimization-from-zero/
- **PDF:** [docs/optimization-from-zero.pdf](docs/optimization-from-zero.pdf)
- **Practice code:** one notebook per chapter in [`notebooks/`](notebooks), or plain Python in [`scripts/`](scripts)
- **Download everything:** [zip file](https://github.com/R-Rakib/optimization-from-zero/archive/refs/heads/main.zip)

## Run the practice code

The easiest way is Google Colab: use the links in the table. On your own computer:

```bash
git clone https://github.com/R-Rakib/optimization-from-zero.git
cd optimization-from-zero
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
jupyter lab notebooks
```

Cells that need the internet or a key are marked **Optional cell**. All other cells were run before publication, and their output is saved in the notebooks.
