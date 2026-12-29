# Chapter 35: Writing, Publishing and Being Trusted
# Practice code for Optimization from Zero (https://r-rakib.github.io/optimization-from-zero)

import re

model = r"""\min \sum_{j} f_j y_j + \sum_{i,j} c_{ij} d_i x_{ij} + \sum_{i} p_i u_i
\sum_{j} x_{ij} + u_i = 1 \forall i
\sum_{i} d_i x_{ij} \le s_j y_j \forall j"""
table = {
    "f": "opening cost",
    "c": "transport cost",
    "d": "demand",
    "x": "share served",
    "y": "site open",
    "s": "capacity",
    "i": "customer",
    "j": "site",
    "w": "waiting time",
}
used = set(
    re.findall(
        r"(?<![\\a-zA-Z])[a-zA-Z](?![a-zA-Z])",
        re.sub(r"\\[a-zA-Z]+", " ", model),
    )
)
print("used but not in the table:", sorted(used - set(table)))
print("in the table but never used:", sorted(set(table) - used))

import pandas as pd

res = pd.DataFrame(
    {
        "Instance": ["S1", "S2", "M1"],
        "MILP gap (%)": [0.0, 0.0, 4.812],
        "Heuristic gap (%)": [0.31, 0.0, 1.204],
        "Time (s)": [12.44, 30.9, 600],
    }
)  # invented numbers, only to show the format

def latex(df, bold):
    lines = [
        r"\begin{tabular}{l" + "r" * (df.shape[1] - 1) + "}",
        r"\toprule",
        " & ".join(c.replace("%", r"\%") for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        low = min(r[c] for c in bold)
        lines.append(
            " & ".join(
                (
                    r[c]
                    if isinstance(r[c], str)
                    else (
                        rf"\textbf{{{r[c]:.2f}}}"
                        if c in bold and r[c] == low
                        else f"{r[c]:.2f}"
                    )
                )
                for c in df.columns
            )
            + r" \\"
        )
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])

print(latex(res, ["MILP gap (%)", "Heuristic gap (%)"]))

WATCH = {
    "optimal": "is the gap really 0?",
    "significant": "did you run a test?",
    "novel": "let the reader decide",
    "obviously": "delete",
    "real-time": "how many milliseconds?",
    "efficient": "compared with what?",
    "always": "one counterexample is enough",
    "proves": "a proof, or an experiment?",
}
draft = "Our novel algorithm is efficient and always finds the optimal solution. The improvement is significant, which obviously proves the value of the approach."
for s in re.split(r"(?<=\.)\s", draft):
    for w, q in WATCH.items():
        if re.search(rf"\b{w}\b", s, re.I):
            print(f"{w:12} -> {q}")

import hashlib, json, platform, sys, tempfile, pathlib
import numpy as np

def experiment(cfg):
    r = np.random.default_rng(cfg["seed"])
    x = r.uniform(0, 1, cfg["size"])
    return {
        "mean": round(float(x.mean()), 6),
        "max": round(float(x.max()), 6),
    }

def logged(cfg, folder):
    key = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()
    ).hexdigest()[:10]
    f = pathlib.Path(folder) / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())["result"], "from the log"
    out = {
        "config": cfg,
        "result": experiment(cfg),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    f.write_text(json.dumps(out, indent=1))
    return out["result"], "calculated"

with tempfile.TemporaryDirectory() as d:
    for cfg in (
        {"seed": 1, "size": 100},
        {"seed": 2, "size": 100},
        {"seed": 1, "size": 100},
    ):
        print(cfg, *logged(cfg, d))
