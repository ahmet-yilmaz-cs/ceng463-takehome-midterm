"""Write the tables (LaTeX + CSV) and figures (PDF) used by the report.

Tables go to report/tables/<name>.tex (input by the LaTeX report) and a copy of
the underlying numbers to results/tables/<name>.csv; figures go to
report/figures/<name>.pdf. The notebooks call these helpers right after the cell
that computes each result, so the report always shows the numbers of the last run.
"""

import re

import pandas as pd

from ceng463.config import PROJECT_ROOT, TABLES_DIR

REPORT_TABLES_DIR = PROJECT_ROOT / "report" / "tables"
REPORT_FIGURES_DIR = PROJECT_ROOT / "report" / "figures"


def _label(value):
    """Readable header text: underscores become spaces."""
    if isinstance(value, tuple):
        return tuple(_label(v) for v in value)
    return "" if value is None else str(value).replace("_", " ")


def save_table(df, name, digits=4, formats=None, index=True, column_format=None, resize=False):
    """Save ``df`` as a booktabs LaTeX table (report/tables) and as CSV (results/tables).

    digits: decimals for float columns without an entry in ``formats``.
    formats: {column: format string or callable} for single columns, e.g. {"cv_rmse": "{:,.0f}"}.
    index: keep the index as the first column(s).
    column_format: LaTeX column specification, e.g. "lp{6cm}r" (default: l for text, r for numbers).
    resize: no longer used (kept so older calls still work); every table is shrunk to the
        text width only when it is wider than the page, and is never enlarged.
    """
    if isinstance(df, pd.Series):
        df = df.to_frame()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"{name}.csv", index=index)

    table = df.copy()
    if index:
        table.index = table.index.set_names([n if n is not None else "" for n in table.index.names])
        table = table.reset_index()
    formatter = {_label(col): fmt for col, fmt in (formats or {}).items()}
    table.columns = table.columns.map(_label)
    table.columns.names = [None] * table.columns.nlevels

    styler = (table.style.hide(axis="index")
              .format(formatter=formatter, precision=digits, na_rep="--", escape="latex")
              .format_index(escape="latex", axis=1))
    tex = styler.to_latex(hrules=True, column_format=column_format, multicol_align="c")
    (REPORT_TABLES_DIR / f"{name}.tex").write_text(polish_table(tex))


def _wrap_header_cell(cell, align, body_width):
    """Break a multi-word header (over 10 characters) into two lines when it is wider than the column body.

    align: "r" or "l", so the two lines line up with the values below the header.
    """
    text = cell.strip()
    words = text.split(" ")
    if len(text) <= max(body_width, 10) or len(words) < 2 or "\\multicolumn" in text or "\\makecell" in text:
        return cell
    best = min(range(1, len(words)),
               key=lambda k: max(len(" ".join(words[:k])), len(" ".join(words[k:]))))
    return f"\\makecell[b{align}]{{" + " ".join(words[:best]) + " \\\\ " + " ".join(words[best:]) + "}"


def _skip_group(spec, i):
    """Index just after the brace group that starts at spec[i] == '{'."""
    depth = 0
    for j in range(i, len(spec)):
        depth += {"{": 1, "}": -1}.get(spec[j], 0)
        if depth == 0:
            return j + 1
    return len(spec)


def _column_types(spec):
    """Column letters of a tabular spec, e.g. '>{...}p{2cm}lr' -> ['p', 'l', 'r']."""
    types, i = [], 0
    while i < len(spec):
        ch = spec[i]
        if ch in ">@<!":
            i = _skip_group(spec, i + 1)
        elif ch == "p":
            types.append("p")
            i = _skip_group(spec, i + 1)
        elif ch in "lrc":
            types.append(ch)
            i += 1
        else:
            i += 1
    return types


def polish_table(tex):
    """Two-line headers, ragged-right text columns and a shrink-only fit to the text width.

    A header of an l or r column is split over two lines only when it is wider than every value
    in its column (so splitting actually narrows the column), and it keeps the column's alignment.
    """
    lines = tex.split("\n")
    spec = next(i for i, line in enumerate(lines) if line.startswith("\\begin{tabular}"))
    if "\\raggedright" not in lines[spec]:  # p{} columns: no stretched inter-word spaces
        lines[spec] = lines[spec].replace("p{", ">{\\raggedright\\arraybackslash}p{")
    types = _column_types(lines[spec][len("\\begin{tabular}") + 1:-1])
    top, mid = lines.index("\\toprule"), lines.index("\\midrule")
    end = next(i for i, line in enumerate(lines) if line.startswith("\\bottomrule"))
    body_width = [0] * len(types)
    for line in lines[mid + 1:end]:
        if line.rstrip().endswith("\\\\") and "\\multicolumn" not in line:
            for k, value in enumerate(line.rstrip()[:-2].split(" & ")[:len(types)]):
                body_width[k] = max(body_width[k], len(value.strip()))
    for i in range(top + 1, mid):
        row = lines[i].rstrip()
        if row.endswith("\\\\"):
            cells, col = [], 0
            for cell in row[:-2].split(" & "):
                span = re.match(r"\s*\\multicolumn\{(\d+)\}", cell)
                if not span and col < len(types) and types[col] in "lr":
                    cell = _wrap_header_cell(cell, types[col], body_width[col])
                cells.append(cell)
                col += int(span.group(1)) if span else 1
            lines[i] = " & ".join(cells).rstrip() + " \\\\"
    body = "\n".join(lines).rstrip("\n")
    return "\\begin{adjustbox}{max width=\\linewidth}\n" + body + "\n\\end{adjustbox}\n"


def save_figure(fig, name):
    """Save a matplotlib figure as report/figures/<name>.pdf (no timestamp, so reruns are identical)."""
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_FIGURES_DIR / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
