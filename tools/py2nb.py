"""Convert a `# %%`-style .py script into a .ipynb notebook.

Usage: python tools/py2nb.py src.py out.ipynb
Cells start with `# %%` (code) or `# %% [markdown]` (markdown; lines prefixed with `# `).
"""
import sys
import nbformat as nbf


def convert(src, out):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbf.v4.new_markdown_cell(text))
        elif text:
            cells.append(nbf.v4.new_code_cell(text))

    for line in open(src).read().splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, out)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
