"""Convert src/run_audit.py (percent format) into an executed notebook: python src/build_notebook.py"""
import re, nbformat
from nbclient import NotebookClient
r = open("src/run_audit.py").read()
parts = re.split(r"^# %%(?: \[markdown\])?\n", r, flags=re.M); heads = re.findall(r"^# %%( \[markdown\])?\n", r, flags=re.M)
nb = nbformat.v4.new_notebook(); nb.cells = []
for h, p in zip(heads, parts[1:]):
    p = p.rstrip("\n")
    nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in p.split("\n"))) if h else nbformat.v4.new_code_cell(p))
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
NotebookClient(nb, timeout=1200, resources={"metadata": {"path": "."}}, kernel_name="python3").execute()
nbformat.write(nb, "notebooks/responsible_ai_audit.ipynb")
print("notebook written; code-cell errors:", sum(1 for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"))
