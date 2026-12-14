import nbformat,sys
s=open("skillbridge_v2.py").read(); cells=[]
for chunk in s.split("# %%")[1:]:
    if chunk.startswith(" [markdown]"):
        body="\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n",1)[1].strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(body))
    else:
        cells.append(nbformat.v4.new_code_cell(chunk.split("\n",1)[1].strip()))
nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}}),"skillbridge_v2.ipynb")
