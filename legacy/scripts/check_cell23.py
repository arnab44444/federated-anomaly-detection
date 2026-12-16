import json

with open("main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Let's verify cell 23 code doesn't fail
cell_23_text = "".join(nb['cells'][23]['source'])
print("Cell 23 snippet:")
print(cell_23_text[:200])
