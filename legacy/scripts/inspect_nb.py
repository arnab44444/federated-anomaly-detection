import json

with open("main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    first_line = c['source'][0].strip() if c['source'] else ""
    print(f"Cell {i} ({c['cell_type']}): {first_line[:60]}")
