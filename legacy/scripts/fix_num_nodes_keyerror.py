import json

with open("main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Find the cell containing 'num_n = hai_data'
for idx, cell in enumerate(nb['cells']):
    source_str = "".join(cell.get('source', []))
    if "num_n = hai_data['num_nodes']" in source_str:
        print(f"Found target line in cell {idx}")
        new_source = []
        for line in cell['source']:
            if "num_n = hai_data['num_nodes']" in line:
                new_line = "num_n = len(hai_data['sensor_cols']) if ('hai_data' in globals() and 'sensor_cols' in hai_data) else (hai_data.get('num_nodes', 79) if 'hai_data' in globals() else 79)\n"
                new_source.append(new_line)
            else:
                new_source.append(line)
        cell['source'] = new_source

with open("main.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Updated main.ipynb successfully!")
