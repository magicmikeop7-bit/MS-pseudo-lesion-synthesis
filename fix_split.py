import json
from pathlib import Path

p = Path("/root/autodl-tmp/nnUNet_preprocessed/Dataset002_MSAugmented/splits_final.json")
s = json.load(open(p))

# 合并后重新分折
all_c = s[0]["train"] + s[0]["val"]
s[0]["train"] = [c for c in all_c if "patient1" not in c]
s[0]["val"] = [c for c in all_c if "patient1" in c]

json.dump(s, open(p, "w"), indent=4)

print("隔离完成！")
print(f"训练集: {len(s[0]['train'])} 个")
print(f"验证集(patient1): {len(s[0]['val'])} 个")
