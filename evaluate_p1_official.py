import json
from nnunetv2.evaluation.evaluate_predictions import compute_summary_metrics

# 官方接口会自动处理 nnUNet 的底层特殊压缩格式
compute_summary_metrics(
    labels_folder="/root/autodl-tmp/nnUNet_raw/Dataset002_MSAugmented/labelsTr",
    predictions_folder="/root/autodl-tmp/nnUNet_predict/p1_output",
    output_file="/root/pytorch-CycleGAN-and-pix2pix-master/p1_official_report.json",
    num_processes=8,
    fast=False
)

# 读取并解析生成的官方报告
with open("/root/pytorch-CycleGAN-and-pix2pix-master/p1_official_report.json", "r") as f:
    report = json.load(f)

print("\n📊 --- Patient1 官方金标准评测结果 ---")
dices = []
for case_name, metrics in report["metric_per_case"].items():
    if "patient1" in case_name:
        # nnUNetv2 的前景标签通常是 1
        dice = metrics["1"]["Dice"]
        dices.append(dice)
        print(f"病例: {case_name} | Dice: {dice:.4f}")

print("="*40)
print(f"🎉 Patient1 最终真实外部盲测平均 Dice: {sum(dices)/len(dices):.4f}")
print("="*40)
