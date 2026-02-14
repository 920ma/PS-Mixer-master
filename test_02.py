import subprocess
import time
import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, mean_absolute_error
from transformers import BertTokenizer
import warnings

warnings.filterwarnings("ignore")

# 设置中文字体（如果需要在图表中显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ModelEvaluator:
    """模型评估器类，用于生成各种评估图表和报告"""

    def __init__(self, model, config, test_loader):
        self.model = model
        self.config = config
        self.test_loader = test_loader
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # 创建输出目录
        self.output_dir = Path(r"C:\Users\HP\Documents\myz\autodl-tmp\evaluation_results")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 存储评估结果
        self.predictions = []
        self.true_labels = []
        self.losses = []

    def evaluate(self):
        """运行完整评估流程"""
        print("开始模型评估...")

        # 收集预测结果
        self._collect_predictions()

        # 生成评估报告
        report = self._generate_classification_report()

        # 生成图表
        self._plot_confusion_matrix()
        self._plot_predictions_vs_true()
        self._generate_performance_table(report)

        # 尝试加载训练历史记录
        self._try_plot_loss_curves()

        print(f"评估完成！结果已保存到: {self.output_dir}")
        return report

    def _collect_predictions(self):
        """收集模型在测试集上的预测结果"""
        with torch.no_grad():
            for batch_idx, (visual, acoustic, labels, lengths,
                            bert_sent, bert_sent_type, bert_sent_mask) in enumerate(self.test_loader):

                # 将数据移动到设备
                visual = visual.to(self.device)
                acoustic = acoustic.to(self.device)
                bert_sent = bert_sent.to(self.device)
                bert_sent_type = bert_sent_type.to(self.device)
                bert_sent_mask = bert_sent_mask.to(self.device)
                labels = labels.to(self.device)

                # 前向传播
                _, outputs = self.model(visual, acoustic, lengths,
                                        bert_sent, bert_sent_type, bert_sent_mask)

                # 收集结果
                self.predictions.extend(outputs.cpu().numpy().flatten())
                self.true_labels.extend(labels.cpu().numpy().flatten())

                if batch_idx % 10 == 0:
                    print(f"处理批次: {batch_idx + 1}/{len(self.test_loader)}")

    def _generate_classification_report(self):
        """生成分类报告和性能指标"""
        print("\n" + "=" * 60)
        print("模型性能评估报告")
        print("=" * 60)

        predictions_np = np.array(self.predictions)
        true_labels_np = np.array(self.true_labels)

        # 如果是回归任务，需要将连续值转换为分类
        if "mosi" in self.config.data.lower() or "mosei" in self.config.data.lower():
            # MOSI/MOSEI 是回归任务，将连续值转换为分类

            # 二分类 (负/非负)
            pred_binary = np.where(predictions_np >= 0, 1, 0)
            true_binary = np.where(true_labels_np >= 0, 1, 0)

            # 七分类 (将[-3, 3]分为7个区间)
            bins = [-3, -2, -1, -0.5, 0.5, 1, 2, 3]
            pred_seven = np.digitize(predictions_np, bins) - 1
            true_seven = np.digitize(true_labels_np, bins) - 1

            # 计算指标
            acc_binary = accuracy_score(true_binary, pred_binary)
            f1_binary = f1_score(true_binary, pred_binary, average='binary')
            acc_seven = accuracy_score(true_seven, pred_seven)
            f1_seven_macro = f1_score(true_seven, pred_seven, average='macro')
            f1_seven_weighted = f1_score(true_seven, pred_seven, average='weighted')
            mae = mean_absolute_error(true_labels_np, predictions_np)

            # 计算相关系数
            correlation = np.corrcoef(true_labels_np, predictions_np)[0, 1]

            report = {
                "dataset": self.config.data,
                "acc_binary": acc_binary,
                "f1_binary": f1_binary,
                "acc_seven": acc_seven,
                "f1_seven_macro": f1_seven_macro,
                "f1_seven_weighted": f1_seven_weighted,
                "mae": mae,
                "correlation": correlation,
                "predictions": predictions_np.tolist(),
                "true_labels": true_labels_np.tolist(),
                "pred_binary": pred_binary.tolist(),
                "true_binary": true_binary.tolist(),
                "pred_seven": pred_seven.tolist(),
                "true_seven": true_seven.tolist()
            }

            # 打印结果
            print(f"数据集: {self.config.data}")
            print(f"二分类准确率 (Acc-2): {acc_binary:.4f}")
            print(f"二分类F1分数: {f1_binary:.4f}")
            print(f"七分类准确率 (Acc-7): {acc_seven:.4f}")
            print(f"七分类宏平均F1: {f1_seven_macro:.4f}")
            print(f"七分类加权F1: {f1_seven_weighted:.4f}")
            print(f"平均绝对误差 (MAE): {mae:.4f}")
            print(f"皮尔逊相关系数 (Corr): {correlation:.4f}")
            print("-" * 40)

            # 保存详细报告
            with open(self.output_dir / "classification_report.json", "w") as f:
                json.dump(report, f, indent=4,
                          default=lambda x: float(x) if isinstance(x, (np.float32, np.float64)) else x)

            return report

        return None

    def _plot_confusion_matrix(self):
        """绘制混淆矩阵（二分类和七分类）"""
        report_path = self.output_dir / "classification_report.json"
        if not report_path.exists():
            print("无法生成混淆矩阵：未找到分类报告")
            return

        with open(report_path, "r") as f:
            report = json.load(f)

        # 二分类混淆矩阵
        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        cm_binary = confusion_matrix(report["true_binary"], report["pred_binary"])
        sns.heatmap(cm_binary, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Negative', 'Non-negative'],
                    yticklabels=['Negative', 'Non-negative'])
        plt.title('二分类混淆矩阵 (Acc-2)')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')

        # 七分类混淆矩阵
        plt.subplot(1, 2, 2)
        cm_seven = confusion_matrix(report["true_seven"], report["pred_seven"])
        class_labels = ['≤-2', '-2~-1', '-1~-0.5', '-0.5~0.5', '0.5~1', '1~2', '≥2']
        sns.heatmap(cm_seven, annot=True, fmt='d', cmap='Reds',
                    xticklabels=class_labels, yticklabels=class_labels)
        plt.title('七分类混淆矩阵 (Acc-7)')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')

        plt.tight_layout()
        plt.savefig(self.output_dir / "confusion_matrices.png", dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / "confusion_matrices.pdf", bbox_inches='tight')
        plt.show()

        print("混淆矩阵已生成并保存")

    def _plot_predictions_vs_true(self):
        """绘制预测值与真实值的对比图"""
        report_path = self.output_dir / "classification_report.json"
        if not report_path.exists():
            return

        with open(report_path, "r") as f:
            report = json.load(f)

        predictions = np.array(report["predictions"])
        true_labels = np.array(report["true_labels"])

        # 散点图
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.scatter(true_labels, predictions, alpha=0.6, edgecolors='w', linewidth=0.5)

        # 添加对角线
        min_val = min(np.min(true_labels), np.min(predictions))
        max_val = max(np.max(true_labels), np.max(predictions))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)

        plt.xlabel('真实情感强度')
        plt.ylabel('预测情感强度')
        plt.title('预测值 vs 真实值 (散点图)')
        plt.grid(True, alpha=0.3)

        # 添加相关系数
        corr = report["correlation"]
        plt.text(0.05, 0.95, f'相关系数: {corr:.4f}',
                 transform=plt.gca().transAxes, fontsize=12,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 误差分布图
        plt.subplot(1, 2, 2)
        errors = predictions - true_labels
        plt.hist(errors, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
        plt.xlabel('预测误差 (预测值 - 真实值)')
        plt.ylabel('频数')
        plt.title('预测误差分布')
        plt.grid(True, alpha=0.3)

        # 添加MAE
        mae = report["mae"]
        plt.text(0.05, 0.95, f'MAE: {mae:.4f}',
                 transform=plt.gca().transAxes, fontsize=12,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(self.output_dir / "predictions_vs_true.png", dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / "predictions_vs_true.pdf", bbox_inches='tight')
        plt.show()

        print("预测对比图已生成并保存")

    def _generate_performance_table(self, report):
        """生成性能指标表格"""
        if not report:
            return

        # 创建DataFrame
        metrics = {
            '指标': ['二分类准确率 (Acc-2)', '二分类F1分数', '七分类准确率 (Acc-7)',
                     '七分类宏平均F1', '七分类加权F1', '平均绝对误差 (MAE)', '皮尔逊相关系数 (Corr)'],
            '数值': [report['acc_binary'], report['f1_binary'], report['acc_seven'],
                     report['f1_seven_macro'], report['f1_seven_weighted'], report['mae'], report['correlation']]
        }

        df = pd.DataFrame(metrics)
        df['数值'] = df['数值'].apply(lambda x: f'{x:.4f}')

        # 保存为CSV
        csv_path = self.output_dir / "performance_metrics.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')

        # 保存为Markdown表格
        md_path = self.output_dir / "performance_metrics.md"
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(f"# {self.config.data.upper()} 数据集性能指标\n\n")
            f.write("| 指标 | 数值 |\n")
            f.write("|------|------|\n")
            for _, row in df.iterrows():
                f.write(f"| {row['指标']} | {row['数值']} |\n")

        # 打印表格
        print("\n" + "=" * 60)
        print("性能指标汇总表")
        print("=" * 60)
        print(df.to_string(index=False))
        print("=" * 60)

        print(f"\n性能指标已保存到: {csv_path}")
        print(f"Markdown表格已保存到: {md_path}")

    def _try_plot_loss_curves(self):
        """尝试绘制训练/验证损失曲线"""
        # 查找可能存在的训练日志文件
        checkpoint_dir = Path(r"C:\Users\HP\Documents\myz\autodl-tmp\checkpoints")
        log_files = list(checkpoint_dir.glob("*.log")) + list(checkpoint_dir.glob("training_history.json"))

        if not log_files:
            print("\n未找到训练日志文件，无法绘制损失曲线")
            return

        # 这里假设您有一个记录训练历史的JSON文件
        # 您需要在训练过程中记录损失值
        print("\n尝试加载训练历史记录...")

        # 示例：如果您的Solver类在训练时记录了历史
        # 您需要修改训练代码来保存这些信息
        # 这里只是一个占位符示例

        print("损失曲线绘制功能需要训练时记录损失数据")
        print("请在train.py中添加代码来保存训练历史")


def test_model():
    """测试训练好的模型并生成评估图表"""
    print("\n" + "=" * 60)
    print("测试训练好的模型并生成评估图表")
    print("=" * 60)

    try:
        from config import get_config
        from data_loader import get_loader
        import torch

        # 设置测试配置
        print("加载配置...")
        test_config = get_config(mode='test')

        # 添加：设置 modal_select，与训练时保持一致
        test_config.modal_select = 2  # 与 train.py 中保持一致

        # 根据 modal_select 选择模型
        if hasattr(test_config, 'modal_select') and test_config.modal_select == 2:
            # 使用 3模态版本（对应 new_models_1）
            from new_models_1 import PS_Mixer
            print("使用 3模态模型 (new_models_1.PS_Mixer)")
        else:
            # 默认使用 2模态版本
            from new_models import PS_Mixer
            print("使用 2模态模型 (new_models.PS_Mixer)")

        # 创建测试数据加载器
        print("加载测试数据...")
        test_data_loader = get_loader(test_config, shuffle=False)

        # 检查点目录
        checkpoint_dir = Path(r"C:\Users\HP\Documents\myz\autodl-tmp\checkpoints")

        if not checkpoint_dir.exists():
            print(f"错误：检查点目录不存在: {checkpoint_dir}")
            return False

        # 查找模型文件
        model_files = list(checkpoint_dir.glob("model_*.std"))
        if not model_files:
            print(f"错误：没有找到模型文件")
            return False

        # 按修改时间排序，获取最新的模型
        latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
        print(f"使用最新模型: {latest_model.name}")

        # 创建模型实例
        print("初始化模型...")
        model = PS_Mixer(test_config)

        # 加载模型权重
        print("加载模型权重...")
        model.load_state_dict(torch.load(str(latest_model)))

        # 创建评估器
        print("创建模型评估器...")
        evaluator = ModelEvaluator(model, test_config, test_data_loader)

        # 运行评估
        report = evaluator.evaluate()

        if report:
            print(f"\n评估完成!")
            print(f"模型在 {test_config.data.upper()} 数据集上的主要指标:")
            print(f"  • 二分类准确率 (Acc-2): {report['acc_binary']:.4f}")
            print(f"  • 七分类准确率 (Acc-7): {report['acc_seven']:.4f}")
            print(f"  • 平均绝对误差 (MAE): {report['mae']:.4f}")
            print(f"  • 相关系数 (Corr): {report['correlation']:.4f}")

            # 生成总结报告
            summary_path = evaluator.output_dir / "evaluation_summary.txt"
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write(f"多模态情感分析模型评估报告\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"数据集: {test_config.data.upper()}\n")
                f.write(f"模型文件: {latest_model.name}\n\n")
                f.write("主要性能指标:\n")
                f.write(f"  1. 二分类准确率 (Acc-2): {report['acc_binary']:.4f}\n")
                f.write(f"  2. 二分类F1分数: {report['f1_binary']:.4f}\n")
                f.write(f"  3. 七分类准确率 (Acc-7): {report['acc_seven']:.4f}\n")
                f.write(f"  4. 七分类宏平均F1: {report['f1_seven_macro']:.4f}\n")
                f.write(f"  5. 平均绝对误差 (MAE): {report['mae']:.4f}\n")
                f.write(f"  6. 皮尔逊相关系数 (Corr): {report['correlation']:.4f}\n\n")
                f.write("评估文件:\n")
                for file in evaluator.output_dir.glob("*"):
                    if file.is_file():
                        f.write(f"  • {file.name}\n")

            print(f"\n详细评估报告已保存到: {evaluator.output_dir}")
            print(f"总结报告: {summary_path}")

        return True

    except Exception as e:
        print(f"模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run():
    """测试BERT tokenizer加载"""
    print("测试BERT tokenizer加载...")

    path = r"C:\Users\HP\Documents\myz\bert_base"

    if not os.path.exists(path):
        print(f"错误：BERT路径不存在: {path}")
        print("请确保BERT模型已下载到正确位置")
        return False

    print(f"BERT路径: {path}")

    try:
        bert_tokenizer = BertTokenizer.from_pretrained(path)
        print("✓ BERT tokenizer加载成功")
        return True

    except Exception as e:
        print(f"✗ BERT tokenizer加载失败: {e}")
        return False


def main_menu():
    """主菜单"""
    print("=" * 60)
    print("PS-Mixer 测试与评估系统")
    print("=" * 60)
    print("请选择功能:")
    print("1. 测试BERT tokenizer")
    print("2. 测试训练好的模型并生成评估图表")
    print("3. 查看生成的评估图表")
    print("4. 退出")

    choice = input("请输入选择 (1-4): ").strip()

    if choice == "1":
        run()
    elif choice == "2":
        test_model()
    elif choice == "3":
        view_evaluation_results()
    elif choice == "4":
        print("退出程序")
        sys.exit(0)
    else:
        print("无效选择，请重新输入")


def view_evaluation_results():
    """查看已生成的评估结果"""
    output_dir = Path(r"C:\Users\HP\Documents\myz\autodl-tmp\evaluation_results")

    if not output_dir.exists():
        print(f"未找到评估结果目录: {output_dir}")
        print("请先运行功能2生成评估图表")
        return

    print(f"\n评估结果目录: {output_dir}")
    print("=" * 60)

    files = list(output_dir.glob("*"))
    if not files:
        print("目录为空")
        return

    print("找到以下文件:")
    for i, file in enumerate(files, 1):
        if file.is_file():
            size = file.stat().st_size / 1024  # KB
            print(f"{i:2d}. {file.name:30s} ({size:.1f} KB)")

    print("\n要查看哪个文件？")
    print("输入文件编号或按Enter返回主菜单: ", end="")
    choice = input().strip()

    if choice.isdigit() and 1 <= int(choice) <= len(files):
        file_path = files[int(choice) - 1]
        if file_path.suffix in ['.png', '.jpg', '.jpeg', '.pdf']:
            print(f"尝试打开图片: {file_path}")
            try:
                # 在Windows上使用默认程序打开
                if sys.platform == 'win32':
                    os.startfile(file_path)
                elif sys.platform == 'darwin':  # macOS
                    subprocess.call(['open', str(file_path)])
                else:  # Linux
                    subprocess.call(['xdg-open', str(file_path)])
            except Exception as e:
                print(f"无法打开文件: {e}")
        elif file_path.suffix in ['.txt', '.md', '.csv', '.json']:
            print(f"\n文件内容 ({file_path.name}):")
            print("=" * 60)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    print(f.read())
            except Exception as e:
                print(f"读取文件失败: {e}")


if __name__ == "__main__":
    while True:
        try:
            main_menu()
            print("\n" + "=" * 60)
            continue_option = input("是否返回主菜单？(y/n): ").strip().lower()
            if continue_option != 'y':
                print("退出程序")
                break
        except KeyboardInterrupt:
            print("\n程序被用户中断")
            break
        except Exception as e:
            print(f"发生错误: {e}")
            break

# python C:\Users\HP\Documents\myz\PS-Mixer-master\train.py --data mosi
# python C:\Users\HP\Documents\myz\PS-Mixer-master\test.py
# pip install -r C:\Users\HP\Documents\myz\PS-Mixer-master\requirements.txt