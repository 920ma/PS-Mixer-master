import numpy as np
from random import random
from config import get_config
from data_loader import get_loader
from solver import Solver
import torch
import warnings
import optuna
import os

warnings.filterwarnings("ignore")  # ignore the warning
modal_select=2
def objective(trial):
    global modal_select

    
    train_config = get_config(mode='train')
    dev_config = get_config(mode='dev')
    test_config = get_config(mode='test')
    # 提议新的损失函数权重
    polar_weight = trial.suggest_float("polar_weight", 0.1, 0.5)
    scale_weight = trial.suggest_float("scale_weight", 0.1, 0.5)
    SWLC_weight = trial.suggest_float("SWLC_weight", 0.7, 1.3)
    cls_weight = trial.suggest_float("cls_weight", 0.7, 1.3)
    SWLC_binary_weight = trial.suggest_float("SWLC_binary_weight", 0.1, 1.0) # 添加SWLC_binary_weight的优化

    # 保留两位小数
    polar_weight = round(polar_weight, 2)
    scale_weight = round(scale_weight, 2)
    SWLC_weight = round(SWLC_weight, 2)
    cls_weight = round(cls_weight, 2)
    SWLC_binary_weight = round(SWLC_binary_weight, 2) # 保留两位小数

    # 创建数据加载器
    train_data_loader = get_loader(train_config, shuffle=True)
    dev_data_loader = get_loader(dev_config, shuffle=False)
    test_data_loader = get_loader(test_config, shuffle=False)

    # 创建 Solver 实例
    solver = Solver(train_config, train_data_loader, dev_data_loader, test_data_loader, is_train=True,polar_weight=polar_weight, scale_weight=scale_weight,
                    SWLC_weight=SWLC_weight, cls_weight=cls_weight,SWLC_binary_weight=SWLC_binary_weight,modal_select=modal_select)
    # solver = Solver(train_config, train_data_loader, dev_data_loader, test_data_loader, is_train=True,polar_weight=0.32, scale_weight=0.12,
    #                 SWLC_weight=0.8, cls_weight=0.79)
    solver.build()

    # 训练模型并获取验证集上的损失
    valid_loss = solver.train()  # 确保这个方法返回验证集上的损失
    
    print(f"Trial {trial.number} finished with value: {valid_loss} and parameters: {{'polar_weight': {polar_weight}, 'scale_weight': {scale_weight}, 'SWLC_weight': {SWLC_weight}, 'cls_weight': {cls_weight}}}")
    return valid_loss


if __name__ == '__main__':
    # random_seed = 55654
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    # 设置随机种子
    random_name = str(random())
    random_seed = 3407
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    # 创建一个 Optuna 研究对象，方向为最小化损失
    study = optuna.create_study(direction='minimize')
    #  study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=10)  # 运行 50 次试验

    # 输出最优试验的结果
    print("Best trial:")
    trial = study.best_trial
    print(f"  Loss: {trial.value}")
    print(f"  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
    
    print(f"\nBest trial finished with value: {trial.value} and parameters: {trial.params}")


