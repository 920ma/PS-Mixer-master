import numpy as np
from random import random
from config import get_config
from data_loader import get_loader
from solver import Solver
import torch
import warnings
import optuna
import os
import glob
import time
from tqdm import tqdm   
from datetime import datetime
import argparse
import threading
import fcntl  # 用于文件锁定

warnings.filterwarnings("ignore")

modal_select = 1 

# 添加线程锁
log_lock = threading.Lock()

# 将 n_trials 设为全局变量
n_trials = 50 # 移到全局作用域

def simple_cleanup():
    """简单的.std文件清理"""
    print("🧹 Simple .std cleanup...")
    
    checkpoint_path = '/data/temporary/2024/lzy/Hhua/autodl-tmp/checkpoints'
    
    if not os.path.exists(checkpoint_path):
        print("📁 Checkpoint directory not found")
        return
    
    files_deleted = 0
    current_time = time.time()
    
    try:
        for file in os.listdir(checkpoint_path):
            if file.endswith('.std'):
                file_path = os.path.join(checkpoint_path, file)
                try:
                    # 删除超过60分钟的.std文件
                    file_time = os.path.getmtime(file_path)
                    age_minutes = (current_time - file_time) / 60
                    
                    if age_minutes > 60:
                        file_size = os.path.getsize(file_path) / (1024 * 1024)
                        os.remove(file_path)
                        files_deleted += 1
                        print(f"🗑️ Deleted: {file} ({file_size:.1f}MB)")
                        
                except Exception as e:
                    print(f"❌ Error deleting {file}: {e}")
                    
    except Exception as e:
        print(f"❌ Error accessing directory: {e}")
    
    print(f"✅ Deleted {files_deleted} .std files")

def reset_experiment_log():
    """直接清空实验日志，重新开始分阶段训练"""
    log_file = "experiment_log.txt"
    
    try:
        with open(log_file, "w") as f:
            f.write("=== Optuna Hyperparameter Optimization Log (Stage-based) ===\n")
            f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("Format: Trial [number] Stage [stage]: loss=[value], params={...}\n\n")
        
        print(f"✅ Reset experiment log for stage-based training")
        
    except Exception as e:
        print(f"❌ Error resetting log: {e}")

def get_search_stage(n_trials):
    """根据当前试验数和总试验数的百分比确定搜索阶段"""
    log_file = "experiment_log.txt"
    
    if not os.path.exists(log_file):
        reset_experiment_log()
        return 1
    
    try:
        with open(log_file, "r") as f:
            lines = f.readlines()
            # 只统计包含"Trial"和"loss="的有效记录
            trial_count = len([line for line in lines if "Trial" in line and "loss=" in line])
        
        # 🆕 根据n_trials的百分比进行阶段划分
        # Stage 1: 0-30% 的试验数 (广泛搜索)
        # Stage 2: 30-70% 的试验数 (精细搜索)  
        # Stage 3: 70-100% 的试验数 (微调)
        
        stage1_threshold = int(n_trials * 0.3)  # 30%
        stage2_threshold = int(n_trials * 0.7)  # 70%
        
        # 计算当前进度百分比
        progress_percent = (trial_count / n_trials) * 100
        
        if trial_count < stage1_threshold:
            stage = 1
            stage_name = "Broad search"
            stage_progress = (trial_count / stage1_threshold) * 100
        elif trial_count < stage2_threshold:
            stage = 2
            stage_name = "Fine search"
            stage_progress = ((trial_count - stage1_threshold) / (stage2_threshold - stage1_threshold)) * 100
        else:
            stage = 3
            stage_name = "Micro adjustment"
            remaining_trials = n_trials - stage2_threshold
            stage_progress = min(100, ((trial_count - stage2_threshold) / remaining_trials) * 100) if remaining_trials > 0 else 100
        
        print(f"📊 Stage {stage} ({stage_name}): {trial_count}/{n_trials} trials completed ({progress_percent:.1f}%)")
        print(f"📈 Stage thresholds: S1<{stage1_threshold} ({30}%), S2<{stage2_threshold} ({70}%), S3>={stage2_threshold}")
        print(f"⚡ Current stage progress: {stage_progress:.1f}%")
        
        return stage
        
    except Exception as e:
        print(f"⚠️ Error reading log file: {e}")
        reset_experiment_log()
        return 1

def get_best_params_from_study(study):
    """从study中获取当前最佳参数"""
    try:
        if study.best_trial:
            return study.best_trial.params
    except:
        pass
    return None

def get_dynamic_ranges(stage, study):
    """根据阶段和study历史动态获取参数范围"""
    
    if stage == 1:
        # 阶段1：广泛探索
        return {
            "polar_weight": (0.01, 0.3),
            "scale_weight": (0.5, 3.0),
            "SWLC_weight": (0.1, 0.8),
            "cls_weight": (0.8, 3.0),
            "SWLC_binary_weight": (0.1, 1.5)
        }
    
    elif stage == 2:
        # 阶段2：基于Stage 1的最佳结果
        best_params = get_best_params_from_study(study)
        if best_params:
            expansion_factor = 0.3  # 30%扩展
            ranges = {}
            
            for param in ["polar_weight", "scale_weight", "SWLC_weight", "cls_weight", "SWLC_binary_weight"]:
                if param in best_params:
                    best_val = best_params[param]
                    range_width = best_val * expansion_factor
                    min_val = max(0.01, best_val - range_width)
                    max_val = best_val + range_width
                    ranges[param] = (min_val, max_val)
                else:
                    # 如果参数不存在，使用默认范围
                    default_ranges = {
                        "polar_weight": (0.05, 0.2),
                        "scale_weight": (1.0, 2.5),
                        "SWLC_weight": (0.15, 0.5),
                        "cls_weight": (1.2, 2.5),
                        "SWLC_binary_weight": (0.3, 1.0)
                    }
                    ranges[param] = default_ranges[param]
            return ranges
        else:
            # 如果无法获取最佳参数，使用默认中等范围
            return {
                "polar_weight": (0.05, 0.2),
                "scale_weight": (1.0, 2.5),
                "SWLC_weight": (0.15, 0.5),
                "cls_weight": (1.2, 2.5),
                "SWLC_binary_weight": (0.3, 1.0)
            }
    
    else:  # stage == 3
        # 阶段3：精细调整
        best_params = get_best_params_from_study(study)
        if best_params:
            # 🔧 修复：安全地访问参数，避免KeyError
            ranges = {}
            fine_adjustments = {
                "polar_weight": 0.01,
                "scale_weight": 0.2,
                "SWLC_weight": 0.05,
                "cls_weight": 0.1,
                "SWLC_binary_weight": 0.05
            }
            
            param_bounds = {
                "polar_weight": (0.01, 0.3),
                "scale_weight": (0.5, 3.0),
                "SWLC_weight": (0.1, 0.8),
                "cls_weight": (0.8, 3.0),
                "SWLC_binary_weight": (0.1, 1.5)
            }
            
            for param in ["polar_weight", "scale_weight", "SWLC_weight", "cls_weight", "SWLC_binary_weight"]:
                if param in best_params:
                    best_val = best_params[param]
                    adjustment = fine_adjustments[param]
                    min_bound, max_bound = param_bounds[param]
                    
                    min_val = max(min_bound, best_val - adjustment)
                    max_val = min(max_bound, best_val + adjustment)
                    ranges[param] = (min_val, max_val)
                else:
                    # 如果参数不存在，使用默认精细范围
                    default_ranges = {
                        "polar_weight": (0.08, 0.15),
                        "scale_weight": (1.3, 2.0),
                        "SWLC_weight": (0.2, 0.4),
                        "cls_weight": (1.5, 2.2),
                        "SWLC_binary_weight": (0.4, 0.8)
                    }
                    ranges[param] = default_ranges[param]
            return ranges
        else:
            # 默认精细范围
            return {
                "polar_weight": (0.08, 0.15),
                "scale_weight": (1.3, 2.0),
                "SWLC_weight": (0.2, 0.4),
                "cls_weight": (1.5, 2.2),
                "SWLC_binary_weight": (0.4, 0.8)
            }

def objective(trial):
    global modal_select  # 移除n_trials，因为现在是全局变量
    
    try:
        # 🆕 添加进程级GPU分配
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            # 根据trial number分配GPU
            gpu_count = torch.cuda.device_count()
            assigned_gpu = trial.number % gpu_count
            torch.cuda.set_device(assigned_gpu)
            print(f"🖥️ Trial {trial.number} using GPU {assigned_gpu}")
        
        # 获取配置对象
        train_config = get_config(mode='train')
        dev_config = get_config(mode='dev')
        test_config = get_config(mode='test')
        
        # 🆕 确保配置使用分配的GPU
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            assigned_gpu = trial.number % torch.cuda.device_count()
            train_config.gpu = str(assigned_gpu)
            dev_config.gpu = str(assigned_gpu)
            test_config.gpu = str(assigned_gpu)
        
        # 🔧 获取当前搜索阶段（传入n_trials）
        stage = get_search_stage(n_trials)
        
        # 🔧 修复：从trial.study获取study对象
        ranges = get_dynamic_ranges(stage, trial.study)

        # 打印阶段信息
        if stage == 1:
            print(f"🔍 Stage 1 - New dataset broad exploration (Trial {trial.number})")
        elif stage == 2:
            print(f"🎯 Stage 2 - Focused search based on Stage 1 insights (Trial {trial.number})")
            best = get_best_params_from_study(trial.study)
            if best:
                print(f"📈 Based on best params: {best}")
        else:
            print(f"🔬 Stage 3 - Fine tuning based on discovered optimal regions (Trial {trial.number})")
            best = get_best_params_from_study(trial.study)
            if best:
                print(f"📈 Based on best params: {best}")

        # 生成超参数
        polar_weight = round(trial.suggest_float("polar_weight", *ranges["polar_weight"]), 3)
        scale_weight = round(trial.suggest_float("scale_weight", *ranges["scale_weight"]), 3)
        SWLC_weight = round(trial.suggest_float("SWLC_weight", *ranges["SWLC_weight"]), 3)
        cls_weight = round(trial.suggest_float("cls_weight", *ranges["cls_weight"]), 3)
        SWLC_binary_weight = round(trial.suggest_float("SWLC_binary_weight", *ranges["SWLC_binary_weight"]), 3)
        
        print(f"📊 Trial {trial.number}: pre={polar_weight}, P={scale_weight}, I={SWLC_weight}, S={cls_weight}, binaryS={SWLC_binary_weight}")
        print(f"🎯 Ranges used: {ranges}")

        # 加载数据
        train_data_loader = get_loader(train_config, shuffle=True)
        dev_data_loader = get_loader(dev_config, shuffle=False)
        test_data_loader = get_loader(test_config, shuffle=False)
        
        # 创建并训练模型
        solver = Solver(train_config, train_data_loader, dev_data_loader, test_data_loader, 
                       is_train=True, polar_weight=polar_weight, scale_weight=scale_weight,
                       SWLC_weight=SWLC_weight, cls_weight=cls_weight, 
                       SWLC_binary_weight=SWLC_binary_weight, modal_select=modal_select)
        
        solver.build()
        valid_loss = solver.train()
        
        # 记录结果
        safe_log_write(f"Trial {trial.number} Stage {stage}: loss={valid_loss}, params={{'polar_weight': {polar_weight}, 'scale_weight': {scale_weight}, 'SWLC_weight': {SWLC_weight}, 'cls_weight': {cls_weight}, 'SWLC_binary_weight': {SWLC_binary_weight}}}\n")
        
        print(f"Trial {trial.number} finished with loss: {valid_loss}")
        
        return valid_loss
        
    except Exception as e:
        print(f"Error in trial {trial.number}: {e}")
        return float("inf")
        
    finally:
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 每5个trial清理一次
        if trial.number % 5 == 0:
            simple_cleanup()

def safe_log_write(content):
    """安全的日志写入"""
    with log_lock:
        try:
            with open("experiment_log.txt", "a") as f:
                if hasattr(fcntl, 'flock'):  # Linux/Unix系统
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)  # 文件锁
                    f.write(content)
                    f.flush()
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)  # 解锁
                else:  # Windows系统
                    f.write(content)
                    f.flush()
        except Exception as e:
            print(f"⚠️ Log write error: {e}")

def safe_output_write(file_path, content):
    """安全的输出文件写入（用于solver）"""
    with log_lock:
        try:
            with open(file_path, "a") as f:
                if hasattr(fcntl, 'flock'):  # Linux/Unix系统
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)  # 文件锁
                    f.write(content)
                    f.flush()
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)  # 解锁
                else:  # Windows系统
                    f.write(content)
                    f.flush()
        except Exception as e:
            print(f"⚠️ Output file write error: {e}")

if __name__ == '__main__':
    # 强制重置 - 确保从Stage 1开始
    log_file = "experiment_log.txt"
    if os.path.exists(log_file):
        os.remove(log_file)
        print("🗑️ Removed existing log file")
    
    reset_experiment_log()
    print("🆕 Starting fresh Stage 1 optimization")
    
    # 获取配置
    config = get_config(parse=True)
    
    # 🔧 删除这行，因为n_trials现在是全局变量
    # n_trials = 500  
    
    # 🆕 显示基于百分比的阶段划分信息
    stage1_threshold = int(n_trials * 0.3)
    stage2_threshold = int(n_trials * 0.7)
    
    print(f"\n📋 Percentage-based Stage Configuration (total={n_trials} trials):")
    print(f"📋 Stage 1: 0-{stage1_threshold-1} trials (0-30%): Broad search")
    print(f"📋 Stage 2: {stage1_threshold}-{stage2_threshold-1} trials (30-70%): Fine search")  
    print(f"📋 Stage 3: {stage2_threshold}-{n_trials-1} trials (70-100%): Micro adjustment")
    
    # 简单的GPU配置 - 使用配置文件中的设置
    if config.gpu != '-1':
        os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu
        all_gpus = config.gpu.split(',')
        n_jobs = len(all_gpus)
        print(f"🖥️ Using GPUs: {config.gpu}")
        print(f"⚡ Parallel jobs: {n_jobs}")
    else:
        n_jobs = 1
        print("🖥️ Using CPU mode")

    # 验证GPU设置
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"✅ CUDA initialized: {device_count} visible devices")
        for i in range(device_count):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("⚠️ CUDA not available!")

    # 设置随机种子
    random_seed = 310
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    
    # 创建 Optuna 研究对象
    study = optuna.create_study(direction='minimize')
    
    # 开始优化
    print(f"🚀 Starting optimization with {n_jobs} parallel jobs")
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)
    
    # 输出最优试验结果
    print("\n🏆 Best trial:")
    trial = study.best_trial
    print(f"  Loss: {trial.value}")
    print(f"  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
    print(f"\nBest trial finished with value: {trial.value} and parameters: {trial.params}")
    
    # 记录最优结果
    safe_log_write(f"Best trial: loss={trial.value}, params={trial.params}\n")
    
    # 最后清理
    print("\n🧹 Final cleanup...")
    simple_cleanup()
    print("✅ Optimization completed!")
