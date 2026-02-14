import os
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score
import torch
import torch.nn as nn
import new_models
import new_models_1
from utils import corr_loss
from utils import cos_loss
from utils import to_gpu
from utils.functions import SampleWeightedFocalContrastiveLoss
import datetime
import threading
#import fcntl

# 添加线程锁（如果在多文件中使用，建议在utils中定义一个全局锁）
try:
    from train_01 import log_lock, safe_output_write
except ImportError:
    # 如果无法导入，创建本地锁
    log_lock = threading.Lock()
    
    def safe_output_write(file_path, content):
        """安全的输出文件写入"""
        with log_lock:
            try:
                with open(file_path, "a") as f:
                    f.write(content)
                    f.flush()
            except Exception as e:
                print(f"⚠️ Output file write error: {e}")

# python C:\Users\HP\Documents\myz\PS-Mixer-master\train.py --data mosi
# torch.manual_seed(123)
# torch.cuda.manual_seed_all(123)
max_f1 = 0
max_f2 = 0
min_mae = 100
max_corr = 0
max_mosi = 0
max_mosi_no_0 = 0
max_mosi_7 = 0
# 这个用来判断当前是验证模式还是测试模式
num = 0
po_ne= 0
class Solver(object):
    def __init__(self, train_config, train_data_loader, dev_data_loader, test_data_loader,
                 is_train=True, model=None, polar_weight=None, scale_weight=None, 
                 SWLC_weight=None, cls_weight=None, SWLC_binary_weight=None, modal_select=None):
        # 强度
        self.scale_criterion = corr_loss()
        # 极性
        self.polar_criterion = cos_loss()
        # 分类
        self.criterion = nn.MSELoss(reduction="mean")
        self.train_config = train_config
        self.train_data_loader = train_data_loader
        self.dev_data_loader = dev_data_loader
        self.test_data_loader = test_data_loader
        self.is_train = is_train
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.device = torch.device('cpu')
        
        self.P = polar_weight if polar_weight is not None else train_config.polar_weight
        self.I = scale_weight if scale_weight is not None else train_config.scale_weight
        self.S = SWLC_weight if SWLC_weight is not None else train_config.SWLC_weight
        self.Pre = cls_weight if cls_weight is not None else train_config.cls_weight
        self.SWLC_binary_weight = SWLC_binary_weight if SWLC_binary_weight is not None else train_config.SWLC_binary_weight
        self.modal_select = modal_select
        # 添加这一行，在初始化时创建对比学习损失
        self._init_contrastive_losses()

    def _init_contrastive_losses(self):
        """在初始化时创建对比学习损失函数，避免重复创建"""
        if self.train_config.data == "mosi":
            # MOSI二分类分布
            values_binary = [450., 833.]
            class_counts_binary = torch.tensor(values_binary).to(self.device)
            # 修正温度参数
            self.SWFC_binary_loss = SampleWeightedFocalContrastiveLoss(
                temp_param=0.8,  # 修正：从0.2改为0.8
                focus_param=2.0,
                sample_weight_param=1.149, 
                dataset=2, 
                class_counts=class_counts_binary, 
                device=self.device
            )
            
            # MOSI七分类分布
            values = [24., 199., 227., 247., 227., 313., 46.]
            class_counts = torch.tensor(values).to(self.device)
            self.SWFC_loss = SampleWeightedFocalContrastiveLoss(
                temp_param=0.8, 
                focus_param=2.0,
                sample_weight_param=2.25, 
                dataset=7, 
                class_counts=class_counts, 
                device=self.device
            )
        elif self.train_config.data == "mosei":
            values_binary = [3641., 12618.]
            class_counts_binary = torch.tensor(values_binary).to(self.device)
            self.SWFC_binary_loss = SampleWeightedFocalContrastiveLoss(
                temp_param=0.8,  # 修正：从0.2改为0.8
                focus_param=2.0,
                sample_weight_param=1.149, 
                dataset=2, 
                class_counts=class_counts_binary, 
                device=self.device
            )
            # 下面是mosei的七分类情感数据分布
            values = [310., 1300., 2028., 6775., 4091., 1546., 206.]
            class_counts = torch.tensor(values).to(self.device)
            # 有log
            self.SWFC_loss = SampleWeightedFocalContrastiveLoss(
                temp_param=0.8, 
                focus_param=2.0,
                sample_weight_param=2.25, 
                dataset=7, 
                class_counts=class_counts, 
                device=self.device
            )   

    def build(self, cuda=True):  # 修正缩进：与其他方法对齐
        if self.model is None:
            if self.modal_select == 1:
                self.model = getattr(new_models, self.train_config.model)(self.train_config)
                print("使用2模态建立情感强度-情感极性")
            else:
                self.model = getattr(new_models_1, self.train_config.model)(self.train_config)
                print("使用3模态建立情感强度-情感极性")

        # Final list
        for name, param in self.model.named_parameters():
            # Bert freezing customizations
            if self.train_config.data == "mosei":
                if "bertmodel.encoder.layer" in name:
                    layer_num = int(name.split("encoder.layer.")[-1].split(".")[0])
                    if layer_num <= (8):
                        param.requires_grad = False
            elif self.train_config.data == "ur_funny":
                if "bert" in name:
                    param.requires_grad = False
            if 'weight_hh' in name:
                nn.init.orthogonal_(param)
        
        if torch.cuda.is_available() and cuda:
            self.model.cuda()

        if self.is_train:
            self.optimizer = self.train_config.optimizer(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.train_config.learning_rate)


    # 给定一个批次的数据，模型得到预测值和真实值
    # y_tilde:有效值
    # y:真实值
    def model_input2output(self, batch):
        """
        get output from model input
        :param batch: batch
        :return: y_tilde: model predict output
                 y: true label
        """
        self.model.zero_grad()



        v, a, y, l, bert_sent, bert_sent_type, bert_sent_mask = batch

        v = to_gpu(v)
        a = to_gpu(a)
        y = to_gpu(y)

        bert_sent = to_gpu(bert_sent)
        bert_sent_type = to_gpu(bert_sent_type)
        bert_sent_mask = to_gpu(bert_sent_mask)

        #特征      预测
        fc_outputs,y_tilde = self.model(v, a, l, bert_sent, bert_sent_type, bert_sent_mask)

        return y_tilde, y,fc_outputs


    # 损失函数
    def loss_function(self, y_tilde, y, fc_outputs):
        """简化损失函数，不再重复创建对比学习损失对象"""
        polar_loss = self.polar_criterion(self.model.polar_vector, y, y_tilde)
        scale_loss = self.scale_criterion(self.model.scale, y)
        cls_loss = self.criterion(y_tilde, y)
        
        # 统一使用实例变量权重
        loss = (self.Pre * cls_loss + 
                self.P * polar_loss +
                self.I * scale_loss)
        
        return loss

    def train(self):
        curr_patience = patience = self.train_config.patience
        num_trials = self.train_config.trials

        best_valid_loss = float('inf')
        best_test_loss = float('inf')

        lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.5)

        train_losses = []
        num = 0.
        
        # 修复：重命名变量，避免与循环变量冲突
        swlc_weight = self.S
        cls_weight = self.Pre  
        polar_weight = self.P
        scale_weight = self.I
        binary_weight = self.SWLC_binary_weight
        
        global max_f1, max_f2, min_mae, max_corr, max_mosi, max_mosi_no_0, max_mosi_7, po_ne
        
        for epoch in range(self.train_config.n_epoch):
            if(epoch == 1):
                max_f1 = 0
                max_f2 = 0 
                min_mae = 100
                max_corr = 0
                max_mosi = 0
                max_mosi_no_0 = 0 
                max_mosi_7 = 0

            self.model.train()
            train_loss = []
            binary_loss_values = []
            binary_acc_values = []
            
            num += 1.
            print(cls_weight, polar_weight, scale_weight, swlc_weight)
            
            for batch in self.train_data_loader:
                y_tilde, y, fc_outputs = self.model_input2output(batch)
                
                # 标签处理
                labels = y[:, 0].detach()
                labels_clipped = torch.clamp(labels, -3, 3).round().long()
                binary_labels = (labels >= 0).long()
                
                # 基础损失
                loss = self.loss_function(y_tilde, y, fc_outputs)
                
                # 七分类对比学习损失
                SWLC_loss = self.SWFC_loss(fc_outputs, labels_clipped + 3)
                
                # 修复二分类对比学习损失计算
                if hasattr(self.model, 'polar_vector_probs') and self.model.polar_vector_probs is not None:
                    binary_probs = self.model.polar_vector_probs
                    SWLC_binary_loss = self.SWFC_binary_loss(binary_probs, binary_labels)
                    polar_predictions = binary_probs[:, 1] if binary_probs.dim() > 1 else binary_probs
                else:
                    polar_logits = self.model.polar_vector.mean(dim=1)
                    polar_probs = torch.sigmoid(polar_logits)
                    binary_prob_dist = torch.stack([1 - polar_probs, polar_probs], dim=1)
                    SWLC_binary_loss = self.SWFC_binary_loss(binary_prob_dist, binary_labels)
                    polar_predictions = polar_probs
            
                # 组合所有损失
                total_loss = (loss + 
                             swlc_weight * SWLC_loss +
                             binary_weight * SWLC_binary_loss)
                
                # 反向传播
                total_loss.backward()
                self.optimizer.step()
                
                # 记录损失值
                train_loss.append(total_loss.item())
                binary_loss_values.append(SWLC_binary_loss.detach().cpu().item())
                
                # 计算准确率
                predicted_binary = (polar_predictions >= 0.5).long()
                binary_acc = (predicted_binary == binary_labels).float().mean().item()
                binary_acc_values.append(binary_acc)

            train_losses.append(train_loss)
            avg_binary_loss = round(np.mean(binary_loss_values), 4) if binary_loss_values else 0
            avg_binary_acc = round(np.mean(binary_acc_values), 4) if binary_acc_values else 0
            print(f"Epoch {epoch} - SWLC_binary_weight: {binary_weight:.4f}, Avg SWLC_binary_loss: {avg_binary_loss:.4f}, Avg SWLC_binary_acc: {avg_binary_acc:.4f}")

            valid_loss, valid_acc = self.eval(mode="dev")

            if epoch % self.train_config.test_duration == 0:
                print("test dataset:")
                test_loss, test_acc = self.eval(mode="test")
                if best_test_loss > test_loss:
                    best_test_loss = test_loss
                print(f"test loss: {round(np.mean(test_loss), 4)}, test acc: {round(np.mean(test_acc), 4)}")

            print(f"Current patience: {curr_patience}, current trial: {num_trials}.")
            
            if valid_loss <= best_valid_loss:
                best_valid_loss = valid_loss
                print("Found new best model on dev set!")
                if not os.path.exists(r'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints'):
                    os.makedirs(r'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints', exist_ok=True)
                torch.save(self.model.state_dict(), f'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints/model_{self.train_config.name}.std')
                torch.save(self.optimizer.state_dict(), f'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints/optim_{self.train_config.name}.std')
                curr_patience = patience
            else:
                curr_patience -= 1
                if curr_patience <= -1:
                    print("Running out of patience, loading previous best model.")
                    num_trials -= 1
                    curr_patience = patience
                    self.model.load_state_dict(torch.load(f'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints/model_{self.train_config.name}.std'))
                    self.optimizer.load_state_dict(torch.load(f'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints/optim_{self.train_config.name}.std'))
                    lr_scheduler.step()
                    print(f"Current learning rate: {self.optimizer.state_dict()['param_groups'][0]['lr']}")

            print("#" * 100)

            if num_trials <= 0:
                print("Running out of patience, early stopping.")
                break
            

        self.eval(mode="test", to_print=True)
        return best_valid_loss

    # 评估模型，用于验证集和测试集
    def eval(self, mode=None, to_print=False):
        assert (mode is not None)
        self.model.eval()

        y_true, y_pred, y2_pred = [], [], []
        eval_loss, eval_loss_diff = [], []

        global num
        if mode == "dev":
            num=1
            dataloader = self.dev_data_loader
        elif mode == "test":
            num=2
            dataloader = self.test_data_loader
            #if to_print:
            #    self.model.load_state_dict(torch.load(
            #        f'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints/model_{self.train_config.name}.std'))


        with torch.no_grad():
            for batch in dataloader:
                y_tilde, y ,fc_outputs= self.model_input2output(batch)
                loss = self.loss_function(y_tilde, y,fc_outputs)

                eval_loss.append(loss.item())
                y_pred.append(y_tilde.detach().cpu().numpy())

                y_true.append(y.detach().cpu().numpy())

        eval_loss = np.mean(eval_loss)

        y_true = np.concatenate(y_true, axis=0).squeeze()
        y_pred = np.concatenate(y_pred, axis=0).squeeze()

        accuracy = self.calc_metrics(y_true, y_pred, mode, to_print)

        return eval_loss, accuracy


    #
    def multiclass_acc(self, preds, truths):
        """
        Compute the multiclass accuracy w.r.t. groundtruth
        :param preds: Float array representing the predictions, dimension (N,)
        :param truths: Float/int array representing the groundtruth classes, dimension (N,)
        :return: Classification accuracy
        """
        return np.sum(np.round(preds) == np.round(truths)) / float(len(truths))


    def calc_metrics(self, y_true, y_pred, mode=None, to_print=False):
        """
        Metric scheme adapted from:
        https://github.com/yaohungt/Multimodal-Transformer/blob/master/src/eval_metrics.py
        """
        test_preds = y_pred
        test_truth = y_true

        # 将值固定到-3 ~~~ +3
        test_preds_a7 = np.clip(test_preds, a_min=-3, a_max=3.)
        test_truth_a7 = np.clip(test_truth, a_min=-3, a_max=3.)
        test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
        test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)

        mae = np.mean(np.absolute(test_preds - test_truth))  # Average L1 distance between preds and truths
        corr = np.corrcoef(test_preds, test_truth)[0][1]
        mult_a7 = self.multiclass_acc(test_preds_a7, test_truth_a7)
        mult_a5 = self.multiclass_acc(test_preds_a5, test_truth_a5)

        non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])
        f_score = f1_score((test_preds[non_zeros] > 0), (test_truth[non_zeros] > 0), average='weighted')

        binary_truth = (test_truth[non_zeros] > 0)
        binary_preds = (test_preds[non_zeros] > 0)
        
        global max_f1, max_f2, min_mae, max_corr, max_mosi, max_mosi_no_0, max_mosi_7, po_ne
        
        if num == 2:
            if f_score > max_f1:
                max_f1 = f_score
            if mae < min_mae:
                min_mae = mae
            if corr > max_corr:
                max_corr = corr
            if accuracy_score(binary_truth, binary_preds) > max_mosi:
                max_mosi = accuracy_score(binary_truth, binary_preds)
        
        if num == 2:    
            po_ne = round(accuracy_score(binary_truth, binary_preds), 4)
        
        if to_print:
            print("mae: ", mae)
            print("corr: ", corr)
            print("mult_acc5: ", mult_a5)
            print("Classification Report (pos/neg) :")
            print(classification_report(binary_truth, binary_preds, digits=5))
            print("Accuracy (pos/neg) ", accuracy_score(binary_truth, binary_preds))
            print("F1:", f_score)

        # 覆盖binary_truth binary_preds
        binary_truth = (test_truth >= 0)
        binary_preds = (test_preds >= 0)

        f_score2 = f1_score((test_preds >= 0), (test_truth >= 0), average='weighted')
        
        if num == 2:
            if f_score2 > max_f2:
                max_f2 = f_score2
            if accuracy_score(binary_truth, binary_preds) > max_mosi_no_0:
                max_mosi_no_0 = accuracy_score(binary_truth, binary_preds)
            if mult_a7 > max_mosi_7:
                max_mosi_7 = mult_a7

        if to_print:
            print("Classification Report (non-neg/neg) :")
            print(classification_report(binary_truth, binary_preds, digits=5))
            print("Accuracy (non-neg/neg) ", accuracy_score(binary_truth, binary_preds))
            print("F1:", f_score2)

        if to_print:
            print("max--f1", max_f1)
            print("max--f2", max_f2)
            print("min--mae", min_mae)
            print("max--corr", max_corr)
            print("max--mosi", max_mosi)
            print("max--mosi--no--0", max_mosi_no_0)
            print("max-7", max_mosi_7)
            
        if num == 2:
            print("f1:      ", round(f_score, 4), "f2:   ", round(f_score2, 4), "mae:       ", round(mae, 4), "corr:", round(corr, 4))
            print("no_ne/ne:", round(accuracy_score(binary_truth, binary_preds), 4), "po/ne:", po_ne, "mult_acc7: ", round(mult_a7, 4))
        
        if to_print:    
            print("log!!!---------------------")
            folder_name = 'C:/Users/HP/Documents/myz/autodl-tmp/checkpoints'
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)
            
            dataset_name = self.train_config.data if hasattr(self.train_config, 'data') else 'unknown_dataset'
            file_path = os.path.join(folder_name, f'output_{dataset_name}.txt')
            
            # 🔧 使用安全的文件写入方法
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            content = (
                f"[{timestamp}] pre {self.Pre}, P {self.P}, I {self.I}, S {self.S}, binaryS {self.SWLC_binary_weight}\n"
                f"[{timestamp}] max_mosi {max_mosi}, max_mosi_no_0 {max_mosi_no_0}, Imosi_7 {max_mosi_7}, mae {min_mae}, corr {max_corr}\n"
            )
            
            safe_output_write(file_path, content)
            
        return accuracy_score(binary_truth, binary_preds)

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

