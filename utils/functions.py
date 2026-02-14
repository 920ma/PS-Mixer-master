import numpy as np
from torch.autograd import Function
import torch.nn as nn
import torch
from torch.nn.functional import normalize
# from audtorch.metrics.functional import pearsonr
import torch.nn.functional as F
"""
Adapted from https://github.com/fungtion/DSN/blob/master/functions.py
"""

class cos_loss(nn.Module):
    def __init__(self):
        super(cos_loss, self).__init__()

    def forward(self, p_v, y, y_pred):
        # 找到真实正负样本的索引

        pos_index = np.array([i for i, e in enumerate(y) if e >= 0])
        neg_index = np.array([i for i, e in enumerate(y) if e < 0])

        # 真实标签有正样本
        if len(pos_index) != 0:
            pos = p_v[torch.from_numpy(pos_index).long()]
            # 得到真实标签正样本pv的平均向量
            pos_avgvec = torch.mean(pos, dim=0).unsqueeze(0)
        # 真实标签有负样本
        if len(neg_index) != 0:
            neg = p_v[torch.from_numpy(neg_index).long()]
            # 得到真实标签负样本pv的平均向量
            neg_avgvec = torch.mean(neg, dim=0).unsqueeze(0)

        # 得到预测标签的正负样本索引
        pos_index_pred = np.array([i for i, e in enumerate(y_pred) if e >= 0])
        neg_index_pred = np.array([i for i, e in enumerate(y_pred) if e < 0])

        # 预测标签有正样本
        if len(pos_index_pred) != 0:
            pos_pred = p_v[torch.from_numpy(pos_index_pred).long()]
            # 得到预测标签的正样本pv的平均向量
            pos_avgvec_pred = torch.mean(pos_pred, dim=0).unsqueeze(0)
        # 预测标签有负样本
        if len(neg_index_pred) != 0:
            neg_pred = p_v[torch.from_numpy(neg_index_pred).long()]
            # 得到预测标签的负样本pv的平均向量
            neg_avgvec_pred = torch.mean(neg_pred, dim=0).unsqueeze(0)

        # 如果真实标签和预测标签都有正样本---》计算他们各自余弦标签的余弦值
        if len(pos_index) != 0 and len(pos_index_pred) != 0:
            cos_pos = 1 - torch.cosine_similarity(pos_avgvec, pos_avgvec_pred)
            # cos_pos =  F.pairwise_distance(pos_avgvec, pos_avgvec_pred, p=2)
        else:
            cos_pos = 0

        # 如果真实标签和预测标签都有负样本---》计算他们各自余弦标签的余弦值
        if len(neg_index) != 0 and len(neg_index_pred) != 0:
            cos_neg = 1 - torch.cosine_similarity(neg_avgvec, neg_avgvec_pred)
            # cos_neg = F.pairwise_distance(neg_avgvec, neg_avgvec_pred, p=2)
        else:
            cos_neg = 0

        polar_loss = len(pos_index) * cos_pos / len(y) +  len(neg_index) * cos_neg / len(y)
        return polar_loss

class corr_loss(nn.Module):
    def forward(self,tensor_1,tensor_2):
        def minmaxscaler(data):
            min = torch.min(data)
            max = torch.max(data)
            return (data - min) / (max - min)
        x =  minmaxscaler(abs(tensor_1))
        y =  minmaxscaler(abs(tensor_2)).squeeze(1)

        vx = x - torch.mean(x)
        vy = y - torch.mean(y)

        p1 = torch.sum(vx.mul(vy))
        p2 = ((torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)))) + 1e-4

        cost =  p1 / p2
        return 1 - cost
        # return F.pairwise_distance(x,y)


class SampleWeightedFocalContrastiveLoss(nn.Module):

    def __init__(self, temp_param, focus_param, sample_weight_param, dataset, class_counts, device):
        '''
        temp_param: control the strength of penalty on hard negative samples;
        focus_param: forces the model to concentrate on hard-to-classify samples;
        sample_weight_param: control the strength of penalty on minority classes;
        dataset: MELD??? or IEMOCAP.
        device: cpu or cuda.
        '''
        super().__init__()

        self.temp_param = temp_param
        self.focus_param = focus_param
        self.sample_weight_param = sample_weight_param
        self.dataset = dataset
        self.class_counts = class_counts
        self.device = device

        # if self.dataset == 'MELD':
        self.num_classes = dataset
        # elif self.dataset == 'IEMOCAP':
        # self.num_classes = 6
        # else:
        #     raise ValueError('Please choose either MELD or IEMOCAP')

        self.class_weights = self.get_sample_weights()

    '''
    Use dot-product to measure the similarity between feature pairs.
    '''

    def dot_product_similarity(self, current_features, feature_sets):
        # 计算余弦相似度
        similarity = torch.sum(current_features * feature_sets, dim=-1)
        
        # 动态难负样本识别
        with torch.no_grad():
            # 使用自适应阈值
            percentile = 0.7  # 可以设为可配置参数
            similarity_threshold = torch.quantile(similarity, percentile)
            hard_negative_mask = similarity > similarity_threshold
            
            # 动态权重系数
            if hard_negative_mask.sum() > 0:
                # 根据相似度与阈值的差距动态调整权重
                weight_multiplier = 1.0 + torch.clamp((similarity[hard_negative_mask] - similarity_threshold) / similarity_threshold, 0.0, 1.0)
                similarity[hard_negative_mask] = similarity[hard_negative_mask] * weight_multiplier
        
        # 应用温度系数并计算概率
        similarity_probs = torch.softmax(similarity / self.temp_param, dim=0)
        
        return similarity_probs

    '''
    Calculate the loss contributed from positive pairs.
    '''

    def positive_pairs_loss(self, similarity_probs):
        # 添加数值稳定性保护
        eps = 1e-8
        similarity_probs = torch.clamp(similarity_probs, eps, 1.0 - eps)
    
        # 基础的正样本损失
        pos_pairs_loss = torch.mean(torch.log(similarity_probs) * ((1 - similarity_probs) ** self.focus_param), dim=0)
        
        # 对难负样本的额外惩罚
        hard_negative_loss = -torch.mean(torch.log(1 - similarity_probs) * (similarity_probs ** self.focus_param), dim=0)
        
        # 增加难负样本权重
        hard_negative_weight = 0.9
    
        # 组合损失
        total_loss = pos_pairs_loss + hard_negative_weight * hard_negative_loss
        
        # 检查并处理 nan/inf
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            return torch.tensor(0.0, device=similarity_probs.device, requires_grad=True)
    
        return total_loss

    '''
    Assign more importance to minority classes. 
    给每个类别分配权重(所有训练集数据)---只执行一次
    '''

    def get_sample_weights(self):
        # tensor(10644., device='cuda:0')
        #                        tensor([4963., 1310.,  287.,  761., 1833.,  282., 1208.], device='cuda:0')
        total_counts = torch.sum(self.class_counts, dim=-1)
        # print(self.class_counts)

        # class_weights = (total_counts / self.class_counts) ** self.sample_weight_param
        # class_weights = (total_counts / self.class_counts) ** 0.8
        # print(class_weights)
    
        # class_weights = torch.log(total_counts / self.class_counts)
        class_weights = torch.log(total_counts / self.class_counts)** self.sample_weight_param
        class_weights = normalize(class_weights, dim=-1, p=1.0)
        # print(class_weights)

        # tensor([0.0299, 0.0869, 0.2928, 0.1342, 0.0664, 0.2970, 0.0927],device='cuda:0')
        # print(class_weights)
        return class_weights

    # 以第一个batchsize举例
    # fcoutputs（每个语句特征）:torch.Size([571, 256])
    # labels（每个语句标签）：torch.Size([571])
    def forward(self, features, labels):
        # 571--样本数
        self.num_samples = labels.shape[0]
        
        # 如果输入是一维的，将其扩展为二维
        if features.dim() == 1:
            # 将一维特征转换为二维，每个样本的特征是其类别的one-hot编码
            if self.num_classes == 2:  # 三分类情况
                expanded_features = torch.zeros(self.num_samples, 2, device=self.device)
                for i in range(self.num_samples):
                    if features[i] < 2:  # 确保索引有效
                        expanded_features[i, int(features[i])] = 1.0
                features = expanded_features
            elif self.num_classes == 7:  # 七分类情况
                expanded_features = torch.zeros(self.num_samples, 7, device=self.device)
                for i in range(self.num_samples):
                    if 0 <= features[i] < 7:  # 确保索引有效
                        expanded_features[i, int(features[i])] = 1.0
                features = expanded_features
        
        # 256--特征维度的大小
        self.feature_dim = features.shape[-1]
        # print("features dim:",features.shape[-1])

        # 确保标签是PyTorch张量
        if not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels).to(self.device)

        # 将特征向量进行归一化
        features = normalize(features, dim=-1)  # normalization helps smooth the learning process

        batch_sample_weights = None # Initialize to None or a default empty tensor

        # class_weights表示为每个类别的权重
        if self.num_classes == 7:
            #这里的 +3 是为七分类设计的（将 -3 到 3 的标签映射到 0 到 6 的索引）
            batch_sample_weights = torch.FloatTensor([self.class_weights[label.long()] for label in labels]).to(self.device)
        elif self.num_classes == 2:
            batch_sample_weights = torch.FloatTensor([self.class_weights[label.long()] for label in labels]).to(self.device)
        
        # Add a check for batch_sample_weights to handle cases where num_classes is neither 7 nor 2
        if batch_sample_weights is None:
            # Handle this case, e.g., by setting a default weight or raising an error
            # For now, let's assume a default of 1.0 for all samples if not explicitly set
            batch_sample_weights = torch.ones(self.num_samples, device=self.device)

        total_loss = 0.0
        
        # 如果样本数量太少，无法进行对比学习
        if self.num_samples <= 1:
            return torch.tensor(0.0, device=self.device)
            
        # 遍历样本
        for i in range(self.num_samples):
            # 当前特征向量
            current_feature = features[i]
            # 当前标签
            current_label = labels[i]
            
            # 除了当前第i个样本的特征集合
            feature_sets = torch.cat((features[:i], features[i + 1:]), dim=0)
            # 除了当前第i个样本的标签集合
            label_sets = torch.cat((labels[:i], labels[i + 1:]), dim=0)
            
            # 确保feature_sets是二维的
            if feature_sets.dim() == 1:
                feature_sets = feature_sets.unsqueeze(0)
                
            # 将当前特征扩展为与特征集合相同的批次大小
            expand_current_features = current_feature.expand(feature_sets.shape[0], self.feature_dim).to(self.device)
            
            
            
            # 确保维度匹配
            if expand_current_features.shape[-1] != feature_sets.shape[-1]:
                # 如果维度不匹配，可能需要调整
                if feature_sets.dim() == 1:
                    # 如果feature_sets是一维的，将其reshape为二维
                    feature_sets = feature_sets.view(-1, self.feature_dim)
                elif expand_current_features.shape[0] != feature_sets.shape[0]:
                    # 如果批次大小不匹配，调整expand_current_features
                    expand_current_features = current_feature.expand(feature_sets.shape[0], self.feature_dim).to(self.device)
            
            # 与集合的点乘
            similarity_probs = self.dot_product_similarity(expand_current_features, feature_sets)
            
            # 与当前样本标签相同的集合的点乘
            pos_similarity_probs = similarity_probs[label_sets == current_label]
            
            # 如果存在与当前样本标签相同的特征
            if len(pos_similarity_probs) > 0:
                pos_pairs_loss = self.positive_pairs_loss(pos_similarity_probs)
                weighted_pos_pairs_loss = pos_pairs_loss * batch_sample_weights[i]
                total_loss += weighted_pos_pairs_loss

        loss = - total_loss / self.num_samples
        return loss

