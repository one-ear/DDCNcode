from importlib_metadata import requires
import torch
import torch.nn as nn
from torch import einsum
import math
import random
import numpy as np
import torch.nn.functional as F

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

class SoftInfoNCEGraph(nn.Module):
    def __init__(self, in_channels=128, out_channels=256, mem_size=256, 
                 positive_num=64, negative_num=128, T=1.6, class_num=4, label_all=[],
                 soft_alpha=0.3, neg_disentangle=True, symmetric_kl=True):
        super(SoftInfoNCEGraph, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mem_size = mem_size
        self.positive_num = positive_num
        self.negative_num = negative_num
        self.T = T
        self.class_num = class_num
        
        # SoftCLIP 参数
        self.soft_alpha = soft_alpha  # 软化程度控制
        self.neg_disentangle = neg_disentangle  # 是否使用负样本解耦
        self.symmetric_kl = symmetric_kl  # 是否使用对称KL散度
        
        # 特征变换
        self.trans = nn.Linear(in_channels, out_channels)
        self.Bank = nn.Parameter(
            torch.zeros((mem_size, out_channels)), requires_grad=False
        )
        self.label_all = torch.from_numpy(np.array(label_all))
        
        # 初始化
        nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
        nn.init.zeros_(self.trans.bias)
        
        self.bank_flag = nn.Parameter(
            torch.zeros(len(self.label_all)), requires_grad=False
        ) 
        
        # 损失函数
        self.cross_entropy = nn.CrossEntropyLoss()
        
        # 原型网络
        self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
        self.prototype_counts = torch.zeros(class_num)
        
        # 自适应温度网络
        self.temp_net = nn.Sequential(
            nn.Linear(out_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # 类别感知动量
        self.momentum_dict = {3: 0.7, 2: 0.8, 1: 0.85, 0: 0.9}

    def compute_soft_targets(self, f_normed, label, bank_label):
        """
        计算软目标：基于类内相似度的软化目标
        """
        n = f_normed.size(0)
        
        # 计算所有样本间的相似度
        all_similarities = einsum('n c, m c -> n m', f_normed, f_normed)  # [n, n]
        
        # 构建软目标分布
        soft_targets = torch.zeros(n, self.mem_size, device=f_normed.device)
        
        for i in range(n):
            current_label = label[i]
            
            # 找到同类别样本在记忆库中的位置
            same_class_in_bank = (bank_label == current_label) & (self.bank_flag.bool())
            same_class_indices = same_class_in_bank.nonzero(as_tuple=True)[0]
            
            if len(same_class_indices) == 0:
                # 如果没有同类别样本，使用硬目标
                soft_targets[i] = (bank_label == current_label).float()
                continue
            
            # 计算当前样本与记忆库中同类别样本的相似度
            current_to_same_class = einsum('c, m c -> m', f_normed[i], self.Bank[same_class_indices])
            
            # 构建软分布：相似的样本权重高
            intra_class_dist = F.softmax(current_to_same_class / 0.1, dim=0)
            
            # 将软分布映射到记忆库空间
            soft_targets[i, same_class_indices] = intra_class_dist * self.soft_alpha
            
            # 保持正样本的主导地位
            pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
            if len(pos_indices) > 0:
                soft_targets[i, pos_indices] += (1 - self.soft_alpha) / len(pos_indices)
        
        return soft_targets

    def disentangle_negatives(self, distribution, positive_mask):
        """
        负样本解耦：去除正样本后重新归一化负样本分布
        """
        B, N = distribution.shape
        neg_distributions = []
        
        for i in range(B):
            # 创建负样本掩码
            neg_mask = ~positive_mask[i].bool()
            
            if neg_mask.sum() == 0:
                # 如果没有负样本，创建均匀分布
                neg_probs = torch.ones(N, device=distribution.device) / N
                neg_probs = neg_probs[neg_mask]
            else:
                # 提取负样本概率并重新归一化
                neg_probs = distribution[i][neg_mask]
                neg_probs = neg_probs / neg_probs.sum()
            
            neg_distributions.append(neg_probs)
        
        return torch.stack(neg_distributions)

    def symmetric_kl_divergence(self, p_logits, q_logits):
        """
        对称KL散度损失
        """
        p_dist = F.log_softmax(p_logits, dim=-1)
        q_dist = F.softmax(q_logits, dim=-1)
        
        kl_pq = F.kl_div(p_dist, q_dist, reduction='batchmean')
        kl_qp = F.kl_div(F.log_softmax(q_logits, dim=-1), F.softmax(p_logits, dim=-1), 
                        reduction='batchmean')
        
        return (kl_pq + kl_qp) / 2

    def adaptive_temperature(self, features):
        """
        自适应温度：基于特征复杂度调整温度参数
        """
        feature_variance = features.var(dim=1, keepdim=True)
        complexity = torch.sigmoid(feature_variance * 10)  # 放大特征方差的影响
        
        # 基础温度 + 复杂度调整 (0.5T ~ 1.5T)
        adaptive_temp = self.T * (0.5 + complexity)
        return adaptive_temp

    def forward(self, f, label, input_index):
        n, _ = f.size()
        f_trans = self.trans(f)
        device = f.device
        
        # L2归一化
        f_norm = f_trans.norm(dim=-1, p=2, keepdim=True)
        f_normed = f_trans / f_norm
        
        # 更新记忆库
        self.Bank[input_index] = f_normed.detach()
        self.bank_flag[input_index] = 1

        # 获取记忆库标签
        bank_label = self.label_all.to(device)
        
        # 计算软目标
        soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
        
        # 计算所有样本对相似度
        all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
        
        # 自适应温度
        adaptive_T = self.adaptive_temperature(f_normed)
        all_pairs = all_pairs / adaptive_T
        
        # 硬目标掩码
        positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
        positive_mask = positive_mask * self.bank_flag
        
        # 主损失：软对比学习
        if self.symmetric_kl:
            main_loss = self.symmetric_kl_divergence(all_pairs, soft_targets * self.T)
        else:
            # 非对称KL散度
            main_loss = F.kl_div(
                F.log_softmax(all_pairs, dim=-1),
                F.softmax(soft_targets * self.T, dim=-1),
                reduction='batchmean'
            )
        
        # 负样本解耦损失
        neg_loss = torch.tensor(0.0, device=device)
        if self.neg_disentangle:
            # 解耦负样本分布
            neg_soft_targets = self.disentangle_negatives(soft_targets, positive_mask)
            neg_all_pairs = self.disentangle_negatives(F.softmax(all_pairs, dim=-1), positive_mask)
            
            # 负样本对比损失
            neg_loss = - (neg_soft_targets * torch.log(neg_all_pairs + 1e-8)).sum(dim=-1).mean()
        
        # 原型对比损失（保持原有的类别级对比）
        with torch.no_grad():
            for i in range(n):
                cls = label[i].item()
                alpha = self.momentum_dict.get(cls, 0.9)
                self.prototypes[cls] = (
                    alpha * self.prototypes[cls] + (1 - alpha) * f_normed[i]
                )
                self.prototype_counts[cls] += 1

        # 类别级对比
        class_sim_matrix = einsum('c d, n d -> c n', self.prototypes, f_normed)
        class_sim_matrix = class_sim_matrix / self.T
        logits = class_sim_matrix.t()
        class_loss = self.cross_entropy(logits, label)
        
        # 组合损失
        total_loss = main_loss + 0.3 * neg_loss + 0.7 * class_loss
        
        return total_loss

    # 保留原有的难样本挖掘方法作为备选
    def hard_sample_mining_forward(self, f, label, input_index):
        """
        原有的难样本挖掘方法，作为备选方案
        """
        n, _ = f.size()
        f = self.trans(f)
        device = f.device
        f_norm = f.norm(dim=-1, p=2, keepdim=True)
        f_normed = f / f_norm
        self.Bank[input_index] = f_normed.detach()
        self.bank_flag[input_index] = 1

        all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
        bank_label = self.label_all.to(device)
        positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
        negative_mask = (1-positive_mask.float())

        positive_mask = positive_mask * self.bank_flag
        negative_mask = negative_mask * self.bank_flag

        combined_pairs_list = []

        for i in range(n):
            if (positive_mask[i].sum(dim=-1) < self.positive_num) or (negative_mask[i].sum(dim=-1) < self.negative_num):
                continue
            positive_pairs = torch.masked_select(all_pairs[i], mask=positive_mask[i].bool()).view(-1)
            positive_pairs_hard = positive_pairs.sort(dim=-1, descending=False)[0][:self.positive_num].view(1, self.positive_num, 1)

            negative_pairs = torch.masked_select(all_pairs[i], mask=negative_mask[i].bool()).view(-1)
            negative_pairs_hard = negative_pairs.sort(dim=-1, descending=True)[0][:self.negative_num].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

            idx = random.sample(list(range(len(negative_pairs))), k=self.negative_num)
            negative_pairs_random = negative_pairs[idx].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

            combined_pairs_hard2hard = torch.cat([positive_pairs_hard, negative_pairs_hard], -1).view(self.positive_num, -1)
            combined_pairs_hard2random = torch.cat([positive_pairs_hard, negative_pairs_random], -1).view(self.positive_num, -1)
            combined_pairs = torch.cat([combined_pairs_hard2hard, combined_pairs_hard2random], 0)
            combined_pairs_list.append((combined_pairs))

        if len(combined_pairs_list) == 0:
            return torch.zeros(1, device=f.device)

        combined_pairs = torch.cat(combined_pairs_list, 0)
        combined_label = torch.zeros(combined_pairs.size(0), device=f.device).long()
        loss = self.cross_entropy(combined_pairs/self.T, combined_label)
        
        return loss