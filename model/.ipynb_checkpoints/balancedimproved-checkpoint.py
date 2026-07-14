from importlib_metadata import requires
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
import math
import random
import numpy as np

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

class BalancedSoftInfoNCEGraph(nn.Module):
    def __init__(self, in_channels=128, out_channels=256, mem_size=256, 
                 positive_num=64, negative_num=128, T=1.6, class_num=4, label_all=[],
                 soft_alpha=0.8, neg_disentangle=True, symmetric_kl=True):
        super(BalancedSoftInfoNCEGraph, self).__init__()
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
        # 确保label_all是torch张量
        self.label_all = torch.from_numpy(np.array(label_all)).long()  # 明确指定为long类型
        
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
        
        # 类别平衡相关参数
        self.class_distribution = None
        self.class_weights = None
        
        # 动态动量策略 - 基于类别频率
        self.base_momentum = 0.85
        self.momentum_adjustment = 0.15  # 动量调整幅度
        
        # 初始化类别分布（修复后的版本）
        self._safe_update_class_distribution()

    def _safe_update_class_distribution(self):
        """安全的类别分布更新，处理各种数据类型问题"""
        if len(self.label_all) == 0:
            self.class_distribution = torch.ones(self.class_num)
            self.class_weights = torch.ones(self.class_num)
            return
            
        try:
            # 确保使用正确的数据类型
            unique, counts = torch.unique(self.label_all, return_counts=True)
            
            # 确保unique是long类型
            unique = unique.long()
            
            self.class_distribution = torch.zeros(self.class_num)
            
            # 安全地分配值
            valid_mask = (unique >= 0) & (unique < self.class_num)
            if valid_mask.any():
                valid_unique = unique[valid_mask]
                valid_counts = counts[valid_mask]
                self.class_distribution[valid_unique] = valid_counts.float()
            
            # 计算逆频率权重（平衡权重）
            total_samples = self.class_distribution.sum()
            if total_samples > 0:
                self.class_weights = total_samples / (self.class_num * self.class_distribution + 1e-8)
                
                # 归一化权重到合理范围 [0.5, 2.0]
                min_weight, max_weight = self.class_weights.min(), self.class_weights.max()
                if max_weight > min_weight:  # 避免除零
                    self.class_weights = 0.5 + 1.5 * (self.class_weights - min_weight) / (max_weight - min_weight)
                else:
                    self.class_weights = torch.ones_like(self.class_weights)
            else:
                self.class_weights = torch.ones(self.class_num)
                
        except Exception as e:
            print(f"类别分布更新失败: {e}")
            # 回退到均匀分布
            self.class_distribution = torch.ones(self.class_num)
            self.class_weights = torch.ones(self.class_num)

    def update_class_distribution(self):
        """更新类别分布统计 - 公开方法"""
        self._safe_update_class_distribution()

    def compute_dynamic_momentum(self, cls):
        """根据类别频率动态调整动量"""
        if self.class_distribution is None:
            return self.base_momentum
            
        # 小类别使用更小的动量（更快更新），大类别使用更大的动量（更稳定）
        if self.class_distribution.sum() > 0:
            cls_freq = self.class_distribution[cls] / self.class_distribution.sum()
        else:
            cls_freq = 1.0 / self.class_num
            
        # 频率越低，动量越小（更新越快）
        dynamic_momentum = self.base_momentum - self.momentum_adjustment * (1 - cls_freq)
        
        # 限制在合理范围内
        return max(0.6, min(0.95, dynamic_momentum))

    def compute_balanced_soft_targets(self, f_normed, label, bank_label):
        """
        平衡的软目标计算：考虑类别不平衡
        """
        n = f_normed.size(0)
        device = f_normed.device
        
        # 将类别权重转移到设备
        if self.class_weights is not None:
            class_weights = self.class_weights.to(device)
        else:
            class_weights = torch.ones(self.class_num, device=device)
        
        # 构建软目标分布 [n, mem_size]
        soft_targets = torch.zeros(n, self.mem_size, device=device)
        
        # 将当前batch特征和记忆库特征拼接
        all_features = torch.cat([self.Bank, f_normed], dim=0)  # [mem_size + n, D]
        all_labels = torch.cat([bank_label, label], dim=0)      # [mem_size + n]
        all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)
        
        for i in range(n):
            current_feature = f_normed[i]
            current_label = label[i]
            current_weight = class_weights[current_label] if current_label < len(class_weights) else 1.0
            
            # 动态调整参数：小类别使用更强的软目标
            dynamic_alpha = min(self.soft_alpha * current_weight, 0.95)
            dynamic_threshold = 0.02 / current_weight  # 小类别使用更宽松的阈值
            
            # 找到所有同类别样本（包括当前batch和记忆库）
            same_class_mask = (all_labels == current_label) & (all_flags.bool())
            same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
            
            if len(same_class_indices) == 0:
                # 如果没有同类别样本，回退到硬目标
                hard_target = (bank_label == current_label).float()
                soft_targets[i] = hard_target
                continue
            
            # 计算与所有同类别样本的相似度
            similarities = einsum('d, nd -> n', current_feature, all_features[same_class_indices])
            
            # 使用较低温度获得更尖锐的分布
            intra_class_dist = F.softmax(similarities / 0.05, dim=0)
            
            # 构建软目标：使用动态阈值保留显著相似的样本
            significant_mask = intra_class_dist > dynamic_threshold
            
            if significant_mask.sum() > 0:
                significant_indices = same_class_indices[significant_mask]
                significant_weights = intra_class_dist[significant_mask]
                
                # 归一化显著样本的权重
                significant_weights = significant_weights / significant_weights.sum()
                
                # 只将记忆库部分的权重分配到软目标中
                memory_mask = significant_indices < self.mem_size
                memory_indices = significant_indices[memory_mask]
                memory_weights = significant_weights[memory_mask]
                
                if len(memory_indices) > 0:
                    soft_targets[i, memory_indices] = memory_weights * dynamic_alpha
            
            # 保持基础的正样本权重（只针对记忆库）
            memory_pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
            if len(memory_pos_indices) > 0:
                soft_targets[i, memory_pos_indices] += (1 - dynamic_alpha) / len(memory_pos_indices)
        
        return soft_targets

    def update_balanced_memory_bank(self, f_normed, label, input_index):
     
        """平衡更新记忆库，防止多数类主导"""
        input_index = input_index.to(f_normed.device)
        n = f_normed.size(0)
        device = f_normed.device
        
        # 统计当前batch的类别分布
        unique, counts = torch.unique(label, return_counts=True)
        
        # 计算每个类别在记忆库中的目标比例（均匀分布）
        target_ratio = 1.0 / self.class_num
        
        for cls in unique:
            cls_mask = (label == cls)
            cls_samples = f_normed[cls_mask]
            cls_indices = input_index[cls_mask]
            
            # 计算该类在记忆库中的目标数量
            target_count = int(self.mem_size * target_ratio)
            
            # 如果当前类别样本过多，随机选择部分更新
            if len(cls_samples) > target_count:
                selected_idx = torch.randperm(len(cls_samples))[:target_count]
                cls_samples = cls_samples[selected_idx]
                cls_indices = cls_indices[selected_idx]
            
            # 更新记忆库
            if len(cls_samples) > 0:
                self.Bank[cls_indices] = cls_samples.detach()
                self.bank_flag[cls_indices] = 1
        
        # 更新类别分布统计
        self.update_class_distribution()

    def disentangle_negatives(self, distribution, positive_mask):
        """
        负样本解耦：去除正样本后重新归一化负样本分布
        修复版本：确保所有样本的负样本数量一致
        """
        B, N = distribution.shape
        device = distribution.device
        
        # 找出最大负样本数量
        max_neg_count = 0
        for i in range(B):
            neg_mask = ~positive_mask[i].bool()
            max_neg_count = max(max_neg_count, neg_mask.sum().item())
        
        # 如果最大负样本数量为0，返回空张量
        if max_neg_count == 0:
            return torch.zeros(B, 0, device=device), torch.zeros(B, 0, device=device, dtype=torch.bool)
        
        # 初始化输出张量
        neg_distributions = torch.zeros(B, max_neg_count, device=device)
        neg_masks = torch.zeros(B, max_neg_count, device=device, dtype=torch.bool)
        
        for i in range(B):
            # 创建负样本掩码
            neg_mask = ~positive_mask[i].bool()
            neg_indices = neg_mask.nonzero(as_tuple=True)[0]
            
            if len(neg_indices) == 0:
                continue
                
            # 提取负样本概率
            neg_probs = distribution[i][neg_indices]
            
            # 重新归一化
            neg_probs = neg_probs / (neg_probs.sum() + 1e-8)
            
            # 填充到固定大小
            current_neg_count = len(neg_probs)
            neg_distributions[i, :current_neg_count] = neg_probs
            neg_masks[i, :current_neg_count] = True
        
        return neg_distributions, neg_masks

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
        
        # 平衡更新记忆库（替换原来的简单更新）
        self.update_balanced_memory_bank(f_normed, label, input_index)

        # 获取记忆库标签
        bank_label = self.label_all.to(device)
        
        # 计算平衡的软目标
        soft_targets = self.compute_balanced_soft_targets(f_normed, label, bank_label)
        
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
        if self.neg_disentangle and n > 0:
            try:
                # 解耦负样本分布
                neg_soft_targets, neg_targets_mask = self.disentangle_negatives(soft_targets, positive_mask)
                neg_all_pairs, neg_pairs_mask = self.disentangle_negatives(F.softmax(all_pairs, dim=-1), positive_mask)
                
                # 只计算有效的负样本
                if neg_soft_targets.size(1) > 0 and neg_all_pairs.size(1) > 0:
                    # 确保两个mask相同
                    valid_mask = neg_targets_mask & neg_pairs_mask
                    
                    if valid_mask.any():
                        # 应用mask并计算损失
                        masked_neg_soft_targets = neg_soft_targets[valid_mask]
                        masked_neg_all_pairs = neg_all_pairs[valid_mask]
                        
                        neg_loss = - (masked_neg_soft_targets * torch.log(masked_neg_all_pairs + 1e-8)).sum() / valid_mask.sum()
            except Exception as e:
                print(f"负样本解耦失败: {e}")
                neg_loss = torch.tensor(0.0, device=device)
        
        # 原型对比损失 - 使用动态动量
        with torch.no_grad():
            for i in range(n):
                cls = label[i].item()
                dynamic_momentum = self.compute_dynamic_momentum(cls)
                self.prototypes[cls] = (
                    dynamic_momentum * self.prototypes[cls] + (1 - dynamic_momentum) * f_normed[i]
                )
                self.prototype_counts[cls] += 1

        # 类别级对比 - 使用类别权重
        class_sim_matrix = einsum('c d, n d -> c n', self.prototypes, f_normed)
        class_sim_matrix = class_sim_matrix / self.T
        logits = class_sim_matrix.t()
        
        # 使用加权的交叉熵损失
        if self.class_weights is not None:
            weight_tensor = self.class_weights.to(device)
            class_loss = F.cross_entropy(logits, label, weight=weight_tensor)
        else:
            class_loss = self.cross_entropy(logits, label)
        
        # 组合损失 - 考虑类别平衡
        total_loss = main_loss + 0.3 * neg_loss + 0.7 * class_loss
        
        return total_loss

    def get_class_balance_info(self):
        """获取类别平衡信息（用于监控）"""
        if self.class_distribution is None:
            return "Class distribution not initialized"
        
        info = "Class Distribution:\n"
        for cls in range(self.class_num):
            count = self.class_distribution[cls].item()
            weight = self.class_weights[cls].item() if self.class_weights is not None else 1.0
            info += f"Class {cls}: Count={count}, Weight={weight:.3f}\n"
        
        return info

    def hard_sample_mining_forward(self, f, label, input_index):
        """
        原有的难样本挖掘方法，作为备选方案
        """
        n, _ = f.size()
        f = self.trans(f)
        device = f.device
        f_norm = f.norm(dim=-1, p=2, keepdim=True)
        f_normed = f / f_norm
        
        # 使用原始的记忆库更新方式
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