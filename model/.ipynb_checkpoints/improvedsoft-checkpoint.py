# from importlib_metadata import requires
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import einsum
# import math
# import random
# import numpy as np

# def mixup_data(x, y, alpha=0.2):
#     lam = np.random.beta(alpha, alpha)
#     batch_size = x.size(0)
#     index = torch.randperm(batch_size).to(x.device)
#     mixed_x = lam * x + (1 - lam) * x[index]
#     y_a, y_b = y, y[index]
#     return mixed_x, y_a, y_b, lam

# class ImprovedSoftInfoNCEGraph(nn.Module):
#     def __init__(self, in_channels=128, out_channels=256, mem_size=256, 
#                  positive_num=64, negative_num=128, T=1.5, class_num=4, label_all=[],
#                  soft_alpha=0.8, neg_disentangle=True, symmetric_kl=True):
#         super(ImprovedSoftInfoNCEGraph, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.mem_size = mem_size
#         self.positive_num = positive_num
#         self.negative_num = negative_num
#         self.T = T
#         self.class_num = class_num
        
#         # SoftCLIP 参数
#         self.soft_alpha = soft_alpha  # 软化程度控制
#         self.neg_disentangle = neg_disentangle  # 是否使用负样本解耦
#         self.symmetric_kl = symmetric_kl  # 是否使用对称KL散度
        
#         # 特征变换
#         self.trans = nn.Linear(in_channels, out_channels)
#         self.Bank = nn.Parameter(
#             torch.zeros((mem_size, out_channels)), requires_grad=False
#         )
#         self.label_all = torch.from_numpy(np.array(label_all))
        
#         # 初始化
#         nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
#         nn.init.zeros_(self.trans.bias)
        
#         self.bank_flag = nn.Parameter(
#             torch.zeros(len(self.label_all)), requires_grad=False
#         ) 
        
#         # 损失函数
#         self.cross_entropy = nn.CrossEntropyLoss()
        
#         # 原型网络
#         self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
#         self.prototype_counts = torch.zeros(class_num)
        
#         # 自适应温度网络
#         self.temp_net = nn.Sequential(
#             nn.Linear(out_channels, 64),
#             nn.ReLU(),
#             nn.Linear(64, 1),
#             nn.Sigmoid()
#         )
        
#         # 类别感知动量
#         self.momentum_dict = {3: 0.7, 2: 0.8, 1: 0.85, 0: 0.9}

#     def compute_soft_targets(self, f_normed, label, bank_label):
#         """
#         改进的软目标计算：充分利用当前batch的特征
#         """
#         n = f_normed.size(0)
#         device = f_normed.device
        
#         # 构建软目标分布 [n, mem_size]
#         soft_targets = torch.zeros(n, self.mem_size, device=device)
        
#         # 将当前batch特征和记忆库特征拼接
#         all_features = torch.cat([self.Bank, f_normed], dim=0)  # [mem_size + n, D]
#         all_labels = torch.cat([bank_label, label], dim=0)      # [mem_size + n]
#         all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)
        
#         for i in range(n):
#             current_feature = f_normed[i]
#             current_label = label[i]
            
#             # 找到所有同类别样本（包括当前batch和记忆库）
#             same_class_mask = (all_labels == current_label) & (all_flags.bool())
#             same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
            
#             if len(same_class_indices) == 0:
#                 # 如果没有同类别样本，回退到硬目标
#                 hard_target = (bank_label == current_label).float()
#                 soft_targets[i] = hard_target
#                 continue
            
#             # 计算与所有同类别样本的相似度
#             similarities = einsum('d, nd -> n', current_feature, all_features[same_class_indices])
            
#             # 使用较低温度获得更尖锐的分布
#             intra_class_dist = F.softmax(similarities / 0.05, dim=0)
#             # intra_class_dist = F.softmax(similarities, dim=0)
            
# #             sim_std = similarities.std().clamp(min=0.01)  # 防止为0
# #             intra_temp = sim_std * 0.5  # 温度与标准差成正比：越分散，温度越高
        
# #         # 使用自适应温度获得更合理的分布
# #             intra_class_dist = F.softmax(similarities / intra_temp, dim=0)

#             # sorted_sim = similarities.sort(descending=True)[0]
#             # top3_ratio = (sorted_sim[0] - sorted_sim[2]) / (sorted_sim[0] + 1e-8)
#             # intra_temp = 0.02 + 0.1 * (1 - top3_ratio)
#             # intra_class_dist = F.softmax(similarities / intra_temp, dim=0)
            
#             # 构建软目标：只保留显著相似的样本
#             threshold = 0.02  # 只保留权重大于2%的样本
#             significant_mask = intra_class_dist > threshold
            
#             if significant_mask.sum() > 0:
#                 significant_indices = same_class_indices[significant_mask]
#                 significant_weights = intra_class_dist[significant_mask]
                
#                 # 归一化显著样本的权重
#                 significant_weights = significant_weights / significant_weights.sum()
                
#                 # 只将记忆库部分的权重分配到软目标中
#                 memory_mask = significant_indices < self.mem_size
#                 memory_indices = significant_indices[memory_mask]
#                 memory_weights = significant_weights[memory_mask]
                
#                 if len(memory_indices) > 0:
#                     soft_targets[i, memory_indices] = memory_weights * self.soft_alpha
            
#             # 保持基础的正样本权重（只针对记忆库）
#             memory_pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
#             if len(memory_pos_indices) > 0:
#                 soft_targets[i, memory_pos_indices] += (1 - self.soft_alpha) / len(memory_pos_indices)
        
#         return soft_targets
# #         def compute_soft_targets(self, f_normed, label, bank_label):
        
# #     # """
# #     # 改进的软目标计算：
# #     # - 使用自适应温度（基于类内相似度标准差）
# #     # - 完全去除硬阈值，采用软加权（soft weighting）机制
# #     # - 更鲁棒、更优雅、无需调参
# #     # """
# #             n = f_normed.size(0)
# #             device = f_normed.device
    
# #     # 构建软目标分布 [n, mem_size]
# #             soft_targets = torch.zeros(n, self.mem_size, device=device)
    
# #     # 将当前batch特征和记忆库特征拼接
# #             all_features = torch.cat([self.Bank, f_normed], dim=0)  # [mem_size + n, D]
# #             all_labels = torch.cat([bank_label, label], dim=0)      # [mem_size + n]
# #             all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)
    
# #             for i in range(n):
# #                 current_feature = f_normed[i]
# #                 current_label = label[i]
        
# #         # 找到所有同类别样本（包括当前batch和记忆库）
# #                 same_class_mask = (all_labels == current_label) & (all_flags.bool())
# #                 same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
        
# #                 if len(same_class_indices) == 0:
# #             # 如果没有同类别样本，回退到硬目标
# #                     hard_target = (bank_label == current_label).float()
# #                     soft_targets[i] = hard_target
# #                     continue
        
# #         # 计算与所有同类别样本的相似度
# #                 similarities = einsum('d, nd -> n', current_feature, all_features[same_class_indices])
        
# #         # ✅ 自适应温度：基于类内相似度的标准差
# #                 sim_std = similarities.std().clamp(min=0.01)  # 防止为0
# #                 intra_temp = sim_std * 0.5  # 温度与标准差成正比
        
# #         # 使用自适应温度获得更合理的分布
# #                 intra_class_dist = F.softmax(similarities / intra_temp, dim=0)
# #         # 归一化权重
# #                 intra_class_dist = intra_class_dist / (intra_class_dist.sum() + 1e-8)
        
# #         # ✅ 软加权机制：不再使用 threshold 截断
# #         # 直接使用 softmax 权重作为“重要性”分数
# #                 significant_indices = same_class_indices
# #                 significant_weights = intra_class_dist
        
# #         # 只将记忆库部分的权重分配到软目标中
# #                 memory_mask = significant_indices < self.mem_size
# #                 memory_indices = significant_indices[memory_mask]
# #                 memory_weights = significant_weights[memory_mask]
        
# #                 if len(memory_indices) > 0:
# #                     soft_targets[i, memory_indices] = memory_weights * self.soft_alpha
        
# #         # ✅ 保持基础的正样本权重（防止稀疏性崩溃）
# #         # 这是对 soft_alpha 的补充，确保即使 soft_alpha 小也有监督信号
# #                 memory_pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
# #                 if len(memory_pos_indices) > 0:
# #                     base_weight = (1 - self.soft_alpha) / len(memory_pos_indices)
# #                     soft_targets[i, memory_pos_indices] += base_weight

# #             return soft_targets









#     def disentangle_negatives(self, distribution, positive_mask):
#         """
#         负样本解耦：去除正样本后重新归一化负样本分布
#         修复版本：确保所有样本的负样本数量一致
#         """
#         B, N = distribution.shape
#         device = distribution.device
        
#         # 找出最大负样本数量
#         max_neg_count = 0
#         for i in range(B):
#             neg_mask = ~positive_mask[i].bool()
#             max_neg_count = max(max_neg_count, neg_mask.sum().item())
        
#         # 如果最大负样本数量为0，返回空张量
#         if max_neg_count == 0:
#             return torch.zeros(B, 0, device=device), torch.zeros(B, 0, device=device, dtype=torch.bool)
        
#         # 初始化输出张量
#         neg_distributions = torch.zeros(B, max_neg_count, device=device)
#         neg_masks = torch.zeros(B, max_neg_count, device=device, dtype=torch.bool)
        
#         for i in range(B):
#             # 创建负样本掩码
#             neg_mask = ~positive_mask[i].bool()
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]
            
#             if len(neg_indices) == 0:
#                 continue
                
#             # 提取负样本概率
#             neg_probs = distribution[i][neg_indices]
            
#             # 重新归一化
#             neg_probs = neg_probs / (neg_probs.sum() + 1e-8)
            
#             # 填充到固定大小
#             current_neg_count = len(neg_probs)
#             neg_distributions[i, :current_neg_count] = neg_probs
#             neg_masks[i, :current_neg_count] = True
        
#         return neg_distributions, neg_masks

#     def symmetric_kl_divergence(self, p_logits, q_logits):
#         """
#         对称KL散度损失
#         """
#         p_dist = F.log_softmax(p_logits, dim=-1)
#         q_dist = F.softmax(q_logits, dim=-1)
        
#         kl_pq = F.kl_div(p_dist, q_dist, reduction='batchmean')
#         kl_qp = F.kl_div(F.log_softmax(q_logits, dim=-1), F.softmax(p_logits, dim=-1), 
#                         reduction='batchmean')
        
#         return (kl_pq + kl_qp) / 2

#     def adaptive_temperature(self, features):
#         """
#         自适应温度：基于特征复杂度调整温度参数
#         """
#         feature_variance = features.var(dim=1, keepdim=True)
#         complexity = torch.sigmoid(feature_variance * 10)  # 放大特征方差的影响
        
#         # 基础温度 + 复杂度调整 (0.5T ~ 1.5T)
#         adaptive_temp = self.T * (0.5 + complexity)
#         return adaptive_temp

#     def forward(self, f, label, input_index):
#         n, _ = f.size()
#         f_trans = self.trans(f)
#         device = f.device
        
#         # L2归一化
#         f_norm = f_trans.norm(dim=-1, p=2, keepdim=True)
#         f_normed = f_trans / f_norm
        
#         # 更新记忆库
#         self.Bank[input_index] = f_normed.detach()
#         self.bank_flag[input_index] = 1

#         # 获取记忆库标签
#         bank_label = self.label_all.to(device)
        
#         # 计算改进的软目标
#         soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
        
#         # 计算所有样本对相似度
#         all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
        
#         # 自适应温度
#         adaptive_T = self.adaptive_temperature(f_normed)
#         all_pairs = all_pairs / adaptive_T
        
#         # 硬目标掩码
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         positive_mask = positive_mask * self.bank_flag
        
#         # 主损失：软对比学习
#         if self.symmetric_kl:
#             main_loss = self.symmetric_kl_divergence(all_pairs, soft_targets * self.T)
#         else:
#             # 非对称KL散度
#             main_loss = F.kl_div(
#                 F.log_softmax(all_pairs, dim=-1),
#                 F.softmax(soft_targets * self.T, dim=-1),
#                 reduction='batchmean'
#             )
        
#         # 负样本解耦损失
#         neg_loss = torch.tensor(0.0, device=device)
#         if self.neg_disentangle and n > 0:
#             try:
#                 # 解耦负样本分布
#                 neg_soft_targets, neg_targets_mask = self.disentangle_negatives(soft_targets, positive_mask)
#                 neg_all_pairs, neg_pairs_mask = self.disentangle_negatives(F.softmax(all_pairs, dim=-1), positive_mask)
                
#                 # 只计算有效的负样本
#                 if neg_soft_targets.size(1) > 0 and neg_all_pairs.size(1) > 0:
#                     # 确保两个mask相同
#                     valid_mask = neg_targets_mask & neg_pairs_mask
                    
#                     if valid_mask.any():
#                         # 应用mask并计算损失
#                         masked_neg_soft_targets = neg_soft_targets[valid_mask]
#                         masked_neg_all_pairs = neg_all_pairs[valid_mask]
                        
#                         neg_loss = - (masked_neg_soft_targets * torch.log(masked_neg_all_pairs + 1e-8)).sum() / valid_mask.sum()
#             except Exception as e:
#                 print(f"负样本解耦失败: {e}")
#                 neg_loss = torch.tensor(0.0, device=device)
        
#         # 原型对比损失
#         with torch.no_grad():
#             for i in range(n):
#                 cls = label[i].item()
#                 alpha = self.momentum_dict.get(cls, 0.9)
#                 self.prototypes[cls] = (
#                     alpha * self.prototypes[cls] + (1 - alpha) * f_normed[i]
#                 )
#                 self.prototype_counts[cls] += 1

#         # 类别级对比
#         class_sim_matrix = einsum('c d, n d -> c n', self.prototypes, f_normed)
#         class_sim_matrix = class_sim_matrix / self.T
#         logits = class_sim_matrix.t()
#         class_loss = self.cross_entropy(logits, label)
        
#         # 组合损失
#         total_loss = main_loss + 0.3 * neg_loss + 0.7 * class_loss
#         # total_loss = main_loss + neg_loss + class_loss
#         # total_loss = main_loss + neg_loss 
#         # total_loss = main_loss 
#         # total_loss = main_loss + class_loss
#         # total_loss = main_loss + 0.5 * neg_loss + 0.5 * class_loss
        
#         return total_loss

#     def hard_sample_mining_forward(self, f, label, input_index):
#         """
#         原有的难样本挖掘方法，作为备选方案
#         """
#         n, _ = f.size()
#         f = self.trans(f)
#         device = f.device
#         f_norm = f.norm(dim=-1, p=2, keepdim=True)
#         f_normed = f / f_norm
#         self.Bank[input_index] = f_normed.detach()
#         self.bank_flag[input_index] = 1

#         all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
#         bank_label = self.label_all.to(device)
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         negative_mask = (1-positive_mask.float())

#         positive_mask = positive_mask * self.bank_flag
#         negative_mask = negative_mask * self.bank_flag

#         combined_pairs_list = []

#         for i in range(n):
#             if (positive_mask[i].sum(dim=-1) < self.positive_num) or (negative_mask[i].sum(dim=-1) < self.negative_num):
#                 continue
#             positive_pairs = torch.masked_select(all_pairs[i], mask=positive_mask[i].bool()).view(-1)
#             positive_pairs_hard = positive_pairs.sort(dim=-1, descending=False)[0][:self.positive_num].view(1, self.positive_num, 1)

#             negative_pairs = torch.masked_select(all_pairs[i], mask=negative_mask[i].bool()).view(-1)
#             negative_pairs_hard = negative_pairs.sort(dim=-1, descending=True)[0][:self.negative_num].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             idx = random.sample(list(range(len(negative_pairs))), k=self.negative_num)
#             negative_pairs_random = negative_pairs[idx].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             combined_pairs_hard2hard = torch.cat([positive_pairs_hard, negative_pairs_hard], -1).view(self.positive_num, -1)
#             combined_pairs_hard2random = torch.cat([positive_pairs_hard, negative_pairs_random], -1).view(self.positive_num, -1)
#             combined_pairs = torch.cat([combined_pairs_hard2hard, combined_pairs_hard2random], 0)
#             combined_pairs_list.append((combined_pairs))

#         if len(combined_pairs_list) == 0:
#             return torch.zeros(1, device=f.device)

#         combined_pairs = torch.cat(combined_pairs_list, 0)
#         combined_label = torch.zeros(combined_pairs.size(0), device=f.device).long()
#         loss = self.cross_entropy(combined_pairs/self.T, combined_label)
        
#         return loss
    
    
    
    
    
    
    
    
    
# from importlib_metadata import requires
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import einsum
# import math
# import random
# import numpy as np

# def mixup_data(x, y, alpha=0.2):
#     lam = np.random.beta(alpha, alpha)
#     batch_size = x.size(0)
#     index = torch.randperm(batch_size).to(x.device)
#     mixed_x = lam * x + (1 - lam) * x[index]
#     y_a, y_b = y, y[index]
#     return mixed_x, y_a, y_b, lam

# class ImprovedSoftInfoNCEGraph(nn.Module):
#     def __init__(self, in_channels=128, out_channels=256, mem_size=256, 
#                  positive_num=64, negative_num=128, T=1.5, class_num=4, label_all=[],
#                  soft_alpha=0.8, neg_disentangle=True, symmetric_kl=True):
#         super(ImprovedSoftInfoNCEGraph, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.mem_size = mem_size
#         self.positive_num = positive_num
#         self.negative_num = negative_num
#         self.T = T
#         self.class_num = class_num
        
#         # SoftCLIP 参数
#         self.soft_alpha = soft_alpha  # 软化程度控制
#         self.neg_disentangle = neg_disentangle  # 是否使用负样本解耦
#         self.symmetric_kl = symmetric_kl  # 是否使用对称KL散度
        
#         # 特征变换
#         self.trans = nn.Linear(in_channels, out_channels)
#         self.Bank = nn.Parameter(
#             torch.zeros((mem_size, out_channels)), requires_grad=False
#         )
#         self.label_all = torch.from_numpy(np.array(label_all))
        
#         # 初始化
#         nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
#         nn.init.zeros_(self.trans.bias)
        
#         self.bank_flag = nn.Parameter(
#             torch.zeros(len(self.label_all)), requires_grad=False
#         ) 
        
#         # 损失函数
#         self.cross_entropy = nn.CrossEntropyLoss()
        
#         # 自适应温度网络
#         self.temp_net = nn.Sequential(
#             nn.Linear(out_channels, 64),
#             nn.ReLU(),
#             nn.Linear(64, 1),
#             nn.Sigmoid()
#         )

#     def compute_soft_targets(self, f_normed, label, bank_label):
#         """
#         改进的软目标计算：充分利用当前batch的特征
#         """
#         n = f_normed.size(0)
#         device = f_normed.device
        
#         # 构建软目标分布 [n, mem_size]
#         soft_targets = torch.zeros(n, self.mem_size, device=device)
        
#         # 将当前batch特征和记忆库特征拼接
#         all_features = torch.cat([self.Bank, f_normed], dim=0)  # [mem_size + n, D]
#         all_labels = torch.cat([bank_label, label], dim=0)      # [mem_size + n]
#         all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)
        
#         for i in range(n):
#             current_feature = f_normed[i]
#             current_label = label[i]
            
#             # 找到所有同类别样本（包括当前batch和记忆库）
#             same_class_mask = (all_labels == current_label) & (all_flags.bool())
#             same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
            
#             if len(same_class_indices) == 0:
#                 # 如果没有同类别样本，回退到硬目标
#                 hard_target = (bank_label == current_label).float()
#                 soft_targets[i] = hard_target
#                 continue
            
#             # 计算与所有同类别样本的相似度
#             similarities = einsum('d, nd -> n', current_feature, all_features[same_class_indices])
            
#             # 使用较低温度获得更尖锐的分布
#             intra_class_dist = F.softmax(similarities / 0.05, dim=0)   ###原0.05
            
#             # 构建软目标：只保留显著相似的样本
#             threshold = 0.02  # 只保留权重大于2%的样本
#             significant_mask = intra_class_dist > threshold
            
#             if significant_mask.sum() > 0:
#                 significant_indices = same_class_indices[significant_mask]
#                 significant_weights = intra_class_dist[significant_mask]
                
#                 # 归一化显著样本的权重
#                 significant_weights = significant_weights / significant_weights.sum()
                
#                 # 只将记忆库部分的权重分配到软目标中
#                 memory_mask = significant_indices < self.mem_size
#                 memory_indices = significant_indices[memory_mask]
#                 memory_weights = significant_weights[memory_mask]
                
#                 if len(memory_indices) > 0:
#                     soft_targets[i, memory_indices] = memory_weights * self.soft_alpha
            
#             # 保持基础的正样本权重（只针对记忆库）
#             memory_pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
#             if len(memory_pos_indices) > 0:
#                 soft_targets[i, memory_pos_indices] += (1 - self.soft_alpha) / len(memory_pos_indices)
        
#         return soft_targets

#     def disentangle_negatives(self, distribution, positive_mask):
#         """
#         负样本解耦：去除正样本后重新归一化负样本分布
#         修复版本：确保所有样本的负样本数量一致
#         """
#         B, N = distribution.shape
#         device = distribution.device
        
#         # 找出最大负样本数量
#         max_neg_count = 0
#         for i in range(B):
#             neg_mask = ~positive_mask[i].bool()
#             max_neg_count = max(max_neg_count, neg_mask.sum().item())
        
#         # 如果最大负样本数量为0，返回空张量
#         if max_neg_count == 0:
#             return torch.zeros(B, 0, device=device), torch.zeros(B, 0, device=device, dtype=torch.bool)
        
#         # 初始化输出张量
#         neg_distributions = torch.zeros(B, max_neg_count, device=device)
#         neg_masks = torch.zeros(B, max_neg_count, device=device, dtype=torch.bool)
        
#         for i in range(B):
#             # 创建负样本掩码
#             neg_mask = ~positive_mask[i].bool()
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]
            
#             if len(neg_indices) == 0:
#                 continue
                
#             # 提取负样本概率
#             neg_probs = distribution[i][neg_indices]
            
#             # 重新归一化
#             neg_probs = neg_probs / (neg_probs.sum() + 1e-8)
            
#             # 填充到固定大小
#             current_neg_count = len(neg_probs)
#             neg_distributions[i, :current_neg_count] = neg_probs
#             neg_masks[i, :current_neg_count] = True
        
#         return neg_distributions, neg_masks

#     def symmetric_kl_divergence(self, p_logits, q_logits):
#         """
#         对称KL散度损失
#         """
#         p_dist = F.log_softmax(p_logits, dim=-1)
#         q_dist = F.softmax(q_logits, dim=-1)
        
#         kl_pq = F.kl_div(p_dist, q_dist, reduction='batchmean')
#         kl_qp = F.kl_div(F.log_softmax(q_logits, dim=-1), F.softmax(p_logits, dim=-1), 
#                         reduction='batchmean')
        
#         return (kl_pq + kl_qp) / 2

#     def adaptive_temperature(self, features):
#         """
#         自适应温度：基于特征复杂度调整温度参数
#         """
#         feature_variance = features.var(dim=1, keepdim=True)
#         complexity = torch.sigmoid(feature_variance * 10)  # 放大特征方差的影响
        
#         # 基础温度 + 复杂度调整 (0.5T ~ 1.5T)
#         adaptive_temp = self.T * (0.5 + complexity)
#         return adaptive_temp

#     def compute_instance_level_loss(self, f_normed, label, bank_label, all_pairs):
#         """
#         实例级别的难样本挖掘损失（替换原型对比损失）
#         """
#         n = f_normed.size(0)
#         device = f_normed.device
        
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         negative_mask = (1 - positive_mask.float())

#         positive_mask = positive_mask * self.bank_flag
#         negative_mask = negative_mask * self.bank_flag

#         combined_pairs_list = []

#         for i in range(n):
#             if (positive_mask[i].sum(dim=-1) < self.positive_num) or (negative_mask[i].sum(dim=-1) < self.negative_num):
#                 continue
                
#             # 正样本：选择最难的正样本（相似度最低的）
#             positive_pairs = torch.masked_select(all_pairs[i], mask=positive_mask[i].bool()).view(-1)
#             positive_pairs_hard = positive_pairs.sort(dim=-1, descending=False)[0][:self.positive_num].view(1, self.positive_num, 1)

#             # 负样本：选择最难的负样本（相似度最高的）
#             negative_pairs = torch.masked_select(all_pairs[i], mask=negative_mask[i].bool()).view(-1)
#             negative_pairs_hard = negative_pairs.sort(dim=-1, descending=True)[0][:self.negative_num].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             # 随机负样本
#             idx = random.sample(list(range(len(negative_pairs))), k=self.negative_num)
#             negative_pairs_random = negative_pairs[idx].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             # 构建对比对
#             combined_pairs_hard2hard = torch.cat([positive_pairs_hard, negative_pairs_hard], -1).view(self.positive_num, -1)
#             combined_pairs_hard2random = torch.cat([positive_pairs_hard, negative_pairs_random], -1).view(self.positive_num, -1)
#             combined_pairs = torch.cat([combined_pairs_hard2hard, combined_pairs_hard2random], 0)
#             combined_pairs_list.append((combined_pairs))

#         if len(combined_pairs_list) == 0:
#             return torch.zeros(1, device=device)

#         combined_pairs = torch.cat(combined_pairs_list, 0)
#         combined_label = torch.zeros(combined_pairs.size(0), device=device).long()
#         instance_loss = self.cross_entropy(combined_pairs / self.T, combined_label)
        
#         return instance_loss

#     def forward(self, f, label, input_index):
#         n, _ = f.size()
#         f_trans = self.trans(f)
#         device = f.device
        
#         # L2归一化
#         f_norm = f_trans.norm(dim=-1, p=2, keepdim=True)
#         f_normed = f_trans / f_norm
        
#         # 更新记忆库
#         self.Bank[input_index] = f_normed.detach()
#         self.bank_flag[input_index] = 1

#         # 获取记忆库标签
#         bank_label = self.label_all.to(device)
        
#         # 计算改进的软目标
#         soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
        
#         # 计算所有样本对相似度
#         all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
        
#         # 自适应温度
#         adaptive_T = self.adaptive_temperature(f_normed)
#         all_pairs_scaled = all_pairs / adaptive_T
        
#         # 硬目标掩码
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         positive_mask = positive_mask * self.bank_flag
        
#         # 主损失：软对比学习
#         if self.symmetric_kl:
#             main_loss = self.symmetric_kl_divergence(all_pairs_scaled, soft_targets * self.T)
#         else:
#             # 非对称KL散度
#             main_loss = F.kl_div(
#                 F.log_softmax(all_pairs_scaled, dim=-1),
#                 F.softmax(soft_targets * self.T, dim=-1),
#                 reduction='batchmean'
#             )
        
#         # 负样本解耦损失
#         neg_loss = torch.tensor(0.0, device=device)
#         if self.neg_disentangle and n > 0:
#             try:
#                 # 解耦负样本分布
#                 neg_soft_targets, neg_targets_mask = self.disentangle_negatives(soft_targets, positive_mask)
#                 neg_all_pairs, neg_pairs_mask = self.disentangle_negatives(F.softmax(all_pairs_scaled, dim=-1), positive_mask)
                
#                 # 只计算有效的负样本
#                 if neg_soft_targets.size(1) > 0 and neg_all_pairs.size(1) > 0:
#                     # 确保两个mask相同
#                     valid_mask = neg_targets_mask & neg_pairs_mask
                    
#                     if valid_mask.any():
#                         # 应用mask并计算损失
#                         masked_neg_soft_targets = neg_soft_targets[valid_mask]
#                         masked_neg_all_pairs = neg_all_pairs[valid_mask]
                        
#                         neg_loss = - (masked_neg_soft_targets * torch.log(masked_neg_all_pairs + 1e-8)).sum() / valid_mask.sum()
#             except Exception as e:
#                 print(f"负样本解耦失败: {e}")
#                 neg_loss = torch.tensor(0.0, device=device)
        
#         # 实例级别对比损失（替换原型对比损失）
#         instance_loss = self.compute_instance_level_loss(f_normed, label, bank_label, all_pairs)
        
#         # 组合损失
#         total_loss = main_loss + 0.3 * neg_loss + 0.7 * instance_loss
#         # total_loss = main_loss + neg_loss +  instance_loss
#         # total_loss = main_loss 
        
#         return total_loss
    
    
    
    
    
    
    
    
    
    
    
# class ImprovedSoftInfoNCEGraph(nn.Module):
#     def __init__(self, in_channels=128, out_channels=256, mem_size=256,
#                  T=1.5, class_num=4, label_all=[], soft_alpha=0.8):
#         super(ImprovedSoftInfoNCEGraph, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.mem_size = mem_size
#         self.T = T
#         self.class_num = class_num
#         self.soft_alpha = soft_alpha  # 控制原型与记忆库的权重

#         # 特征变换
#         self.trans = nn.Linear(in_channels, out_channels)
#         self.Bank = nn.Parameter(torch.zeros(mem_size, out_channels), requires_grad=False)
#         self.label_all = torch.from_numpy(np.array(label_all))

#         # 原型（可学习，但动量更新）
#         self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
#         self.prototype_counts = torch.zeros(class_num)

#         # 初始化
#         nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
#         nn.init.zeros_(self.trans.bias)

#         self.bank_flag = nn.Parameter(torch.zeros(len(self.label_all)), requires_grad=False)

#         # 动量字典（可根据类别调整）
#         self.momentum_dict = {3: 0.7, 2: 0.8, 1: 0.85, 0: 0.9}

#     def update_prototypes(self, f_normed, label):
#         """动量更新类原型"""
#         with torch.no_grad():
#             for i in range(f_normed.size(0)):
#                 cls = label[i].item()
#                 alpha = self.momentum_dict.get(cls, 0.9)
#                 if self.prototype_counts[cls] == 0:
#                     self.prototypes[cls] = f_normed[i]
#                 else:
#                     self.prototypes[cls] = (
#                         alpha * self.prototypes[cls] + (1 - alpha) * f_normed[i]
#                     )
#                 self.prototype_counts[cls] += 1

#     def compute_unified_soft_targets(self, f_normed, label, bank_label):
#         """
#         统一的软目标构造：
#         - 正样本：类原型 + 记忆库同类样本
#         - 负样本：难负样本加权（高相似度者赋予更高权重）
#         """
#         n = f_normed.size(0)
#         device = f_normed.device
#         soft_targets = torch.zeros(n, self.mem_size, device=device)

#         all_features = torch.cat([self.Bank, f_normed], dim=0)
#         all_labels = torch.cat([bank_label, label], dim=0)
#         all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)

#         for i in range(n):
#             current_feature = f_normed[i]
#             current_label = label[i]

#             # ========== 正样本部分 ========== #
#             # 1. 基于类原型的软正样本权重
#             proto_sim = einsum('d, d ->', current_feature, self.prototypes[current_label])
#             # 将原型相似度映射为权重分布（广播到所有同类样本）
#             memory_pos_mask = (bank_label == current_label) & self.bank_flag.bool()
#             pos_indices = memory_pos_mask.nonzero(as_tuple=True)[0]
#             if len(pos_indices) > 0:
#                 # 权重 = 原型相似度 × soft_alpha / 正样本数
#                 proto_weight = self.soft_alpha * torch.sigmoid(proto_sim)
#                 soft_targets[i, pos_indices] = proto_weight / len(pos_indices)

#             # 2. 基于记忆库实例的软正样本权重（补充）
#             same_class_mask = (all_labels == current_label) & all_flags.bool()
#             same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
#             if len(same_class_indices) > 0:
#                 sims = einsum('d, nd -> n', current_feature, all_features[same_class_indices])
#                 inst_weights = F.softmax(sims / 0.05, dim=0)  # 低温度更聚焦
#                 # 只保留记忆库中的同类样本
#                 mem_mask = same_class_indices < self.mem_size
#                 if mem_mask.sum() > 0:
#                     inst_mem_indices = same_class_indices[mem_mask]
#                     inst_mem_weights = inst_weights[mem_mask]
#                     # 加权并归一化后叠加
#                     inst_mem_weights = inst_mem_weights / (inst_mem_weights.sum() + 1e-8)
#                     soft_targets[i, inst_mem_indices] += (1 - self.soft_alpha) * inst_mem_weights

#             # ========== 负样本部分：难样本加权（非惩罚，而是软建模）========== #
#             # 所有负样本：相似度越高，软目标中权重越高（表示“容易混淆”）
#             neg_mask = (bank_label != current_label) & self.bank_flag.bool()
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]
#             if len(neg_indices) > 0:
#                 neg_sims = einsum('d, nd -> n', current_feature, self.Bank[neg_indices])
#                 # 高相似度负样本应被“注意”，但不作为正样本
#                 hard_neg_weights = F.softmax(neg_sims / 0.1, dim=0)  # 高温度更平滑
#                 soft_targets[i, neg_indices] = 0.01 * hard_neg_weights  # 微弱信号，引导区分

#             # 归一化软目标
#             soft_targets[i] = soft_targets[i] / (soft_targets[i].sum() + 1e-8)

#         return soft_targets

#     def forward(self, f, label, input_index):
#         n, _ = f.size()
#         f_trans = self.trans(f)
#         device = f.device

#         f_normed = F.normalize(f_trans, p=2, dim=-1)

#     # ==== 安全地更新记忆库（脱离计算图）====
#         with torch.no_grad():
#             self.Bank[input_index] = f_normed  # detach 可省略，因为 no_grad 已保证
#             self.bank_flag[input_index] = 1

#     # ==== 原型更新 ====
#         self.update_prototypes(f_normed, label)

#         bank_label = self.label_all.to(device)

#     # ==== 使用当前最新的 Bank（克隆一份用于计算）====
#         current_bank = self.Bank.clone().detach()  # 完全切断梯度依赖

#     # ==== 构造软目标 ====
#         soft_targets = self.compute_unified_soft_targets(f_normed, label, bank_label, current_bank)

#     # ==== 相似度矩阵 ====
#         sim_matrix = einsum('n c, m c -> n m', f_normed, current_bank)
#         adaptive_T = 0.07 + 0.03 * torch.sigmoid(sim_matrix.var(dim=-1, keepdim=True))
#         sim_matrix = sim_matrix / adaptive_T

#         loss = F.kl_div(
#         F.log_softmax(sim_matrix, dim=-1),
#         F.softmax(soft_targets * self.T, dim=-1),
#         reduction='batchmean'
#     )

#         return loss









####---------------------
#         def compute_soft_targets(self, f_normed, label, bank_label):
        
#     # """
#     # 改进的软目标计算：
#     # - 使用自适应温度（基于类内相似度标准差）
#     # - 完全去除硬阈值，采用软加权（soft weighting）机制
#     # - 更鲁棒、更优雅、无需调参
#     # """
#             n = f_normed.size(0)
#             device = f_normed.device
    
#     # 构建软目标分布 [n, mem_size]
#             soft_targets = torch.zeros(n, self.mem_size, device=device)
    
#     # 将当前batch特征和记忆库特征拼接
#             all_features = torch.cat([self.Bank, f_normed], dim=0)  # [mem_size + n, D]
#             all_labels = torch.cat([bank_label, label], dim=0)      # [mem_size + n]
#             all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)
    
#             for i in range(n):
#                 current_feature = f_normed[i]
#                 current_label = label[i]
        
#         # 找到所有同类别样本（包括当前batch和记忆库）
#                 same_class_mask = (all_labels == current_label) & (all_flags.bool())
#                 same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
        
#                 if len(same_class_indices) == 0:
#             # 如果没有同类别样本，回退到硬目标
#                     hard_target = (bank_label == current_label).float()
#                     soft_targets[i] = hard_target
#                     continue
        
#         # 计算与所有同类别样本的相似度
#                 similarities = einsum('d, nd -> n', current_feature, all_features[same_class_indices])
        
#         # ✅ 自适应温度：基于类内相似度的标准差
#                 sim_std = similarities.std().clamp(min=0.01)  # 防止为0
#                 intra_temp = sim_std * 0.5  # 温度与标准差成正比
        
#         # 使用自适应温度获得更合理的分布
#                 intra_class_dist = F.softmax(similarities / intra_temp, dim=0)
#         # 归一化权重
#                 intra_class_dist = intra_class_dist / (intra_class_dist.sum() + 1e-8)
        
#         # ✅ 软加权机制：不再使用 threshold 截断
#         # 直接使用 softmax 权重作为“重要性”分数
#                 significant_indices = same_class_indices
#                 significant_weights = intra_class_dist
        
#         # 只将记忆库部分的权重分配到软目标中
#                 memory_mask = significant_indices < self.mem_size
#                 memory_indices = significant_indices[memory_mask]
#                 memory_weights = significant_weights[memory_mask]
        
#                 if len(memory_indices) > 0:
#                     soft_targets[i, memory_indices] = memory_weights * self.soft_alpha
        
#         # ✅ 保持基础的正样本权重（防止稀疏性崩溃）
#         # 这是对 soft_alpha 的补充，确保即使 soft_alpha 小也有监督信号
#                 memory_pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
#                 if len(memory_pos_indices) > 0:
#                     base_weight = (1 - self.soft_alpha) / len(memory_pos_indices)
#                     soft_targets[i, memory_pos_indices] += base_weight

#             return soft_targets
#_----------------------------------


###################currently potimal

# from importlib_metadata import requires
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import einsum
# import math
# import random
# import numpy as np

# def mixup_data(x, y, alpha=0.2):
#     lam = np.random.beta(alpha, alpha)
#     batch_size = x.size(0)
#     index = torch.randperm(batch_size).to(x.device)
#     mixed_x = lam * x + (1 - lam) * x[index]
#     y_a, y_b = y, y[index]
#     return mixed_x, y_a, y_b, lam

# class ImprovedSoftInfoNCEGraph(nn.Module):
#     def __init__(self, in_channels=128, out_channels=256, mem_size=256, 
#                  positive_num=64, negative_num=128, T=1.5, class_num=4, label_all=[],
#                  soft_alpha=0.8, neg_disentangle=True, symmetric_kl=True):
#         super(ImprovedSoftInfoNCEGraph, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.mem_size = mem_size
#         self.positive_num = positive_num
#         self.negative_num = negative_num
#         self.T = T
#         self.class_num = class_num
        
#         # SoftCLIP 参数
#         self.soft_alpha = soft_alpha  # 软化程度控制
#         self.neg_disentangle = neg_disentangle  # 是否使用负样本解耦
#         self.symmetric_kl = symmetric_kl  # 是否使用对称KL散度
        
#         # 特征变换
#         self.trans = nn.Linear(in_channels, out_channels)
#         self.Bank = nn.Parameter(
#             torch.zeros((mem_size, out_channels)), requires_grad=False
#         )
#         self.label_all = torch.from_numpy(np.array(label_all))
        
#         # 初始化
#         nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
#         nn.init.zeros_(self.trans.bias)
        
#         self.bank_flag = nn.Parameter(
#             torch.zeros(len(self.label_all)), requires_grad=False
#         ) 
        
#         # 损失函数
#         self.cross_entropy = nn.CrossEntropyLoss()
        
#         # 原型网络
#         self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
#         self.prototype_counts = torch.zeros(class_num)
        
#         # 自适应温度网络
#         self.temp_net = nn.Sequential(
#             nn.Linear(out_channels, 64),
#             nn.ReLU(),
#             nn.Linear(64, 1),
#             nn.Sigmoid()
#         )
        
#         # 类别感知动量
#         self.momentum_dict = {3: 0.7, 2: 0.8, 1: 0.85, 0: 0.9}

#     def compute_soft_targets(self, f_normed, label, bank_label):
#         """
#         改进的软目标计算：充分利用当前batch的特征
#         """
#         n = f_normed.size(0)
#         device = f_normed.device
        
#         # 构建软目标分布 [n, mem_size]
#         soft_targets = torch.zeros(n, self.mem_size, device=device)
        
#         # 将当前batch特征和记忆库特征拼接
#         all_features = torch.cat([self.Bank, f_normed], dim=0)  # [mem_size + n, D]
#         all_labels = torch.cat([bank_label, label], dim=0)      # [mem_size + n]
#         all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)
        
#         for i in range(n):
#             current_feature = f_normed[i]
#             current_label = label[i]
            
#             # 找到所有同类别样本（包括当前batch和记忆库）
#             same_class_mask = (all_labels == current_label) & (all_flags.bool())
#             same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
            
#             if len(same_class_indices) == 0:
#                 # 如果没有同类别样本，回退到硬目标
#                 hard_target = (bank_label == current_label).float()
#                 soft_targets[i] = hard_target
#                 continue
            
#             # 计算与所有同类别样本的相似度
#             similarities = einsum('d, nd -> n', current_feature, all_features[same_class_indices])
            
#             # 使用较低温度获得更尖锐的分布
#             intra_class_dist = F.softmax(similarities / 0.05, dim=0)##best=0.05
#             # intra_class_dist = F.softmax(similarities, dim=0)
            
# #             sim_std = similarities.std().clamp(min=0.01)  # 防止为0
# #             intra_temp = sim_std * 0.5  # 温度与标准差成正比：越分散，温度越高
        
# #         # 使用自适应温度获得更合理的分布
# #             intra_class_dist = F.softmax(similarities / intra_temp, dim=0)

#             # sorted_sim = similarities.sort(descending=True)[0]
#             # top3_ratio = (sorted_sim[0] - sorted_sim[2]) / (sorted_sim[0] + 1e-8)
#             # intra_temp = 0.02 + 0.1 * (1 - top3_ratio)
#             # intra_class_dist = F.softmax(similarities / intra_temp, dim=0)
            
#             # 构建软目标：只保留显著相似的样本
#             threshold = 0.02  # 只保留权重大于2%的样本
#             significant_mask = intra_class_dist > threshold
            
#             if significant_mask.sum() > 0:
#                 significant_indices = same_class_indices[significant_mask]
#                 significant_weights = intra_class_dist[significant_mask]
                
#                 # 归一化显著样本的权重
#                 significant_weights = significant_weights / significant_weights.sum()
                
#                 # 只将记忆库部分的权重分配到软目标中
#                 memory_mask = significant_indices < self.mem_size
#                 memory_indices = significant_indices[memory_mask]
#                 memory_weights = significant_weights[memory_mask]
                
#                 if len(memory_indices) > 0:
#                     soft_targets[i, memory_indices] = memory_weights * self.soft_alpha
            
#             # 保持基础的正样本权重（只针对记忆库）
#             memory_pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
#             if len(memory_pos_indices) > 0:
#                 soft_targets[i, memory_pos_indices] += (1 - self.soft_alpha) / len(memory_pos_indices)
        
#         return soft_targets





#     def disentangle_negatives(self, distribution, positive_mask):
#         """
#         负样本解耦：去除正样本后重新归一化负样本分布
#         修复版本：确保所有样本的负样本数量一致
#         """
#         B, N = distribution.shape
#         device = distribution.device
        
#         # 找出最大负样本数量
#         max_neg_count = 0
#         for i in range(B):
#             neg_mask = ~positive_mask[i].bool()
#             max_neg_count = max(max_neg_count, neg_mask.sum().item())
        
#         # 如果最大负样本数量为0，返回空张量
#         if max_neg_count == 0:
#             return torch.zeros(B, 0, device=device), torch.zeros(B, 0, device=device, dtype=torch.bool)
        
#         # 初始化输出张量
#         neg_distributions = torch.zeros(B, max_neg_count, device=device)
#         neg_masks = torch.zeros(B, max_neg_count, device=device, dtype=torch.bool)
        
#         for i in range(B):
#             # 创建负样本掩码
#             neg_mask = ~positive_mask[i].bool()
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]
            
#             if len(neg_indices) == 0:
#                 continue
                
#             # 提取负样本概率
#             neg_probs = distribution[i][neg_indices]
            
#             # 重新归一化
#             neg_probs = neg_probs / (neg_probs.sum() + 1e-8)
            
#             # 填充到固定大小
#             current_neg_count = len(neg_probs)
#             neg_distributions[i, :current_neg_count] = neg_probs
#             neg_masks[i, :current_neg_count] = True
        
#         return neg_distributions, neg_masks

#     def symmetric_kl_divergence(self, p_logits, q_logits):
#         """
#         对称KL散度损失
#         """
#         p_dist = F.log_softmax(p_logits, dim=-1)
#         q_dist = F.softmax(q_logits, dim=-1)
        
#         kl_pq = F.kl_div(p_dist, q_dist, reduction='batchmean')
#         kl_qp = F.kl_div(F.log_softmax(q_logits, dim=-1), F.softmax(p_logits, dim=-1), 
#                         reduction='batchmean')
        
#         return (kl_pq + kl_qp) / 2
    
    
#     def compute_soft_class_probs(self, all_pairs, bank_label):
#     # """
#     # 输入:
#     #     all_pairs: [n, mem_size]，已归一化或未归一化的相似度
#     #     bank_label: [mem_size]，记忆库标签
#     # 输出:
#     #     soft_class_probs: [n, class_num]，每个样本对每个类别的软归属概率
#     # """
#         n = all_pairs.shape[0]
#         device = all_pairs.device
    
#     # 对每个类别，聚合所有属于该类的记忆库样本的相似度
#         soft_class_logits = torch.zeros(n, self.class_num, device=device)
    
#         for c in range(self.class_num):
#             class_mask = (bank_label == c)  # [mem_size]
#             if class_mask.any():
#             # 聚合方式：log-sum-exp（等价于 max pooling + softmax）
#             # 或简单平均/加权平均
#                 class_similarities = all_pairs[:, class_mask]  # [n, k_c]
#             # 使用 logsumexp 更稳定（模拟 max pooling 的 soft 版本）
#                 soft_class_logits[:, c] = torch.logsumexp(class_similarities, dim=1)
#             else:
#                 soft_class_logits[:, c] = -1e6  # 无样本则置为极小值
    
#     # 转为概率分布
#         soft_class_probs = F.softmax(soft_class_logits / self.T, dim=1)
#         return soft_class_probs

#     def adaptive_temperature(self, features):
#         """
#         自适应温度：基于特征复杂度调整温度参数
#         """
#         feature_variance = features.var(dim=1, keepdim=True)
#         complexity = torch.sigmoid(feature_variance * 10)  # 放大特征方差的影响
        
#         # 基础温度 + 复杂度调整 (0.5T ~ 1.5T)
#         adaptive_temp = self.T * (0.5 + complexity)
#         return adaptive_temp

#     def forward(self, f, label, input_index):
#         n, _ = f.size()
#         f_trans = self.trans(f)
#         device = f.device
        
#         # L2归一化
#         f_norm = f_trans.norm(dim=-1, p=2, keepdim=True)
#         f_normed = f_trans / f_norm
        
#         # 更新记忆库
#         self.Bank[input_index] = f_normed.detach()
#         self.bank_flag[input_index] = 1

#         # 获取记忆库标签
#         bank_label = self.label_all.to(device)
        
#         # 计算改进的软目标
#         soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
        
#         # 计算所有样本对相似度
#         all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
        
#         # 自适应温度
#         adaptive_T = self.adaptive_temperature(f_normed)
#         all_pairs = all_pairs / adaptive_T
        
#         # 硬目标掩码
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         positive_mask = positive_mask * self.bank_flag
        
#         # 主损失：软对比学习
#         if self.symmetric_kl:
#             main_loss = self.symmetric_kl_divergence(all_pairs, soft_targets * self.T)
#         else:
#             # 非对称KL散度
#             main_loss = F.kl_div(
#                 F.log_softmax(all_pairs, dim=-1),
#                 F.softmax(soft_targets * self.T, dim=-1),
#                 reduction='batchmean'
#             )
        
#         # 负样本解耦损失
#         neg_loss = torch.tensor(0.0, device=device)
#         if self.neg_disentangle and n > 0:
#             try:
#                 # 解耦负样本分布
#                 neg_soft_targets, neg_targets_mask = self.disentangle_negatives(soft_targets, positive_mask)
#                 neg_all_pairs, neg_pairs_mask = self.disentangle_negatives(F.softmax(all_pairs, dim=-1), positive_mask)
                
#                 # 只计算有效的负样本
#                 if neg_soft_targets.size(1) > 0 and neg_all_pairs.size(1) > 0:
#                     # 确保两个mask相同
#                     valid_mask = neg_targets_mask & neg_pairs_mask
                    
#                     if valid_mask.any():
#                         # 应用mask并计算损失
#                         masked_neg_soft_targets = neg_soft_targets[valid_mask]
#                         masked_neg_all_pairs = neg_all_pairs[valid_mask]
                        
#                         neg_loss = - (masked_neg_soft_targets * torch.log(masked_neg_all_pairs + 1e-8)).sum() / valid_mask.sum()
#             except Exception as e:
#                 print(f"负样本解耦失败: {e}")
#                 neg_loss = torch.tensor(0.0, device=device)
        
#         # 原型对比损失
#         with torch.no_grad():
#             for i in range(n):
#                 cls = label[i].item()
#                 alpha = self.momentum_dict.get(cls, 0.9)
#                 self.prototypes[cls] = (
#                     alpha * self.prototypes[cls] + (1 - alpha) * f_normed[i]
#                 )
#                 self.prototype_counts[cls] += 1

#         # 类别级对比
#         class_sim_matrix = einsum('c d, n d -> c n', self.prototypes, f_normed)
#         class_sim_matrix = class_sim_matrix / self.T
#         logits = class_sim_matrix.t()
#         class_loss = self.cross_entropy(logits, label)
        
#         # 组合损失
#         total_loss = main_loss + 0.3 * neg_loss + 0.7 * class_loss
#         # total_loss = main_loss + neg_loss + class_loss
#          # total_loss = main_loss + neg_loss 
#         # total_loss = main_loss 
        
#         return total_loss
# #         with torch.no_grad():
        
# #         # 1. 从 all_pairs + bank_label 得到软类别概率
# #             soft_class_probs = self.compute_soft_class_probs(all_pairs.detach(), bank_label)
        
# #         # 2. 用软概率更新原型
# #             weighted_feats = torch.einsum('nc, nd -> cd', soft_class_probs, f_normed)
# #             prob_sums = soft_class_probs.sum(dim=0, keepdim=True).clamp(min=1e-8)
# #             new_protos = weighted_feats / prob_sums.t()
        
# #             for c in range(self.class_num):
# #                 alpha = self.momentum_dict.get(c, 0.9)
# #                 self.prototypes[c] = alpha * self.prototypes[c] + (1 - alpha) * new_protos[c]

# #     # 3. 计算软原型对比损失
# #         proto_sim = einsum('nd, cd -> nc', f_normed, self.prototypes) / self.T
# #         class_loss = F.kl_div(
# #             F.log_softmax(proto_sim, dim=1),
# #             soft_class_probs,
# #             reduction='batchmean'
# #         )

# #         total_loss = main_loss + 0.3 * neg_loss + 0.7 * class_loss
# #         return total_loss








#     def hard_sample_mining_forward(self, f, label, input_index):
#         """
#         原有的难样本挖掘方法，作为备选方案
#         """
#         n, _ = f.size()
#         f = self.trans(f)
#         device = f.device
#         f_norm = f.norm(dim=-1, p=2, keepdim=True)
#         f_normed = f / f_norm
#         self.Bank[input_index] = f_normed.detach()
#         self.bank_flag[input_index] = 1

#         all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
#         bank_label = self.label_all.to(device)
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         negative_mask = (1-positive_mask.float())

#         positive_mask = positive_mask * self.bank_flag
#         negative_mask = negative_mask * self.bank_flag

#         combined_pairs_list = []

#         for i in range(n):
#             if (positive_mask[i].sum(dim=-1) < self.positive_num) or (negative_mask[i].sum(dim=-1) < self.negative_num):
#                 continue
#             positive_pairs = torch.masked_select(all_pairs[i], mask=positive_mask[i].bool()).view(-1)
#             positive_pairs_hard = positive_pairs.sort(dim=-1, descending=False)[0][:self.positive_num].view(1, self.positive_num, 1)

#             negative_pairs = torch.masked_select(all_pairs[i], mask=negative_mask[i].bool()).view(-1)
#             negative_pairs_hard = negative_pairs.sort(dim=-1, descending=True)[0][:self.negative_num].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             idx = random.sample(list(range(len(negative_pairs))), k=self.negative_num)
#             negative_pairs_random = negative_pairs[idx].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             combined_pairs_hard2hard = torch.cat([positive_pairs_hard, negative_pairs_hard], -1).view(self.positive_num, -1)
#             combined_pairs_hard2random = torch.cat([positive_pairs_hard, negative_pairs_random], -1).view(self.positive_num, -1)
#             combined_pairs = torch.cat([combined_pairs_hard2hard, combined_pairs_hard2random], 0)
#             combined_pairs_list.append((combined_pairs))

#         if len(combined_pairs_list) == 0:
#             return torch.zeros(1, device=f.device)

#         combined_pairs = torch.cat(combined_pairs_list, 0)
#         combined_label = torch.zeros(combined_pairs.size(0), device=f.device).long()
#         loss = self.cross_entropy(combined_pairs/self.T, combined_label)
        
#         return loss
    
    
    
    
    
    
#############all soft


# from importlib_metadata import requires
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import einsum
# import math
# import random
# import numpy as np

# def mixup_data(x, y, alpha=0.2):
#     lam = np.random.beta(alpha, alpha)
#     batch_size = x.size(0)
#     index = torch.randperm(batch_size).to(x.device)
#     mixed_x = lam * x + (1 - lam) * x[index]
#     y_a, y_b = y, y[index]
#     return mixed_x, y_a, y_b, lam

# class ImprovedSoftInfoNCEGraph(nn.Module):
#     def __init__(self, in_channels=128, out_channels=256, mem_size=256, 
#                  positive_num=64, negative_num=128, T=1.5, class_num=4, label_all=[],
#                  soft_alpha=0.8, neg_disentangle=True, symmetric_kl=True):
#         super(ImprovedSoftInfoNCEGraph, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.mem_size = mem_size
#         self.positive_num = positive_num
#         self.negative_num = negative_num
#         self.T = T
#         self.class_num = class_num
        
#         # SoftCLIP 参数
#         self.soft_alpha = soft_alpha
#         self.neg_disentangle = neg_disentangle
#         self.symmetric_kl = symmetric_kl
        
#         # 特征变换
#         self.trans = nn.Linear(in_channels, out_channels)
        
#         # 使用 register_buffer 而不是 nn.Parameter
#         self.register_buffer('Bank', torch.zeros((mem_size, out_channels)))
#         self.register_buffer('label_all', torch.from_numpy(np.array(label_all)))
        
#         # 初始化
#         nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
#         nn.init.zeros_(self.trans.bias)
        
#         self.register_buffer('bank_flag', torch.zeros(len(self.label_all)))
        
#         # 损失函数
#         self.cross_entropy = nn.CrossEntropyLoss()
        
#         # 原型网络
#         self.register_buffer('prototypes', torch.zeros(class_num, out_channels))
#         self.register_buffer('prototype_counts', torch.zeros(class_num))
        
#         # 自适应温度网络
#         self.temp_net = nn.Sequential(
#             nn.Linear(out_channels, 64),
#             nn.ReLU(),
#             nn.Linear(64, 1),
#             nn.Sigmoid()
#         )
        
#         # 类别感知动量
#         self.momentum_dict = {3: 0.7, 2: 0.8, 1: 0.85, 0: 0.9}

#         # 缓存变量，避免在forward中创建新张量
#         self._instance_soft_targets = None
#         self._class_soft_targets = None
#         self._global_similarities = None

#     def compute_unified_soft_targets(self, f_normed, label, bank_label):
#         """
#         完全避免原地操作的软目标计算
#         """
#         n = f_normed.size(0)
#         device = f_normed.device
        
#         # 预先分配内存
#         if self._instance_soft_targets is None or self._instance_soft_targets.size(0) != n:
#             self._instance_soft_targets = torch.zeros(n, self.mem_size, device=device)
#             self._class_soft_targets = torch.zeros(n, self.class_num, device=device)
#         else:
#             self._instance_soft_targets.zero_()
#             self._class_soft_targets.zero_()
        
#         # 1. 构建统一的特征空间
#         all_features = torch.cat([self.Bank, f_normed], dim=0)
#         all_labels = torch.cat([bank_label, label], dim=0)
#         all_flags = torch.cat([self.bank_flag, torch.ones(n, device=device)], dim=0)
        
#         # 2. 计算全局相似度矩阵
#         self._global_similarities = einsum('nd, md -> nm', f_normed, all_features)
        
#         for i in range(n):
#             current_feature = f_normed[i]
#             current_label = label[i]
            
#             # 3.1 实例级关系建模
#             same_class_mask = (all_labels == current_label) & (all_flags.bool())
#             same_class_indices = same_class_mask.nonzero(as_tuple=True)[0]
            
#             if len(same_class_indices) > 0:
#                 similarities = self._global_similarities[i, same_class_indices]
                
#                 # 自适应温度
#                 # sim_std = similarities.std().clamp(min=0.01)
#                 # intra_temp = sim_std * 0.5
                
#                 intra_class_dist = F.softmax(similarities /0.05, dim=0)
                
#                 # 构建实例软目标 - 完全避免原地操作
#                 memory_mask = same_class_indices < self.mem_size
#                 memory_indices = same_class_indices[memory_mask]
#                 memory_weights = intra_class_dist[memory_mask]
                
#                 if len(memory_indices) > 0:
#                     # 使用索引赋值而不是原地操作
#                     temp_target = torch.zeros(self.mem_size, device=device)
#                     temp_target[memory_indices] = memory_weights * self.soft_alpha
                    
#                     # 基础正样本权重
#                     memory_pos_indices = (bank_label == current_label).nonzero(as_tuple=True)[0]
#                     if len(memory_pos_indices) > 0:
#                         base_weight = (1 - self.soft_alpha) / len(memory_pos_indices)
#                         temp_target[memory_pos_indices] += base_weight
                    
#                     self._instance_soft_targets[i] = temp_target
            
#             # 3.2 类别级关系建模
#             class_similarities = einsum('d, cd -> c', current_feature, self.prototypes)
            
#             one_hot = torch.zeros(self.class_num, device=device)
#             one_hot[current_label] = 1.0
            
#             class_temp = 0.1
#             prototype_weights = F.softmax(class_similarities / class_temp, dim=0)
            
#             # 创建新的类别软目标
#             self._class_soft_targets[i] = 0.7 * one_hot + 0.3 * prototype_weights
        
#         return self._instance_soft_targets, self._class_soft_targets, self._global_similarities

#     def update_memory_bank_safely(self, f_normed, input_index):
#         """
#         绝对安全的记忆库更新
#         """
#         # 完全分离计算图
#         with torch.no_grad():
#             # 创建新的Bank而不是修改现有Bank
#             new_bank = self.Bank.clone()
#             new_bank[input_index] = f_normed.detach().clone()
            
#             new_flags = self.bank_flag.clone()
#             new_flags[input_index] = 1
            
#             # 一次性替换
#             self.Bank.data = new_bank
#             self.bank_flag.data = new_flags

#     def update_prototypes_safely(self, f_normed, label, class_soft_targets):
#         """
#         绝对安全的原型更新
#         """
#         with torch.no_grad():
#             n = f_normed.size(0)
            
#             # 创建原型和计数的新副本
#             new_prototypes = self.prototypes.clone()
#             new_counts = self.prototype_counts.clone()
            
#             for i in range(n):
#                 current_feature = f_normed[i].detach().clone()
#                 current_label = label[i].item()
                
#                 soft_distribution = class_soft_targets[i].detach().clone()
#                 update_weights = soft_distribution / (soft_distribution.sum() + 1e-8)
                
#                 for cls in range(self.class_num):
#                     if update_weights[cls] > 0.01:
#                         alpha = self.momentum_dict.get(cls, 0.9) * update_weights[cls].item()
#                         # 使用数学运算而不是原地操作
#                         current_prototype = new_prototypes[cls].clone()
#                         new_prototype_value = alpha * current_prototype + (1 - alpha) * current_feature
#                         new_prototypes[cls] = new_prototype_value
                
#                 new_counts[current_label] += 1
            
#             # 一次性替换所有原型和计数
#             self.prototypes.data = new_prototypes
#             self.prototype_counts.data = new_counts

#     def compute_prototype_contrastive_loss(self, f_normed, class_soft_targets):
#         """
#         基于软目标的原型对比损失
#         """
#         # 计算与所有原型的相似度
#         prototype_similarities = einsum('nd, cd -> nc', f_normed, self.prototypes.detach()) / self.T
        
#         if self.symmetric_kl:
#             loss = self.symmetric_kl_divergence(prototype_similarities, class_soft_targets * self.T)
#         else:
#             loss = F.kl_div(
#                 F.log_softmax(prototype_similarities, dim=-1),
#                 F.softmax(class_soft_targets.detach() * self.T, dim=-1),
#                 reduction='batchmean'
#             )
        
#         return loss

#     def disentangle_negatives_safely(self, distribution, positive_mask):
#         """
#         安全的负样本解耦
#         """
#         B, N = distribution.shape
#         device = distribution.device
        
#         # 预先计算最大负样本数量
#         neg_counts = [torch.sum(~positive_mask[i].bool()).item() for i in range(B)]
#         max_neg_count = max(neg_counts) if neg_counts else 0
        
#         if max_neg_count == 0:
#             return (torch.zeros(B, 0, device=device), 
#                     torch.zeros(B, 0, device=device, dtype=torch.bool))
        
#         # 预先分配内存
#         neg_distributions = torch.zeros(B, max_neg_count, device=device)
#         neg_masks = torch.zeros(B, max_neg_count, device=device, dtype=torch.bool)
        
#         for i in range(B):
#             neg_mask = ~positive_mask[i].bool()
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]
            
#             if len(neg_indices) == 0:
#                 continue
                
#             # 创建新的概率分布
#             neg_probs = distribution[i][neg_indices].clone()
#             neg_probs_sum = neg_probs.sum()
#             if neg_probs_sum > 0:
#                 neg_probs = neg_probs / neg_probs_sum
            
#             current_neg_count = len(neg_probs)
#             if current_neg_count > 0:
#                 neg_distributions[i, :current_neg_count] = neg_probs
#                 neg_masks[i, :current_neg_count] = True
        
#         return neg_distributions, neg_masks

#     def symmetric_kl_divergence(self, p_logits, q_logits):
#         """
#         对称KL散度损失
#         """
#         p_dist = F.log_softmax(p_logits, dim=-1)
#         q_dist = F.softmax(q_logits, dim=-1)
        
#         kl_pq = F.kl_div(p_dist, q_dist.detach(), reduction='batchmean')
#         kl_qp = F.kl_div(F.log_softmax(q_logits.detach(), dim=-1), 
#                         F.softmax(p_logits, dim=-1), 
#                         reduction='batchmean')
        
#         return (kl_pq + kl_qp) / 2

#     def adaptive_temperature(self, features):
#         """
#         自适应温度
#         """
#         feature_variance = features.var(dim=1, keepdim=True)
#         complexity = torch.sigmoid(feature_variance * 10)
#         adaptive_temp = self.T * (0.5 + complexity)
#         return adaptive_temp

#     def forward(self, f, label, input_index):
#         n, _ = f.size()
#         f_trans = self.trans(f)
#         device = f.device
        
#         # L2归一化
#         f_norm = f_trans.norm(dim=-1, p=2, keepdim=True)
#         f_normed = f_trans / f_norm
        
#         # 安全更新记忆库（不参与梯度计算）
#         self.update_memory_bank_safely(f_normed, input_index)

#         # 获取记忆库标签
#         bank_label = self.label_all
        
#         # 1. 统一计算软目标
#         instance_soft_targets, class_soft_targets, global_similarities = \
#             self.compute_unified_soft_targets(f_normed, label, bank_label)
        
#         # 2. 计算所有样本对相似度
#         all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank.detach())
        
#         # 自适应温度
#         adaptive_T = self.adaptive_temperature(f_normed)
#         all_pairs = all_pairs / adaptive_T
        
#         # 硬目标掩码
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         positive_mask = positive_mask * self.bank_flag.bool()
        
#         # 3. 实例级对比损失（主损失）
#         if self.symmetric_kl:
#             instance_loss = self.symmetric_kl_divergence(all_pairs, instance_soft_targets.detach() * self.T)
#         else:
#             instance_loss = F.kl_div(
#                 F.log_softmax(all_pairs, dim=-1),
#                 F.softmax(instance_soft_targets.detach() * self.T, dim=-1),
#                 reduction='batchmean'
#             )
        
#         # 4. 负样本解耦损失
#         neg_loss = torch.tensor(0.0, device=device)
#         if self.neg_disentangle and n > 0:
#             try:
#                 neg_soft_targets, neg_targets_mask = self.disentangle_negatives_safely(
#                     instance_soft_targets.detach(), positive_mask)
#                 neg_all_pairs, neg_pairs_mask = self.disentangle_negatives_safely(
#                     F.softmax(all_pairs, dim=-1), positive_mask)
                
#                 if neg_soft_targets.size(1) > 0 and neg_all_pairs.size(1) > 0:
#                     valid_mask = neg_targets_mask & neg_pairs_mask
                    
#                     if valid_mask.any():
#                         masked_neg_soft_targets = neg_soft_targets[valid_mask]
#                         masked_neg_all_pairs = neg_all_pairs[valid_mask]
                        
#                         neg_loss = - (masked_neg_soft_targets * torch.log(masked_neg_all_pairs + 1e-8)).sum() / valid_mask.sum()
#             except Exception as e:
#                 print(f"负样本解耦失败: {e}")
#                 neg_loss = torch.tensor(0.0, device=device)
        
#         # 5. 基于软目标的原型对比损失
#         prototype_loss = self.compute_prototype_contrastive_loss(f_normed, class_soft_targets)
        
#         # 6. 安全更新原型（不参与梯度计算）
#         self.update_prototypes_safely(f_normed.detach(), label, class_soft_targets.detach())
        
#         # 7. 统一的损失组合
#         total_loss = instance_loss + 0.3 * neg_loss + 0.7 * prototype_loss
        
#         return total_loss

#     def hard_sample_mining_forward(self, f, label, input_index):
#         """
#         安全的难样本挖掘方法
#         """
#         n, _ = f.size()
#         f_trans = self.trans(f)
#         device = f.device
#         f_norm = f_trans.norm(dim=-1, p=2, keepdim=True)
#         f_normed = f_trans / f_norm
        
#         # 安全更新记忆库
#         self.update_memory_bank_safely(f_normed, input_index)

#         all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank.detach())
#         bank_label = self.label_all
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size)
#         negative_mask = (1 - positive_mask.float())

#         positive_mask = positive_mask * self.bank_flag.bool()
#         negative_mask = negative_mask * self.bank_flag.bool()

#         combined_pairs_list = []

#         for i in range(n):
#             if (positive_mask[i].sum(dim=-1) < self.positive_num) or (negative_mask[i].sum(dim=-1) < self.negative_num):
#                 continue
            
#             # 创建正样本对的副本
#             positive_pairs = torch.masked_select(all_pairs[i], mask=positive_mask[i].bool()).view(-1)
#             positive_pairs_hard = positive_pairs.sort(dim=-1, descending=False)[0][:self.positive_num].view(1, self.positive_num, 1)

#             # 创建负样本对的副本
#             negative_pairs = torch.masked_select(all_pairs[i], mask=negative_mask[i].bool()).view(-1)
#             negative_pairs_hard = negative_pairs.sort(dim=-1, descending=True)[0][:self.negative_num].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             idx = random.sample(list(range(len(negative_pairs))), k=self.negative_num)
#             negative_pairs_random = negative_pairs[idx].view(1, 1, self.negative_num).expand(-1, self.positive_num, -1)

#             combined_pairs_hard2hard = torch.cat([positive_pairs_hard, negative_pairs_hard], -1).view(self.positive_num, -1)
#             combined_pairs_hard2random = torch.cat([positive_pairs_hard, negative_pairs_random], -1).view(self.positive_num, -1)
#             combined_pairs = torch.cat([combined_pairs_hard2hard, combined_pairs_hard2random], 0)
#             combined_pairs_list.append(combined_pairs)

#         if len(combined_pairs_list) == 0:
#             return torch.zeros(1, device=f.device)

#         combined_pairs = torch.cat(combined_pairs_list, 0)
#         combined_label = torch.zeros(combined_pairs.size(0), device=f.device).long()
#         loss = self.cross_entropy(combined_pairs/self.T, combined_label)
        
#         return loss







#####--------------------------planB

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# from einops import einsum


############################91.28 best
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np


# class ImprovedSoftInfoNCEGraph(nn.Module):
#     def __init__(self, in_channels=128, out_channels=256, mem_size=256,
#                  positive_num=64, negative_num=128, T=2.0, class_num=4, label_all=[]):
#         super(ImprovedSoftInfoNCEGraph, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.mem_size = mem_size
#         self.positive_num = positive_num
#         self.negative_num = negative_num
#         self.T = T
#         self.class_num = class_num

#         # Feature projector
#         self.trans = nn.Linear(in_channels, out_channels)
#         # ✅ Fix: avoid 'math' by using **0.5
#         nn.init.normal_(self.trans.weight, mean=0.0, std=(2.0 / class_num) ** 0.5)
#         nn.init.zeros_(self.trans.bias)

#         # Memory bank: [mem_size, out_channels]
#         self.Bank = nn.Parameter(torch.zeros((mem_size, out_channels)), requires_grad=False)
#         self.label_all = torch.from_numpy(np.array(label_all)).long()
#         self.bank_flag = nn.Parameter(torch.zeros(mem_size), requires_grad=False)

#         # Prototypes: [class_num, out_channels]
#         self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
#         self.prototype_counts = torch.zeros(class_num)

#         # Losses
#         self.cross_entropy = nn.CrossEntropyLoss()

#         # Soft learning hyperparameters
#         self.use_soft_target = True
#         self.soft_alpha = 0.6
#         self.hard_neg_weight_total = 0.02
#         self.hard_neg_classes = 1

#     @torch.no_grad()
#     def compute_soft_targets(self, f_normed, label, bank_label):
#         n = f_normed.size(0)
#         device = f_normed.device
#         soft_targets = torch.zeros(n, self.mem_size, device=device)

#         for i in range(n):
#             current_feat = f_normed[i]
#             current_label = label[i]

#             pos_mask = (bank_label == current_label) & (self.bank_flag.bool())
#             pos_indices = pos_mask.nonzero(as_tuple=True)[0]

#             if len(pos_indices) == 0:
#                 continue

#             pos_feats = self.Bank[pos_indices]
#             # ✅ Use torch.einsum
#             sims = torch.einsum('d,nd->n', current_feat, pos_feats)
#             intra_probs = F.softmax(sims / 0.05, dim=0)
#             # intra_probs = F.softmax(sims, dim=0)

#             threshold = 0.02
#             sig_mask = intra_probs > threshold
#             # print(sig_mask.sum())
#             if sig_mask.sum() > 0:
#                 sig_idx = pos_indices[sig_mask]
#                 sig_w = intra_probs[sig_mask]
#                 sig_w = sig_w / sig_w.sum()
#                 soft_targets[i, sig_idx] = sig_w * self.soft_alpha

#             uniform_mass = (1 - self.soft_alpha) / len(pos_indices)
#             soft_targets[i, pos_indices] += uniform_mass

#         return soft_targets

# #     @torch.no_grad()
# #     def compute_hard_negative_targets(self, f_normed, label, bank_label):
# #         n = f_normed.size(0)
# #         device = f_normed.device
# #         hard_neg_targets = torch.zeros(n, self.mem_size, device=device)

# #         prototypes = self.prototypes.to(device)
# #         proto_norm = prototypes.norm(dim=1, keepdim=True).clamp(min=1e-6)
# #         prototypes = prototypes / proto_norm

# #         for i in range(n):
# #             feat = f_normed[i]
# #             true_cls = label[i]

# #             # ✅ Use torch.einsum
# #             proto_sim = torch.einsum('d,cd->c', feat, prototypes)
# #             mask = torch.ones(self.class_num, dtype=torch.bool, device=device)
# #             mask[true_cls] = False
# #             proto_sim = proto_sim.masked_fill(~mask, -1e6)

# #             k = min(self.hard_neg_classes, self.class_num - 1)
# #             if k <= 0:
# #                 continue

# #             _, hard_classes = torch.topk(proto_sim, k=k)
# #             total_weight = self.hard_neg_weight_total
# #             per_class_weight = total_weight / k

# #             for cls in hard_classes:
# #                 neg_indices = (bank_label == cls).nonzero(as_tuple=True)[0]
# #                 if len(neg_indices) == 0:
# #                     continue
# #                 weight_per_sample = per_class_weight / len(neg_indices)
# #                 hard_neg_targets[i, neg_indices] += weight_per_sample

# #         return hard_neg_targets





#     @torch.no_grad()
#     def compute_hard_negative_targets(self, f_normed, label, bank_label):
#         """自适应软负样本目标"""
#         n = f_normed.size(0)
#         device = f_normed.device
#         hard_neg_targets = torch.zeros(n, self.mem_size, device=device)

#         all_similarities = torch.einsum('nd,md->nm', f_normed, self.Bank)
    
#         for i in range(n):
#             current_label = label[i]
        
#         # 找到所有负样本
#             neg_mask = (bank_label != current_label) & (self.bank_flag.bool())
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]
        
#             if len(neg_indices) == 0:
#                 continue
            
#         # 获取与所有负样本的相似度
#             neg_similarities = all_similarities[i, neg_indices]
        
#         # 自适应温度：基于相似度分布
#             sim_std = neg_similarities.std().clamp(min=0.01)
#             adaptive_temp = sim_std * 2.0  # 温度与标准差成正比
        
#         # 软分配权重
#             neg_weights = F.softmax(neg_similarities / 0.05, dim=0)
        
#         # 只保留显著的负样本
#             threshold = 0.01
#             significant_mask = neg_weights > threshold
        
#             if significant_mask.any():
#                 sig_indices = neg_indices[significant_mask]
#                 sig_weights = neg_weights[significant_mask]
            
#             # 归一化并分配总权重
#                 sig_weights = sig_weights / sig_weights.sum() * self.hard_neg_weight_total
#                 hard_neg_targets[i, sig_indices] = sig_weights

#         return hard_neg_targets
    
    
# #     @torch.no_grad()
# #     def compute_hard_negative_targets(self, f_normed, label, bank_label):
# #         n = f_normed.size(0)
# #         device = f_normed.device
# #         hard_neg_targets = torch.zeros(n, self.mem_size, device=device)

# #         prototypes = F.normalize(self.prototypes.to(device), dim=1)
    
# #         for i in range(n):
# #             feat = f_normed[i]
# #             true_cls = label[i]

# #         # Step 1: 找出 hard negative classes（和原来一样）
# #             proto_sim = torch.einsum('d,cd->c', feat, prototypes)
# #             mask = torch.ones(self.class_num, dtype=torch.bool, device=device)
# #             mask[true_cls] = False
# #             proto_sim = proto_sim.masked_fill(~mask, -1e6)
        
# #             k = min(self.hard_neg_classes, self.class_num - 1)
# #             if k <= 0:
# #                 continue
            
# #             _, hard_classes = torch.topk(proto_sim, k=k)
# #             total_weight = self.hard_neg_weight_total

# #         # Step 2: 对每个 hard class，按 instance 相似度分配权重 👈 关键改进！
# #             for cls in hard_classes:
# #                 neg_indices = (bank_label == cls).nonzero(as_tuple=True)[0]
# #                 if len(neg_indices) == 0:
# #                     continue
                
# #             # 获取该类所有负样本特征
# #                 neg_feats = self.Bank[neg_indices]  # [M, D]
            
# #             # 计算与当前查询的相似度
# #                 sims = torch.einsum('d,md->m', feat, neg_feats)  # [M]
            
# #             # softmax 得到权重（温度系数可调）
# #                 weights = F.softmax(sims / 0.05, dim=0)  # 温度越小，越聚焦 top-1
            
# #             # 分配总权重
# #                 hard_neg_targets[i, neg_indices] += total_weight * weights / k

# #         return hard_neg_targets


# #     def symmetric_kl_divergence(self, logits_p, logits_q, reduction='batchmean'):
# #     """
# #     计算对称 KL 散度: 0.5 * (KL(P||Q) + KL(Q||P))
# #     输入: 未归一化的 logits (e.g., similarity scores)
# #     """
# #         # 确保输入是 float
# #         logits_p = logits_p.float()
# #         logits_q = logits_q.float()

# #     # 分布 P 和 Q（不 detach，保留梯度）
# #         log_p = F.log_softmax(logits_p, dim=-1)
# #         p = F.softmax(logits_p, dim=-1)
    
# #         log_q = F.log_softmax(logits_q, dim=-1)
# #         q = F.softmax(logits_q, dim=-1)

# #     # KL(P || Q) = sum(p * (log_p - log_q))
# #         kl_pq = F.kl_div(log_p, q, reduction=reduction)
    
# #     # KL(Q || P) = sum(q * (log_q - log_p))
# #         kl_qp = F.kl_div(log_q, p, reduction=reduction)

# #         return (kl_pq + kl_qp) / 2.0

#     def forward(self, f, label, input_index):
#         n, _ = f.size()
#         f_trans = self.trans(f)
#         f_normed = F.normalize(f_trans, dim=-1)
#         device = f.device

#         # ✅ Safe update via .data
#         self.Bank.data[input_index] = f_normed.detach()
#         self.bank_flag.data[input_index] = 1
#         bank_label = self.label_all.to(device)

#         # ✅ Use torch.einsum for similarity matrix
#         all_pairs = torch.einsum('nd,md->nm', f_normed, self.Bank)

#         # ==============================
#         # 1. Main Instance-level Loss
#         # ==============================
#         if self.use_soft_target:
#             soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
#             pred_log_probs = F.log_softmax(all_pairs / self.T, dim=-1)
#             # target_probs = F.softmax(soft_targets * 10.0, dim=-1).detach()
#             target_probs = soft_targets.detach()
#             main_loss = F.kl_div(pred_log_probs, target_probs, reduction='batchmean')
#         else:
#             positive_mask = (label.view(n, 1) == bank_label.view(1, -1))
#             negative_mask = (~positive_mask) & (self.bank_flag.bool().view(1, -1))

#             combined_list = []
#             for i in range(n):
#                 if positive_mask[i].sum().item() < self.positive_num or \
#                    negative_mask[i].sum().item() < self.negative_num:
#                     continue
#                 pos_vals = torch.masked_select(all_pairs[i], positive_mask[i])
#                 neg_vals = torch.masked_select(all_pairs[i], negative_mask[i])
#                 pos_top = pos_vals.sort(descending=False)[0][:self.positive_num]
#                 neg_top = neg_vals.sort(descending=True)[0][:self.negative_num]
#                 logits = torch.cat([pos_top.unsqueeze(0), neg_top.unsqueeze(0)], dim=1)
#                 combined_list.append(logits)

#             if not combined_list:
#                 main_loss = torch.tensor(0.0, device=device)
#             else:
#                 logits = torch.cat(combined_list, dim=0) / self.T
#                 labels = torch.zeros(logits.size(0), dtype=torch.long, device=device)
#                 main_loss = self.cross_entropy(logits, labels)

#         # ==============================
#         # 2. Hard Negative Disentanglement Loss
#         # ==============================
#         neg_loss = torch.tensor(0.0, device=device)
#         if self.use_soft_target:
#             hard_neg_targets = self.compute_hard_negative_targets(f_normed, label, bank_label)
#             if hard_neg_targets.sum() > 1e-8:
#                 pred_probs = F.softmax(all_pairs / self.T, dim=-1)
#                 hard_neg_targets = hard_neg_targets / (hard_neg_targets.sum(dim=1, keepdim=True) + 1e-8)
#                 neg_loss = F.kl_div(
#                     torch.log(pred_probs + 1e-8),
#                     hard_neg_targets.detach(),
#                     reduction='batchmean'
#                 )

#         # ==============================
#         # 3. Prototype-level Classification Loss
#         # ==============================
#         class_loss = torch.tensor(0.0, device=device)
#         if self.use_soft_target:
#             soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
#             soft_class_probs = torch.zeros(n, self.class_num, device=device)
#             for c in range(self.class_num):
#                 mask = (bank_label == c)
#                 if mask.any():
#                     soft_class_probs[:, c] = soft_targets[:, mask].sum(dim=1)
#             soft_class_probs = soft_class_probs / (soft_class_probs.sum(dim=1, keepdim=True) + 1e-8)

#             # ✅ Use torch.einsum
#             logits_proto = torch.einsum('nd,cd->nc', f_normed, self.prototypes) / self.T
#             class_loss = F.kl_div(
#                 F.log_softmax(logits_proto, dim=-1),
#                 soft_class_probs.detach(),
#                 reduction='batchmean'
#             )
#         else:
#             logits_proto = torch.einsum('nd,cd->nc', f_normed, self.prototypes) / self.T
#             class_loss = self.cross_entropy(logits_proto, label)

#         # ==============================
#         # 4. Update Prototypes Safely
#         # ==============================
#         with torch.no_grad():
#             for i in range(n):
#                 cls = label[i].item()
#                 if cls == 3:
#                     alpha = 0.7
#                 elif cls == 2:
#                     alpha = 0.8
#                 elif cls == 1:
#                     alpha = 0.85
#                 else:  # cls == 0
#                     alpha = 0.9

#                 # ✅ Critical: use .data to avoid in-place autograd error
#                 self.prototypes.data[cls] = (
#                     alpha * self.prototypes.data[cls] +
#                     (1 - alpha) * f_normed[i]
#                 )
#                 self.prototype_counts[cls] += 1

#         # ==============================
#         # Total Loss
#         # ==============================
#         # total_loss = main_loss + 0.3 * neg_loss + 0.7 * class_loss
#         total_loss = main_loss - neg_loss
#         # total_loss = main_loss +  class_loss
#         # total_loss = main_loss -  neg_loss +  class_loss
        
#         return total_loss
    
    
    
    

    
    
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ImprovedSoftInfoNCEGraph(nn.Module):
    def __init__(self, in_channels=128, out_channels=256, mem_size=256,
                 positive_num=64, negative_num=128, T=0.1, class_num=4, label_all=[]):
        super(ImprovedSoftInfoNCEGraph, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mem_size = mem_size
        self.positive_num = positive_num
        self.negative_num = negative_num
        self.T = T
        self.class_num = class_num

        # Feature projector
        self.trans = nn.Linear(in_channels, out_channels)
        nn.init.normal_(self.trans.weight, mean=0.0, std=(2.0 / class_num) ** 0.5)
        nn.init.zeros_(self.trans.bias)

        # Memory bank: [mem_size, out_channels]
        self.Bank = nn.Parameter(torch.zeros((mem_size, out_channels)), requires_grad=False)
        self.label_all = torch.from_numpy(np.array(label_all)).long()
        self.bank_flag = nn.Parameter(torch.zeros(mem_size), requires_grad=False)

        # Prototypes: [class_num, out_channels]
        self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
        self.prototype_counts = torch.zeros(class_num)

        # Losses
        self.cross_entropy = nn.CrossEntropyLoss()

        # Soft learning hyperparameters
        self.use_soft_target = True
        self.soft_alpha = 0.6
        self.hard_neg_weight_total = 1 ###原0.02
        self.hard_neg_classes = 1
        
        
        self.emotion_difficulty = nn.Parameter(torch.tensor([0.8, 0.9, 0.6, 0.7]), requires_grad=False)
        
        # 新增：类内方差估计
        self.intra_class_variance = nn.Parameter(torch.zeros(class_num), requires_grad=False)
        
        # 新增：类间混淆矩阵
        self.confusion_matrix = nn.Parameter(torch.eye(class_num), requires_grad=False)
        
        # 新增：类别样本数量统计
        self.class_counts = nn.Parameter(torch.zeros(class_num), requires_grad=False)
        
        # 新增：硬负样本自适应参数
        self.hard_neg_alpha = 0.6  # 控制显著负样本的权重比例

    @torch.no_grad()
    
    ####锐化
    def compute_soft_targets(self, f_normed, label, bank_label):
        n = f_normed.size(0)
        device = f_normed.device
        soft_targets = torch.zeros(n, self.mem_size, device=device)

        for i in range(n):
            current_feat = f_normed[i]
            current_label = label[i]

            pos_mask = (bank_label == current_label) & (self.bank_flag.bool())
            pos_indices = pos_mask.nonzero(as_tuple=True)[0]

            if len(pos_indices) == 0:
                continue

            pos_feats = self.Bank[pos_indices]
            sims = torch.einsum('d,nd->n', current_feat, pos_feats)
            intra_probs = F.softmax(sims / 0.05, dim=0)

            threshold = 0.02
            sig_mask = intra_probs > threshold
            if sig_mask.sum() > 0:
                sig_idx = pos_indices[sig_mask]
                sig_w = intra_probs[sig_mask]
                sig_w = sig_w / sig_w.sum()
                soft_targets[i, sig_idx] = sig_w * self.soft_alpha

            uniform_mass = (1 - self.soft_alpha) / len(pos_indices)
            soft_targets[i, pos_indices] += uniform_mass

        return soft_targets





    
    ####平均分配
    
#     def compute_soft_targets(self, f_normed, label, bank_label):
#         n = f_normed.size(0)
#         device = f_normed.device
#         soft_targets = torch.zeros(n, self.mem_size, device=device)

#         for i in range(n):
#             current_label = label[i]

#             # 找出 memory bank 中与当前样本同类、且已写入的有效位置
#             pos_mask = (bank_label == current_label) & (self.bank_flag.bool())
#             pos_indices = pos_mask.nonzero(as_tuple=True)[0]

#             if len(pos_indices) == 0:
#                 continue  # 没有正样本，保持为 0

#             # 均匀分配：每个正样本权重 = 1 / 正样本数量
#             uniform_weight = 1.0 / len(pos_indices)
#             soft_targets[i, pos_indices] = uniform_weight

#         return soft_targets


###无锐化

#     def compute_soft_targets(self, f_normed, label, bank_label):
#         n = f_normed.size(0)
#         device = f_normed.device
#         soft_targets = torch.zeros(n, self.mem_size, device=device)

#         for i in range(n):
#             current_feat = f_normed[i]
#             current_label = label[i]

#             # 找出同类且有效的 memory 条目
#             pos_mask = (bank_label == current_label) & (self.bank_flag.bool())
#             pos_indices = pos_mask.nonzero(as_tuple=True)[0]

#             if len(pos_indices) == 0:
#                 continue

#             # 提取正样本特征
#             pos_feats = self.Bank[pos_indices]  # [K, D]

#             # 计算余弦相似度（因为 f_normed 和 Bank 都是 L2 归一化的）
#             sims = torch.einsum('d,nd->n', current_feat, pos_feats)  # [K]

#             # 方法 1: ReLU 截断负值（推荐）
#             sims = F.relu(sims)

#             # 如果所有相似度都是 0（极罕见），fallback 到均匀
#             if sims.sum() == 0:
#                 weights = torch.ones_like(sims) / len(sims)
#             else:
#                 weights = sims / sims.sum()  # L1 归一化，和为 1

#             # 写入 soft_targets
#             soft_targets[i, pos_indices] = weights

#         return soft_targets
    
    
    
    
    
    
    

    @torch.no_grad()
    
    
#     def compute_hard_negative_targets(self, f_normed, label, bank_label):
#     # """真正的自适应硬负样本目标"""
#         n = f_normed.size(0)
#         device = f_normed.device
#         hard_neg_targets = torch.zeros(n, self.mem_size, device=device)
    
#     # 计算所有样本间的相似度
#         all_similarities = torch.einsum('nd,md->nm', f_normed, self.Bank)
    
#         for i in range(n):
#             current_label = label[i]
#             current_feat = f_normed[i]
        
#         # 找到所有负样本
#             neg_mask = (bank_label != current_label) & (self.bank_flag.bool())
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]
        
#             if len(neg_indices) == 0:
#                 continue

#             # 获取负样本的类别标签
#             neg_labels = bank_label[neg_indices]

#             # 1. 样本级自适应：基于当前样本的特征分布
#             neg_similarities = all_similarities[i, neg_indices]

#             # 动态计算温度参数
#             # a) 基于相似度分布的统计特性
#             sim_mean = neg_similarities.mean()
#             sim_std = neg_similarities.std().clamp(min=1e-6)

#             # b) 基于相似度的极差（range）
#             sim_min = neg_similarities.min()
#             sim_max = neg_similarities.max()
#             sim_range = (sim_max - sim_min).clamp(min=1e-6)

#             # c) 基于熵的信息量
#             # 先计算一个均匀分布的softmax作为参考
#             uniform_weights = torch.ones_like(neg_similarities) / len(neg_similarities)
#             temp_candidate_1 = 0.05  # 默认温度

#             # 使用二分搜索找到合适的温度，使得分布熵在合理范围
#             entropy_target = np.log(len(neg_similarities)) * 0.5  # 目标熵：最大熵的一半
#             temp = self.find_optimal_temperature(neg_similarities, entropy_target)

#             # 2. 类别级自适应：基于情绪类别特性
#             # 假设不同情绪类别有不同的混淆模式
#             current_difficulty = self.emotion_difficulty[current_label]

#             # 获取当前类别与其他类别的混淆概率
#             confusion_probs = self.confusion_matrix[current_label, neg_labels]

#             # 3. 动态阈值：基于样本特征
#             # 使用K-means类似的思想动态确定阈值
#             if len(neg_similarities) > 2:
#                 # 将相似度排序
#                 sorted_sims, _ = torch.sort(neg_similarities, descending=True)

#                 # 计算相似度的变化率
#                 diff = sorted_sims[:-1] - sorted_sims[1:]

#                 # 找到变化率最大的点作为候选阈值点
#                 if len(diff) > 0:
#                     max_diff_idx = torch.argmax(diff)
#                     if max_diff_idx > 0:  # 确保不是第一个
#                         dynamic_threshold = sorted_sims[max_diff_idx]
#                     else:
#                         # 使用基于分布的阈值
#                         dynamic_threshold = sim_mean + sim_std * 0.5
#                 else:
#                     dynamic_threshold = 0.01  # 默认值
#             else:
#                 dynamic_threshold = 0.01

#             # 4. 组合自适应参数
#             # a) 温度组合：考虑样本统计和类别特性
#             base_temp = 0.05
#             # 相似度分布越集中（方差小），使用更低的温度
#             variance_factor = 1.0 / (1.0 + sim_std * 10)
#             # 类别难度越高，使用更低的温度（更关注最相似的负样本）
#             difficulty_factor = 1.0 / (1.0 + current_difficulty * 0.5)

#             adaptive_temp = base_temp * variance_factor * difficulty_factor
#             adaptive_temp = adaptive_temp.clamp(0.001, 0.5)

#             # b) 计算考虑混淆概率的加权相似度
#             # 与容易混淆的类别有更高的相似度时，给予更多关注
#             confusion_weight = 1.0 + confusion_probs * 2.0  # 混淆概率高的给予2-3倍权重
#             weighted_similarities = neg_similarities * confusion_weight

#             # c) 计算软分配权重
#             neg_weights = F.softmax(weighted_similarities / adaptive_temp, dim=0)

#             # 5. 动态阈值策略
#             # a) 基于权重的相对重要性
#             max_weight = neg_weights.max()
#             # 阈值与最大权重相关，保留至少前20%的负样本
#             relative_threshold = max_weight * 0.1

#             # b) 基于样本数量的自适应阈值
#             num_negatives = len(neg_similarities)
#             count_based_threshold = 1.0 / (num_negatives * 2)  # 至少保留一半的负样本

#             # 组合阈值策略
#             final_threshold = max(dynamic_threshold, relative_threshold, count_based_threshold)
#             final_threshold = final_threshold.clamp(0.005, 0.05)

#             # 6. 样本选择
#             significant_mask = neg_weights > final_threshold

#             # 确保至少选择一些负样本（即使都不显著）
#             if not significant_mask.any() and len(neg_weights) > 0:
#                 # 选择权重最大的前k个，k = min(3, len(neg_weights)//4)
#                 k = min(3, max(1, len(neg_weights) // 4))
#                 _, topk_indices = torch.topk(neg_weights, k)
#                 significant_mask = torch.zeros_like(neg_weights, dtype=torch.bool)
#                 significant_mask[topk_indices] = True

#             if significant_mask.any():
#                 sig_indices = neg_indices[significant_mask]
#                 sig_weights = neg_weights[significant_mask]
#                 sig_labels = neg_labels[significant_mask]

#                 # 7. 自适应总权重分配
#                 # a) 基于当前类别难度
#                 base_weight = self.hard_neg_weight_total
#                 difficulty_weight = base_weight * (0.5 + current_difficulty * 0.5)

#                 # b) 基于负样本的质量（平均相似度）
#                 # 如果负样本与当前样本普遍相似，需要更强的排斥
#                 avg_sim = neg_similarities.mean()
#                 similarity_weight = 1.0 + avg_sim * 2.0

#                 # c) 基于类别的不平衡程度
#                 class_counts = self.class_counts
#                 total_counts = class_counts.sum()
#                 if total_counts > 0:
#                     current_class_ratio = class_counts[current_label] / total_counts
#                     # 少数类别需要更强的排斥
#                     imbalance_weight = 1.0 / (current_class_ratio + 0.1)
#                 else:
#                     imbalance_weight = 1.0

#                 # 组合权重
#                 total_neg_weight = difficulty_weight * similarity_weight * imbalance_weight
#                 total_neg_weight = total_neg_weight.clamp(0.001, 0.1)

#                 # 8. 权重归一化和分配
#                 sig_weights = sig_weights / sig_weights.sum() * total_neg_weight

#                 # 9. 考虑负样本类别权重的再分配
#                 # 对于不同类别的负样本，根据其与当前类别的混淆程度调整权重
#                 for j, (neg_idx, neg_lbl) in enumerate(zip(sig_indices, sig_labels)):
#                     conf_prob = self.confusion_matrix[current_label, neg_lbl]
#                     # 混淆概率高的负样本获得更高权重
#                     sig_weights[j] = sig_weights[j] * (1.0 + conf_prob * 1.0)

#                 # 重新归一化
#                 if sig_weights.sum() > 0:
#                     sig_weights = sig_weights / sig_weights.sum() * total_neg_weight

#                 hard_neg_targets[i, sig_indices] = sig_weights

#         return hard_neg_targets

#     def find_optimal_temperature(self, similarities, target_entropy, max_iter=20):
#         # """通过二分搜索找到使分布熵接近目标熵的温度参数"""
#         device = similarities.device
#         low_temp = torch.tensor(0.001, device=device)
#         high_temp = torch.tensor(1.0, device=device)

#         for _ in range(max_iter):
#             mid_temp = (low_temp + high_temp) / 2
#             weights = F.softmax(similarities / mid_temp, dim=0)

#             # 计算当前分布的熵
#             current_entropy = -torch.sum(weights * torch.log(weights + 1e-10))

#             if current_entropy < target_entropy:
#                 # 熵太小，需要提高温度使分布更均匀
#                 low_temp = mid_temp
#             else:
#                 # 熵太大，需要降低温度使分布更尖锐
#                 high_temp = mid_temp

#             # 检查收敛
#             if (high_temp - low_temp) < 0.001:
#                 break

#         return (low_temp + high_temp) / 2
    
    
    
    ####锐化###目前最优
    def compute_hard_negative_targets(self, f_normed, label, bank_label):
        """自适应软负样本目标"""
        n = f_normed.size(0)
        device = f_normed.device
        hard_neg_targets = torch.zeros(n, self.mem_size, device=device)

        all_similarities = torch.einsum('nd,md->nm', f_normed, self.Bank)
    
        for i in range(n):
            current_label = label[i]
        
            # 找到所有负样本
            neg_mask = (bank_label != current_label) & (self.bank_flag.bool())
            neg_indices = neg_mask.nonzero(as_tuple=True)[0]
        
            if len(neg_indices) == 0:
                continue
            
            # 获取与所有负样本的相似度
            neg_similarities = all_similarities[i, neg_indices]
        
            # 自适应温度：基于相似度分布
            sim_std = neg_similarities.std().clamp(min=0.01)
            adaptive_temp = sim_std * 2.0  # 温度与标准差成正比
        
            # 软分配权重
            # neg_weights = F.softmax(neg_similarities / 0.05, dim=0)
            neg_weights = F.softmax(neg_similarities / adaptive_temp, dim=0)
        
            # 只保留显著的负样本
            threshold = 0.01
            significant_mask = neg_weights > threshold
        
            if significant_mask.any():
                sig_indices = neg_indices[significant_mask]
                sig_weights = neg_weights[significant_mask]
            
                # 归一化并分配总权重
                sig_weights = sig_weights / sig_weights.sum() * self.hard_neg_weight_total
                hard_neg_targets[i, sig_indices] = sig_weights

        return hard_neg_targets
    
#     def compute_hard_negative_targets(self, f_normed, label, bank_label):
#     # """与正样本完全一致的负样本处理方法（包含总权重）"""
#         n = f_normed.size(0)
#         device = f_normed.device
#         hard_neg_targets = torch.zeros(n, self.mem_size, device=device)

#         # 计算所有样本间的相似度
#         all_similarities = torch.einsum('nd,md->nm', f_normed, self.Bank)

#         for i in range(n):
#             current_label = label[i]

#             # 找到所有负样本（不同类）
#             neg_mask = (bank_label != current_label) & (self.bank_flag.bool())
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]

#             if len(neg_indices) == 0:
#                 continue

#             # 获取与所有负样本的相似度
#             neg_similarities = all_similarities[i, neg_indices]

#             # 使用固定温度计算软分配权重（与正样本相同的温度0.05）
#             neg_weights = F.softmax(neg_similarities / 0.05, dim=0)

#             # 阈值筛选显著的负样本（与正样本相同的阈值）
#             threshold = 0.02
#             significant_mask = neg_weights > threshold

#             if significant_mask.sum() > 0:
#                 # 有显著负样本
#                 sig_idx = neg_indices[significant_mask]
#                 sig_w = neg_weights[significant_mask]

#                 # 归一化显著负样本的权重
#                 sig_w = sig_w / sig_w.sum()

#                 # 显著负样本获得总权重的一部分
#                 hard_neg_alpha = getattr(self, 'hard_neg_alpha', 0.6)

#                 # 分配权重给显著负样本
#                 hard_neg_targets[i, sig_idx] = sig_w * (hard_neg_alpha * self.hard_neg_weight_total)

#                 # 所有负样本获得均匀分布的剩余权重
#                 uniform_mass = ((1 - hard_neg_alpha) * self.hard_neg_weight_total) / len(neg_indices)
#                 hard_neg_targets[i, neg_indices] += uniform_mass
#             else:
#                 # 没有显著负样本：均匀分配所有负样本的权重
#                 uniform_weight = self.hard_neg_weight_total / len(neg_indices)
#                 hard_neg_targets[i, neg_indices] = uniform_weight

#         return hard_neg_targets


    

    
    
#####无锐化
#     def compute_hard_negative_targets(self, f_normed, label, bank_label):
#         """硬负样本软目标：模仿 compute_soft_targets 的非锐化风格"""
#         n = f_normed.size(0)
#         device = f_normed.device
#         hard_neg_targets = torch.zeros(n, self.mem_size, device=device)

#         for i in range(n):
#             current_feat = f_normed[i]
#             current_label = label[i]

#             # 找出**不同类**且有效的 memory 条目（负样本）
#             neg_mask = (bank_label != current_label) & (self.bank_flag.bool())
#             neg_indices = neg_mask.nonzero(as_tuple=True)[0]

#             if len(neg_indices) == 0:
#                 continue

#             # 提取负样本特征
#             neg_feats = self.Bank[neg_indices]  # [K, D]

#             # 计算余弦相似度（L2 归一化下即点积）
#             sims = torch.einsum('d,nd->n', current_feat, neg_feats)  # [K]

#             # 关键修改：模仿 soft_targets —— 使用 ReLU 截断负值
#             sims = F.relu(sims)

#             # 如果所有相似度都是 0（罕见），fallback 到均匀分布
#             if sims.sum() == 0:
#                 weights = torch.ones_like(sims) / len(sims)
#             else:
#                 weights = sims / sims.sum()  # L1 归一化，和为 1

#             # 应用总权重缩放（可选，保持与原设计一致）
#             weights = weights * self.hard_neg_weight_total

#             # 写入 hard_neg_targets
#             hard_neg_targets[i, neg_indices] = weights

#         return hard_neg_targets










    def forward(self, f, label, input_index, return_targets=True):
        """
        Args:
            f: 输入特征 [batch_size, in_channels]
            label: 标签 [batch_size]
            input_index: 索引 [batch_size]
            return_targets: 是否返回软目标和硬负目标
        Returns:
            total_loss: 总损失
            soft_targets: 软目标矩阵 (仅在 return_targets=True 时返回)
            hard_neg_targets: 硬负目标矩阵 (仅在 return_targets=True 时返回)
            similarities: 相似度矩阵 (仅在 return_targets=True 时返回)
        """
        n, _ = f.size()
        f_trans = self.trans(f)
        f_normed = F.normalize(f_trans, dim=-1)
        device = f.device

        # 更新记忆银行
        self.Bank.data[input_index] = f_normed.detach()
        self.bank_flag.data[input_index] = 1
        bank_label = self.label_all.to(device)

        # 计算相似度矩阵
        all_pairs = torch.einsum('nd,md->nm', f_normed, self.Bank)
        # print(self.Bank)

        # 计算软目标
        if self.use_soft_target:
            soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
            pred_log_probs = F.log_softmax(all_pairs / self.T, dim=-1)
            target_probs = soft_targets.detach()
            main_loss = F.kl_div(pred_log_probs, target_probs, reduction='batchmean')
        else:
            soft_targets = None
            # ... 原有代码 ...

        # 计算硬负样本目标
        if self.use_soft_target:
            hard_neg_targets = self.compute_hard_negative_targets(f_normed, label, bank_label)
            if hard_neg_targets.sum() > 1e-8:
                pred_probs = F.softmax(all_pairs / self.T, dim=-1)
                hard_neg_targets_norm = hard_neg_targets / (hard_neg_targets.sum(dim=1, keepdim=True) + 1e-8)
                neg_loss = F.kl_div(
                    torch.log(pred_probs + 1e-8),
                    hard_neg_targets_norm.detach(),
                    reduction='batchmean'
                )
            else:
                neg_loss = torch.tensor(0.0, device=device)
        else:
            hard_neg_targets = None
            neg_loss = torch.tensor(0.0, device=device)

        # 计算原型级分类损失
        if self.use_soft_target:
            soft_targets = self.compute_soft_targets(f_normed, label, bank_label)
            soft_class_probs = torch.zeros(n, self.class_num, device=device)
            for c in range(self.class_num):
                mask = (bank_label == c)
                if mask.any():
                    soft_class_probs[:, c] = soft_targets[:, mask].sum(dim=1)
            soft_class_probs = soft_class_probs / (soft_class_probs.sum(dim=1, keepdim=True) + 1e-8)

            logits_proto = torch.einsum('nd,cd->nc', f_normed, self.prototypes) / self.T
            class_loss = F.kl_div(
                F.log_softmax(logits_proto, dim=-1),
                soft_class_probs.detach(),
                reduction='batchmean'
            )
        else:
            logits_proto = torch.einsum('nd,cd->nc', f_normed, self.prototypes) / self.T
            class_loss = self.cross_entropy(logits_proto, label)

        # 更新原型
        with torch.no_grad():
            for i in range(n):
                cls = label[i].item()
                if cls == 3:
                    alpha = 0.7
                elif cls == 2:
                    alpha = 0.8
                elif cls == 1:
                    alpha = 0.85
                else:  # cls == 0
                    alpha = 0.9

                self.prototypes.data[cls] = (
                    alpha * self.prototypes.data[cls] +
                    (1 - alpha) * f_normed[i]
                )
                self.prototype_counts[cls] += 1

        # 总损失
        total_loss = main_loss - neg_loss
        
        # 如果要求返回目标，则返回多个值
        if return_targets:
            return total_loss, soft_targets, hard_neg_targets, all_pairs
        else:
            return total_loss