from importlib_metadata import requires
import torch
import torch.nn as nn
from torch import einsum, positive
import math
import random
import numpy as np
###best in_channels=128, out_channels=256, mem_size=256, positive_num=64, negative_num=128, T=1.6, class_num=4

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam



class InfoNCEGraph(nn.Module):
    def __init__(self, in_channels=128, out_channels=256, mem_size=256, positive_num=64, negative_num=128, T=1.6, class_num=4, label_all=[]):
        super(InfoNCEGraph, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mem_size = mem_size
        self.positive_num = positive_num
        self.negative_num = negative_num
        self.T = T
        ####------------
        self.class_num = class_num
        #------------------------------------
        self.trans = nn.Linear(in_channels, out_channels)
        self.Bank = nn.Parameter(
            torch.zeros((mem_size, out_channels)), requires_grad=False
        )
        # self.label_all = np.array(label_all)
        self.label_all = torch.from_numpy(np.array(label_all))
        nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
        nn.init.zeros_(self.trans.bias)
        self.bank_flag = nn.Parameter(
            torch.zeros(len(self.label_all)), requires_grad=False
            ) 
        self.cross_entropy = nn.CrossEntropyLoss()
        # self.cross_entropy = nn.CrossEntropyLoss(label_smoothing=0.1)
        ###--------------------
        self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
        self.prototype_counts = torch.zeros(class_num)  # 每个类别的样本计数器
        self.momentum = 0.85
        ###---------------------------


    def forward(self, f, label, input_index):
        # f: n c label: n
        n, _ = f.size()
        f = self.trans(f)
        device = f.device
        f_norm = f.norm(dim=-1, p=2, keepdim=True)
        f_normed = f / f_norm
        self.Bank[input_index] = f_normed.detach()
        self.bank_flag[input_index] = 1

        all_pairs = einsum('n c, m c -> n m', f_normed, self.Bank)
        bank_label = self.label_all.to(label.device) # mem_size
        positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).view(n, self.mem_size) # n mem_size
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
            negative_pairs_hard = negative_pairs.sort(dim=-1, descending=True)[0][:self.negative_num].view(1, 1, self.negative_num)\
                .expand(-1, self.positive_num, -1)
#     #--------------------------------------------------        
#             k_hard = 64
#             hard_negatives = negative_pairs.sort(descending=True)[0][:k_hard]

#             remaining_idx = negative_pairs.argsort(descending=True)[k_hard:]
#             random_idx = torch.randperm(len(remaining_idx))[: (self.negative_num - k_hard)]
#             soft_negatives = negative_pairs[remaining_idx[random_idx]]

#             mixed_negatives = torch.cat([hard_negatives, soft_negatives])

# # ✅ 关键修复：reshape + expand 变成 3D
#             negative_pairs_hard = mixed_negatives.view(1, 1, -1) \
#                                 .expand(1, self.positive_num, -1)
# #--------------------------------------------------------------------------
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
        #####----------------------------
        with torch.no_grad():
            for i in range(n):
                cls = label[i].item()
                
                ##--------------
                # if self.prototype_counts[cls] < 50: 
                #     # 前50个样本使用较小的动量
                #     alpha = 0.5
                # elif self.prototype_counts[cls] < 100:  # 中间阶段稍微增加动量
                #     alpha = 0.7
                # else:
                #     alpha = 0.9  # 样本足够多时，保持较高的稳定性
                #----------------------------------------------
                    
                    
                ##----------------------
                if cls == 3:  # 最小类（190 样本）
                    alpha = 0.7  # 更快更新
                elif cls == 2:  # 300 样本
                    alpha = 0.8###原 0.8
                elif cls == 1:  # 400 样本
                    alpha = 0.85###原0.85
                else:  # 1000 样本，稳定更新
                    alpha = 0.9
                self.prototypes[cls] = (
                 alpha * self.prototypes[cls] +
                (1 - alpha) *  f_normed[i]
            )
                ###——--------------------------------------
                
                #--------------------------------
                # if self.prototype_counts[cls] == 0:
                #     self.prototypes[cls] = f_normed[i].clone()
                # else:
                #     self.prototypes[cls] = (
                #         self.momentum * self.prototypes[cls] +
                #         (1 - self.momentum) * f_normed[i]
                #     )
                #---------------------------------------
                self.prototype_counts[cls] += 1

        # 构建类别级正负例
        proto_labels = torch.arange(self.class_num, device=device)
        class_sim_matrix = einsum('c d, n d -> c n', self.prototypes, f_normed)  # class_num x n
        class_sim_matrix = class_sim_matrix / self.T

        # 每个样本的真实类别作为正例
        # logits = class_sim_matrix.t()
        # class_loss = self.cross_entropy(class_sim_matrix, label.unsqueeze(0).expand(self.class_num, -1))
        # class_sim_matrix: [class_num, n]
# 我们转置一下变成 [n, class_num]
        logits = class_sim_matrix.t()  # [n, class_num]

# label: [n], 每个样本的类别
        class_loss = self.cross_entropy(logits, label)
        total_loss = loss + class_loss
        
        return total_loss
    ###-----------------------------


        # return loss