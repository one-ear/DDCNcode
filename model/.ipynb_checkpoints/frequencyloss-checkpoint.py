import torch
import torch.nn as nn
from torch import einsum
import math
import random
import numpy as np


class InfoNCEFrequency(nn.Module):
    def __init__(self, in_channels=256, out_channels=256, mem_size=256,
                 positive_num=64, negative_num=128, T=1.5, class_num=4, label_all=[]):
        super(InfoNCEFrequency, self).__init__()
        self.in_channels = in_channels  # 注意：fre 是 [N, 256, 16]
        self.out_channels = out_channels
        self.mem_size = mem_size
        self.positive_num = positive_num
        self.negative_num = negative_num
        self.T = T
        self.class_num = class_num

        # 特征投影（可选）
        self.trans = nn.Linear(in_channels, out_channels)
        
        # Memory Bank: 存储历史样本的 frequency embedding
        self.Bank = nn.Parameter(
            torch.zeros((mem_size, out_channels)), requires_grad=False
        )

        # 标签记录
        self.label_all = torch.from_numpy(np.array(label_all)) if len(label_all) > 0 else None
        self.bank_flag = nn.Parameter(
            torch.zeros(mem_size), requires_grad=False  # 标记哪些位置已写入
        )

        # 初始化
        nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / out_channels))
        nn.init.zeros_(self.trans.bias)

        # 类原型（频率空间中的类中心）
        self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
        self.prototype_counts = torch.zeros(class_num)
        
        # 不同类别的动量策略（根据类别样本数调整）
        self.momentum_dict = {0: 0.9, 1: 0.85, 2: 0.8, 3: 0.7}  # 大类 → 小类，动量递减

        # 损失函数
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, fre, label, input_index):
        """
        Args:
            fre: frequency features [N, C, V] = [32, 256, 16]
            label: ground truth labels [N]
            input_index: index in memory bank [N]
        Returns:
            total_loss
        """
        N, C, V = fre.shape
        device = fre.device

        # -------------------------------
        # Step 1: 节点聚合 → 图级频域 embedding [N, C]
        # -------------------------------
        # 方法：全局平均池化（GAP）
        f = fre.mean(dim=-1)  # [N, C] = [32, 256]

        # 可选：注意力池化（更优）
        # alpha = torch.softmax(fre.transpose(-1, -2), dim=-1)  # [N, V, C]
        # f = torch.einsum('ncv,nvc->nc', fre, alpha)

        # -------------------------------
        # Step 2: 投影到对比空间
        # -------------------------------
        f_proj = self.trans(f)  # [N, D]
        f_norm = f_proj.norm(dim=-1, p=2, keepdim=True)
        f_normed = f_proj / (f_norm + 1e-8)  # [N, D]

        # -------------------------------
        # Step 3: 更新 Memory Bank
        # -------------------------------
        self.Bank[input_index] = f_normed.detach()
        self.bank_flag[input_index] = 1

        # -------------------------------
        # Step 4: 计算相似度矩阵
        # -------------------------------
        similarity_matrix = einsum('n d, m d -> n m', f_normed, self.Bank)  # [N, mem_size]
        similarity_matrix = similarity_matrix / self.T

        # 获取 memory bank 中样本的标签
        if self.label_all is not None:
            bank_label = self.label_all.to(device)
            positive_mask = (label.view(N, 1) == bank_label.view(1, -1)).float()  # [N, mem_size]
            negative_mask = 1 - positive_mask
        else:
            # 如果没有全局标签，暂时用全1（慎用）
            positive_mask = torch.ones_like(similarity_matrix)
            negative_mask = torch.zeros_like(similarity_matrix)

        # 只考虑已写入的位置
        positive_mask = positive_mask * self.bank_flag.view(1, -1)
        negative_mask = negative_mask * self.bank_flag.view(1, -1)

        # -------------------------------
        # Step 5: Hard Mining + 构造对比对
        # -------------------------------
        combined_pairs_list = []
        label_instance_list = []

        for i in range(N):
            pos_sim = similarity_matrix[i][positive_mask[i] > 0]  # 所有正样本相似度
            neg_sim = similarity_matrix[i][negative_mask[i] > 0]  # 所有负样本相似度

            if len(pos_sim) == 0 or len(neg_sim) < self.negative_num:
                continue

    # 选择 hardest positive (最小相似度)
            pos_selected = pos_sim.min()

    # 选择 hardest negative (最大相似度)
            neg_hard, _ = torch.topk(neg_sim, self.negative_num, largest=True, sorted=False)

    # 构造 logits: [pos, neg1, ..., negK]
            logits_i = torch.cat([pos_selected.unsqueeze(0), neg_hard], dim=0)  # [1 + negative_num]
            combined_pairs_list.append(logits_i)
            label_instance_list.append(0)  # 正样本在 index 0

        if len(combined_pairs_list) == 0:
            loss_instance = torch.zeros(1, device=device)
        else:
            combined_pairs = torch.stack(combined_pairs_list, dim=0)  # [M, 1+negative_num]
            label_instance = torch.tensor(label_instance_list, device=device, dtype=torch.long)
            loss_instance = self.cross_entropy(combined_pairs, label_instance)

        # -------------------------------
        # Step 6: 更新类原型（frequency prototypes）
        # -------------------------------
        with torch.no_grad():
            for i in range(N):
                cls = label[i].item()
                alpha = self.momentum_dict.get(cls, 0.85)
                if self.prototype_counts[cls] == 0:
                    self.prototypes[cls] = f_normed[i].clone()
                else:
                    self.prototypes[cls] = (
                        alpha * self.prototypes[cls] +
                        (1 - alpha) * f_normed[i]
                    )
                self.prototype_counts[cls] += 1

        # -------------------------------
        # Step 7: 类级别对比损失
        # -------------------------------
        # 计算当前样本与各类原型的相似度
        proto_sim = einsum('c d, n d -> c n', self.prototypes, f_normed) / self.T  # [class_num, N]
        logits = proto_sim.t()  # [N, class_num]
        loss_class = self.cross_entropy(logits, label)

        # -------------------------------
        # Step 8: 总损失
        # -------------------------------
        total_loss = loss_instance + loss_class
        # total_loss = loss_instance + loss_class

        return total_loss