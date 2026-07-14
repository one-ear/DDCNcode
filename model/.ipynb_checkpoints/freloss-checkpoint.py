from importlib_metadata import requires
import torch
import torch.nn as nn
import torch.fft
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

class InfoNCEGraph(nn.Module):
    def __init__(self, in_channels=128, out_channels=256, mem_size=256, positive_num=64, negative_num=128, T=1.6, class_num=4, label_all=[]):
        super(InfoNCEGraph, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mem_size = mem_size
        self.positive_num = positive_num
        self.negative_num = negative_num
        self.T = T
        self.class_num = class_num
        
        # Transform layer
        self.trans = nn.Linear(in_channels, out_channels)
        
        # Memory bank
        self.Bank = nn.Parameter(torch.zeros((mem_size, out_channels)), requires_grad=False)
        
        # Label storage
        self.label_all = torch.from_numpy(np.array(label_all)).long()
        
        # Initialization
        nn.init.normal_(self.trans.weight, 0, math.sqrt(2. / class_num))
        nn.init.zeros_(self.trans.bias)
        
        # Flags for memory bank usage
        self.bank_flag = nn.Parameter(torch.zeros(len(self.label_all)), requires_grad=False)
        
        # Cross-entropy loss
        self.cross_entropy = nn.CrossEntropyLoss()
        
        # Prototypes for each class
        self.prototypes = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
        self.prototype_counts = torch.zeros(class_num)
        self.momentum = 0.85
        
        # Frequency learning parameters
        self.freq_loss_weight = 0.5  # Weight for frequency domain loss

        # 频域投影层（移到 init）
        self.freq_proj = nn.Linear(3, out_channels)  # 假设使用 mean pooling

    def forward(self, f, label, input_index, raw_signal=None):
        """
        Args:
            f: [n, in_channels] GCN 输出的节点/图特征
            label: [n] 标签
            input_index: [n] memory bank 索引
            raw_signal: [n, seq_len, 3] 原始 x,y,z 时序信号（可选）
        """
        n = f.size(0)
        device = f.device

        # Transform features
        f = self.trans(f)
        f_norm = f.norm(dim=-1, p=2, keepdim=True)
        f_normed = f / (f_norm + 1e-8)

        # Update memory bank
        self.Bank[input_index] = f_normed.detach()
        self.bank_flag[input_index] = 1

        # ========== 1. 时域对比损失（原逻辑）==========
        all_pairs = torch.einsum('n c, m c -> n m', f_normed, self.Bank)
        bank_label = self.label_all.to(device)
        positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).float()
        negative_mask = 1 - positive_mask
        positive_mask = positive_mask * self.bank_flag.view(1, -1)
        negative_mask = negative_mask * self.bank_flag.view(1, -1)

        combined_pairs_list = []
        for i in range(n):
            pos_sim = all_pairs[i][positive_mask[i] > 0.5]
            neg_sim = all_pairs[i][negative_mask[i] > 0.5]

            if len(pos_sim) < self.positive_num or len(neg_sim) < self.negative_num:
                continue

            pos_hard = pos_sim.sort(descending=False)[0][:self.positive_num]
            neg_hard = neg_sim.sort(descending=True)[0][:self.negative_num]

            # 随机负样本
            neg_rand_idx = torch.randperm(len(neg_sim))[:self.negative_num]
            neg_rand = neg_sim[neg_rand_idx]

            # 组合
            pair_hh = torch.cat([pos_hard.unsqueeze(0), neg_hard.unsqueeze(0).expand(self.positive_num, -1)], dim=1)
            pair_hr = torch.cat([pos_hard.unsqueeze(0), neg_rand.unsqueeze(0).expand(self.positive_num, -1)], dim=1)
            combined_pairs_list.append(pair_hh)
            combined_pairs_list.append(pair_hr)

        if len(combined_pairs_list) == 0:
            instance_loss = f.new_zeros((), requires_grad=True)
        else:
            combined_pairs = torch.cat(combined_pairs_list, dim=0)
            combined_label = torch.zeros(combined_pairs.size(0), device=device, dtype=torch.long)
            instance_loss = self.cross_entropy(combined_pairs / self.T, combined_label)

        # ========== 2. 原型更新 ==========
        with torch.no_grad():
            for i in range(n):
                cls = label[i].item()
                if cls == 3:
                    alpha = 0.7
                elif cls == 2:
                    alpha = 0.8
                elif cls == 1:
                    alpha = 0.85
                else:
                    alpha = 0.9
                self.prototypes[cls] = alpha * self.prototypes[cls] + (1 - alpha) * f_normed[i]

        # ========== 3. 类别级对比损失 ==========
        class_sim_matrix = torch.einsum('c d, n d -> c n', self.prototypes, f_normed)
        logits = class_sim_matrix.t()
        class_loss = self.cross_entropy(logits / self.T, label)

        # ========== 4. 频域对比损失（仅当 raw_signal 存在）==========
        freq_loss = f.new_zeros((), requires_grad=True)
        if raw_signal is not None and self.freq_loss_weight > 0:
            B, N, C = raw_signal.shape  # [n, seq_len, 3]
            assert B == n, f"Batch size mismatch: f {n} vs raw_signal {B}"

            # FFT on time dimension (dim=1)
            raw_freq = torch.fft.rfft(raw_signal, dim=1)  # [n, N//2+1, 3]
            raw_freq_amp = raw_freq.abs()  # 幅值
            freq_pooled = raw_freq_amp.mean(dim=1)  # [n, 3]

            # 投影到高维
            f_freq_embed = self.freq_proj(freq_pooled)  # [n, out_channels]
            f_freq_normed = f_freq_embed / (f_freq_embed.norm(dim=-1, keepdim=True) + 1e-8)

            # 相似度矩阵
            freq_sim_matrix = torch.einsum('i d, j d -> i j', f_freq_normed, f_freq_normed.detach())

            # 正负样本 mask
            label_i = label.unsqueeze(1)
            label_j = label.unsqueeze(0)
            freq_positive_mask = (label_i == label_j).float() * (1 - torch.eye(n, device=device))  # 排除自对比
            freq_negative_mask = 1 - freq_positive_mask

            # 安全采样
            freq_pos_list = []
            freq_neg_list = []

            for i in range(n):
                pos_sim = freq_sim_matrix[i][freq_positive_mask[i] > 0.5]
                neg_sim = freq_sim_matrix[i][freq_negative_mask[i] > 0.5]

                if len(pos_sim) == 0 or len(neg_sim) == 0:
                    continue

                hard_pos = pos_sim.sort(descending=False)[0][0:1]  # 最难正样本
                hard_neg = neg_sim.sort(descending=True)[0][0:1]    # 最难负样本

                freq_pos_list.append(hard_pos)
                freq_neg_list.append(hard_neg)

            if len(freq_pos_list) > 0:
                pos = torch.cat(freq_pos_list)
                neg = torch.cat(freq_neg_list)
                logits_freq = (pos - neg) / self.T
                freq_loss = -torch.log(torch.sigmoid(logits_freq) + 1e-8).mean()

        # ========== 5. 总损失 ==========
        total_loss = instance_loss + class_loss + self.freq_loss_weight * freq_loss

        return total_loss