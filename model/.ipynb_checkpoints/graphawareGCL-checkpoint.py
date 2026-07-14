# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class InfoNCEGraph(nn.Module):
#     def __init__(self, in_channels, out_channels, class_num, mem_size, label_all, T=0.1):
#         super(InfoNCEGraph, self).__init__()
#         self.class_num = class_num
#         self.mem_size = mem_size
#         self.temperature = T

#         # 将输入特征 f 映射到统一空间
#         self.f_proj = nn.Sequential(
#             nn.Linear(in_channels, out_channels),
#             nn.ReLU(),
#             nn.Linear(out_channels, out_channels)
#         )

#         # 图结构编码器：将 [B, num_subset, V, V] → [B, D]
#         self.g_proj = nn.Sequential(
#             nn.Linear(16 * 16, 256),  # 假设 V=16
#             nn.ReLU(),
#             nn.Linear(256, out_channels)
#         )

#         # Memory Bank: 存储历史样本的 (f, graph, label)
#         self.register_buffer("feature_queue", torch.randn(mem_size, out_channels))
#         self.register_buffer("graph_queue", torch.randn(mem_size, out_channels))
#         self.register_buffer("label_queue", torch.zeros(mem_size, dtype=torch.long))
#         self.queue_ptr = 0

#         # Prototype 记忆：每类一个中心向量
#         self.register_buffer("prototypes", torch.zeros(class_num, out_channels))
#         self.prototype_updated = torch.zeros(class_num).bool().cuda()

#         # 初始化
#         self._init_queue(label_all)

#     def _init_queue(self, label_all):
#         if label_all is not None:
#             # 初始化 memory bank（可用训练集标签）
#             pass  # 可选：预填充
#         else:
#             print("[InfoNCEGraph] No label_all provided. Using random init.")

#     @torch.no_grad()
#     def dequeue_and_enqueue(self, f, g, label):
#         # f: [B, D], g: [B, D], label: [B]
#         B = f.size(0)
#         ptr = int(self.queue_ptr)
#         if ptr + B > self.mem_size:
#             # 回绕
#             tail = self.mem_size - ptr
#             self.feature_queue[ptr:] = f[:tail]
#             self.graph_queue[ptr:] = g[:tail]
#             self.label_queue[ptr:] = label[:tail]
#             self.feature_queue[:B-tail] = f[tail:]
#             self.graph_queue[:B-tail] = g[tail:]
#             self.label_queue[:B-tail] = label[tail:]
#             self.queue_ptr = (ptr + B) % self.mem_size
#         else:
#             self.feature_queue[ptr:ptr+B] = f
#             self.graph_queue[ptr:ptr+B] = g
#             self.label_queue[ptr:ptr+B] = label
#             self.queue_ptr = (ptr + B) % self.mem_size

#     @torch.no_grad()
#     def update_prototypes(self, f, label):
#         for i in range(self.class_num):
#             mask = (label == i)
#             if mask.sum() > 0:
#                 feat_i = f[mask].mean(0)
#                 if self.prototype_updated[i]:
#                     self.prototypes[i] = 0.9 * self.prototypes[i] + 0.1 * feat_i
#                 else:
#                     self.prototypes[i] = feat_i
#                     self.prototype_updated[i] = True

#     def forward(self, f, graph, label, input_index=None):
#         """
#         Args:
#             f: 特征向量 [B, in_channels] （如 256）
#             graph: 动态图结构 [B, num_subset, V, V] （如 [B, 3, 16, 16]）
#             label: 真实标签 [B]
#             input_index: 原始样本索引（用于去重）

#         Returns:
#             loss: scalar
#         """
#         device = f.device
#         B = f.size(0)

#         # 投影到统一空间
#         f_emb = self.f_proj(f)  # [B, D]
#         f_emb = F.normalize(f_emb, dim=-1)

#         # 编码 graph 结构
#         g_flat = graph.view(B, -1)  # [B, num_subset*V*V]
#         g_emb = self.g_proj(g_flat)  # [B, D]
#         g_emb = F.normalize(g_emb, dim=-1)

#         # ==========================
#         # 构造正负样本（对比学习）
#         # ==========================
#         queue_f = self.feature_queue.clone().detach()  # [M, D]
#         queue_g = self.graph_queue.clone().detach()    # [M, D]
#         queue_label = self.label_queue.clone().detach() # [M]

#         # 所有候选 keys
#         all_f = torch.cat([f_emb, queue_f], dim=0)  # [B+M, D]
#         all_g = torch.cat([g_emb, queue_g], dim=0)  # [B+M, D]
#         all_labels = torch.cat([label, queue_label], dim=0)  # [B+M]

#         # ==========================
#         # 使用 graph 调制相似性
#         # ==========================
#         # 1. 计算 f-f 相似度
#         sim_ff = f_emb @ all_f.T / self.temperature  # [B, B+M]

#         # 2. 计算 f-g 相似度（图结构对齐）
#         sim_fg = f_emb @ all_g.T / self.temperature  # [B, B+M]

#         # 3. 加权融合
#         alpha = 0.7  # 可学习参数
#         sim = alpha * sim_ff + (1 - alpha) * sim_fg

#         # ==========================
#         # 构造 labels（InfoNCE）
#         # ==========================
#         targets = []
#         for i in range(B):
#             pos_mask = (all_labels == label[i])
#             if input_index is not None:
#                 # 去除自身（同一 index）
#                 pos_mask[input_index[i]] = False
#             pos_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
#             if pos_idx.numel() == 0:
#                 # 至少保留一个正样本（自己）
#                 pos_idx = torch.tensor([i], device=device)
#             neg_mask = ~pos_mask
#             targets.append((pos_idx, neg_mask))
        
#         # InfoNCE Loss
#         loss = 0
#         for i in range(B):
#             pos_idx, neg_mask = targets[i]
#             logit = sim[i]  # [B+M]
#             # 正样本得分
#             pos_logit = torch.logsumexp(logit[pos_idx], dim=0)
#             # 所有得分
#             all_logit = torch.logsumexp(logit[neg_mask], dim=0)
#             loss -= (pos_logit - all_logit)

#         loss = loss / B

#         # ==========================
#         # 更新 memory bank 和 prototypes
#         # ==========================
#         self.dequeue_and_enqueue(f_emb, g_emb, label)
#         self.update_prototypes(f_emb, label)

#         return loss
    
    

    
    
    
    
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class GraphEncoder(nn.Module):
#     """
#     将动态图结构 [B, num_subset, V, V] 编码为向量 [B, D]
#     使用图卷积和池化，保留拓扑结构信息
#     """
#     def __init__(self, V=16, num_subset=3, hidden_dim=64, output_dim=256):
#         super(GraphEncoder, self).__init__()
#         self.V = V
#         self.num_subset = num_subset
#         self.hidden_dim = hidden_dim

#         # Step 1: 对每个 subset 的 adjacency matrix 做图卷积
#         # 输入: [B, num_subset, V, V] → reshape 为 [B, num_subset*V, V]
#         # 使用 1D Conv 在节点维度上操作（模拟图传播）

#         # 投影到隐空间
#         self.gc1 = nn.Conv1d(V, hidden_dim, kernel_size=1)  # [B, V, V] → [B, hid, V]
#         self.bn1 = nn.BatchNorm1d(hidden_dim)

#         # 更深层图交互
#         self.gc2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
#         self.bn2 = nn.BatchNorm1d(hidden_dim)

#         # 全局池化：聚合所有节点
#         self.pool = nn.AdaptiveAvgPool1d(1)  # [B, hid, V] → [B, hid, 1]

#         # 映射到输出维度
#         self.mlp = nn.Sequential(
#             nn.Linear(hidden_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, output_dim)
#         )

#     def forward(self, graph):
#         """
#         Args:
#             graph: [B, num_subset, V, V] 动态生成的多个子图（如不同关系）
#         Returns:
#             g_emb: [B, output_dim]
#         """
#         B = graph.size(0)
        
#         # 方法1: 对每个 subset 分别处理并平均
#         graph = graph.mean(1)  # [B, V, V]，融合多个子图关系
        
#         # 转置使节点在 channel 维度: [B, V, V] → [B, V, V]
#         x = graph  # adjacency matrix 直接作为输入
        
#         # 图卷积模拟：在节点维度上做线性变换（等价于 GCN 一次传播）
#         x = x.transpose(1, 2)  # [B, V, V] → [B, V, V], 准备对每个节点的邻接向量操作
#         x = F.relu(self.bn1(self.gc1(x)))  # [B, hid, V]
#         x = F.relu(self.bn2(self.gc2(x)))  # [B, hid, V]

#         # 转回 [B, V, hid] 并池化
#         x = x.transpose(1, 2)  # [B, V, hid]
#         x = x.transpose(1, 2)  # [B, hid, V]
#         x = self.pool(x)       # [B, hid, 1]
#         x = x.squeeze(-1)      # [B, hid]

#         # MLP 映射
#         g_emb = self.mlp(x)    # [B, output_dim]
#         g_emb = F.normalize(g_emb, dim=-1)  # L2 归一化
#         return g_emb


# class Structure_InfoNCEGraph(nn.Module):
#     def __init__(self, in_channels, out_channels, class_num, mem_size, label_all, T=1.5, V=16):
#         super(Structure_InfoNCEGraph, self).__init__()
#         self.class_num = class_num
#         self.mem_size = mem_size
#         self.temperature = T

#         # 特征投影器
#         self.f_proj = nn.Sequential(
#             nn.Linear(in_channels, out_channels),
#             nn.ReLU(),
#             nn.Linear(out_channels, out_channels)
#         )

#         # 替换为图卷积池化编码器
#         self.g_proj = GraphEncoder(V=V, output_dim=out_channels)

#         # Memory Bank
#         self.register_buffer("feature_queue", torch.randn(mem_size, out_channels))
#         self.register_buffer("graph_queue", torch.randn(mem_size, out_channels))
#         self.register_buffer("label_queue", torch.zeros(mem_size, dtype=torch.long))
#         self.queue_ptr = 0

#         # Prototype 记忆
#         self.register_buffer("prototypes", torch.zeros(class_num, out_channels))
#         self.prototype_updated = torch.zeros(class_num).bool().cuda()

#         self._init_queue(label_all)

#     def _init_queue(self, label_all):
#         if label_all is not None:
#             pass  # 可选初始化
#         else:
#             print("[InfoNCEGraph] No label_all provided. Using random init.")

#     @torch.no_grad()
#     def dequeue_and_enqueue(self, f, g, label):
#         B = f.size(0)
#         ptr = int(self.queue_ptr)
#         if ptr + B > self.mem_size:
#             tail = self.mem_size - ptr
#             self.feature_queue[ptr:] = f[:tail]
#             self.graph_queue[ptr:] = g[:tail]
#             self.label_queue[ptr:] = label[:tail]
#             self.feature_queue[:B-tail] = f[tail:]
#             self.graph_queue[:B-tail] = g[tail:]
#             self.label_queue[:B-tail] = label[tail:]
#             self.queue_ptr = (ptr + B) % self.mem_size
#         else:
#             self.feature_queue[ptr:ptr+B] = f
#             self.graph_queue[ptr:ptr+B] = g
#             self.label_queue[ptr:ptr+B] = label
#             self.queue_ptr = (ptr + B) % self.mem_size

#     @torch.no_grad()
#     def update_prototypes(self, f, label):
#         for i in range(self.class_num):
#             mask = (label == i)
#             if mask.sum() > 0:
#                 feat_i = f[mask].mean(0)
#                 if self.prototype_updated[i]:
#                     self.prototypes[i] = 0.9 * self.prototypes[i] + 0.1 * feat_i
#                 else:
#                     self.prototypes[i] = feat_i
#                     self.prototype_updated[i] = True

#     def forward(self, f, graph, label, input_index=None):
#         """
#         Args:
#             f: [B, in_channels] 如 256-dim 特征
#             graph: [B, num_subset, V, V] 动态图结构
#             label: [B]
#             input_index: [B] 原始索引（去重用）
#         """
#         device = f.device
#         B = f.size(0)

#         # 投影特征
#         f_emb = self.f_proj(f)
#         f_emb = F.normalize(f_emb, dim=-1)

#         # 使用图卷积编码图结构
#         g_emb = self.g_proj(graph)  # [B, out_channels]

#         # ==========================
#         # 构造对比对
#         # ==========================
#         queue_f = self.feature_queue.clone().detach()
#         queue_g = self.graph_queue.clone().detach()
#         queue_label = self.label_queue.clone().detach()

#         all_f = torch.cat([f_emb, queue_f], dim=0)  # [B+M, D]
#         all_g = torch.cat([g_emb, queue_g], dim=0)
#         all_labels = torch.cat([label, queue_label], dim=0)

#         # # 融合相似性：特征 + 图结构
#         # alpha = 0.7
#         # # sim = alpha * (f_emb @ all_f.T) + (1 - alpha) * (f_emb @ all_g.T)
#         # sim = alpha * (f_emb @ all_f.T) + (1 - alpha) * (g_emb @ all_g.T)
#         # sim = sim / self.temperature  # [B, B+M]
        
        
#         sim_ff = f_emb @ all_f.T / self.temperature  # [B, B+M]

# # 2. 结构相似度（cosine）
#         sim_gg = g_emb @ all_g.T / self.temperature  # [B, B+M]

# # 3. 动态门控：用结构相似度作为“置信度”，控制特征相似度的强度
#         gate = torch.sigmoid(sim_gg)  # 将结构相似度转为 [0,1] 的置信权重

# # 4. 软性融合：只有结构也相似时，才强拉近
#         sim = gate * sim_ff  # ← 没有 alpha！
        
        
        

#         # ==========================
#         # InfoNCE Loss
#         # ==========================
#         loss = 0
#         for i in range(B):
#             pos_mask = (all_labels == label[i])
#             if input_index is not None:
#                 pos_mask[input_index[i]] = False  # 去除自身
#             pos_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
#             if pos_idx.numel() == 0:
#                 pos_idx = torch.tensor([i], device=device)

#             logit = sim[i]
#             pos_logit = torch.logsumexp(logit[pos_idx], dim=0)
#             neg_mask = ~pos_mask
#             all_logit = torch.logsumexp(logit[neg_mask], dim=0)
#             loss -= (pos_logit - all_logit)

#         loss = loss / B

#         # 更新 memory
#         self.dequeue_and_enqueue(f_emb, g_emb, label)
#         self.update_prototypes(f_emb, label)

#         return loss




# import torch
# import torch.nn as nn
# from torch import einsum
# import math
# import random
# import torch
# import torch.nn as nn
# from torch import einsum, positive
# import math
# import random
# import numpy as np
# import torch.nn.functional as F


# class GraphEncoder(nn.Module):
#     """
#     将动态图结构 [B, num_subset, V, V] 编码为向量 [B, D]
#     使用图卷积和池化，保留拓扑结构信息
#     """
#     def __init__(self, V=16, num_subset=3, hidden_dim=64, output_dim=256):
#         super(GraphEncoder, self).__init__()
#         self.V = V
#         self.num_subset = num_subset
#         self.hidden_dim = hidden_dim

#         # Step 1: 对每个 subset 的 adjacency matrix 做图卷积
#         # 输入: [B, num_subset, V, V] → reshape 为 [B, num_subset*V, V]
#         # 使用 1D Conv 在节点维度上操作（模拟图传播）

#         # 投影到隐空间
#         self.gc1 = nn.Conv1d(V, hidden_dim, kernel_size=1)  # [B, V, V] → [B, hid, V]
#         self.bn1 = nn.BatchNorm1d(hidden_dim)

#         # 更深层图交互
#         self.gc2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
#         self.bn2 = nn.BatchNorm1d(hidden_dim)

#         # 全局池化：聚合所有节点
#         self.pool = nn.AdaptiveAvgPool1d(1)  # [B, hid, V] → [B, hid, 1]

#         # 映射到输出维度
#         self.mlp = nn.Sequential(
#             nn.Linear(hidden_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, output_dim)
#         )
        
        
#         self._initialize_weights()

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv1d):
#                 nn.init.normal_(m.weight, 0, math.sqrt(2. / (m.out_channels * m.kernel_size[0])))
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.Linear):
#                 nn.init.normal_(m.weight, 0, math.sqrt(2. / m.out_features))
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)

#     def forward(self, graph):
#         """
#         Args:
#             graph: [B, num_subset, V, V] 动态生成的多个子图（如不同关系）
#         Returns:
#             g_emb: [B, output_dim]
#         """
#         B = graph.size(0)
        
#         # 方法1: 对每个 subset 分别处理并平均
#         graph = graph.mean(1)  # [B, V, V]，融合多个子图关系
        
#         # 转置使节点在 channel 维度: [B, V, V] → [B, V, V]
#         x = graph  # adjacency matrix 直接作为输入
        
#         # 图卷积模拟：在节点维度上做线性变换（等价于 GCN 一次传播）
#         x = x.transpose(1, 2)  # [B, V, V] → [B, V, V], 准备对每个节点的邻接向量操作
#         x = F.relu(self.bn1(self.gc1(x)))  # [B, hid, V]
#         x = F.relu(self.bn2(self.gc2(x)))  # [B, hid, V]

#         # 转回 [B, V, hid] 并池化
#         x = x.transpose(1, 2)  # [B, V, hid]
#         x = x.transpose(1, 2)  # [B, hid, V]
#         x = self.pool(x)       # [B, hid, 1]
#         x = x.squeeze(-1)      # [B, hid]

#         # MLP 映射
#         g_emb = self.mlp(x)    # [B, output_dim]
#         g_emb = F.normalize(g_emb, dim=-1)  # L2 归一化
#         return g_emb







# class Structure_InfoNCEGraph(nn.Module):
#     def __init__(self, in_channels=128, out_channels=256, mem_size=256,
#                  positive_num=64, negative_num=128, T=1.6, class_num=4, label_all=[], V=16):
#         super(Structure_InfoNCEGraph, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.mem_size = mem_size
#         self.positive_num = positive_num
#         self.negative_num = negative_num
#         self.T = T
#         self.class_num = class_num

#         # -----------------------------
#         # 特征变换层：f 和 g 分别处理
#         # -----------------------------
#         self.trans_f = nn.Linear(in_channels, out_channels)
#         # self.trans_g = nn.Linear(in_channels, out_channels)
#         self.trans_g = GraphEncoder(V=V, output_dim=out_channels)

#         # 初始化
#         nn.init.normal_(self.trans_f.weight, 0, math.sqrt(2. / out_channels))
#         nn.init.zeros_(self.trans_f.bias)
#         # nn.init.normal_(self.trans_g.weight, 0, math.sqrt(2. / out_channels))
#         # nn.init.zeros_(self.trans_g.bias)

#         # -----------------------------
#         # Memory Bank：f 和 g 各自的 bank
#         # -----------------------------
#         self.Bank_f = nn.Parameter(torch.zeros((mem_size, out_channels)), requires_grad=False)
#         self.Bank_g = nn.Parameter(torch.zeros((mem_size, out_channels)), requires_grad=False)

#         # 标签队列
#         self.label_all = torch.from_numpy(np.array(label_all))  # (mem_size,)
#         self.bank_flag = nn.Parameter(torch.zeros(len(self.label_all)), requires_grad=False)

#         # 损失函数
#         self.cross_entropy = nn.CrossEntropyLoss()

#         # -----------------------------
#         # 原型（可选，用于分类损失）
#         # -----------------------------
#         self.prototypes_f = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
#         self.prototypes_g = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
#         self.prototype_counts = torch.zeros(class_num)

#         # 类别感知动量（根据你的设置）
#         self.momentum_dict = {3: 0.7, 2: 0.8, 1: 0.85, 0: 0.9}  # cls: momentum

#     def forward(self, f, g, label, input_index):
#         """
#         f: (n, c)  # 第一个视图特征
#         g: (n, c)  # 第二个视图特征
#         label: (n,)  # 真实标签
#         input_index: (n,)  # 在 memory bank 中的位置
#         """
#         device = f.device
#         n = f.size(0)

#         # ----------------------------------
#         # Step 1: 特征变换 + L2 归一化
#         # ----------------------------------
#         f_emb = self.trans_f(f)  # (n, out_channels)
#         g_emb = self.trans_g(g)

#         f_normed = f_emb / f_emb.norm(dim=-1, p=2, keepdim=True)  # L2 归一化
#         g_normed = g_emb / g_emb.norm(dim=-1, p=2, keepdim=True)

#         # 更新 memory bank
#         self.Bank_f[input_index] = f_normed.detach()
#         self.Bank_g[input_index] = g_normed.detach()
#         self.bank_flag[input_index] = 1

#         # ----------------------------------
#         # Step 2: 获取 bank 中的标签
#         # ----------------------------------
#         bank_label = self.label_all.to(device)  # (mem_size,)
#         positive_mask = (label.view(n, 1) == bank_label.view(1, -1)).float()  # (n, mem_size)
#         negative_mask = 1 - positive_mask

#         # 应用 bank_flag（只考虑已填充的位置）
#         valid_mask = self.bank_flag.view(1, -1)  # (1, mem_size)
#         positive_mask = positive_mask * valid_mask
#         negative_mask = negative_mask * valid_mask

#         # ----------------------------------
#         # Step 3: 对 f 和 g 分别做对比学习
#         # ----------------------------------
#         loss_f = self._compute_contrastive_loss(f_normed, self.Bank_f, positive_mask, negative_mask, device)
#         loss_g = self._compute_contrastive_loss(g_normed, self.Bank_g, positive_mask, negative_mask, device)

#         total_loss = loss_f + loss_g

#         # ----------------------------------
#         # Step 4: 更新 prototypes（可选）
#         # ----------------------------------
#         with torch.no_grad():
#             for i in range(n):
#                 cls = label[i].item()
#                 alpha = self.momentum_dict.get(cls, 0.9)

#                 # 更新 f 的 prototype
#                 self.prototypes_f[cls] = alpha * self.prototypes_f[cls] + (1 - alpha) * f_normed[i]
#                 # 更新 g 的 prototype
#                 self.prototypes_g[cls] = alpha * self.prototypes_g[cls] + (1 - alpha) * g_normed[i]

#                 self.prototype_counts[cls] += 1

#         return total_loss

#     def _compute_contrastive_loss(self, normed_features, memory_bank, positive_mask, negative_mask, device):
#         n = normed_features.size(0)
#         all_pairs = einsum('nc,mc->nm', normed_features, memory_bank)  # [n, mem_size]

#         total_loss = 0.0
#         count = 0

#         for i in range(n):
#             if positive_mask[i].sum() < self.positive_num or negative_mask[i].sum() < self.negative_num:
#                 continue

#         # 提取正样本
#             pos_sim = torch.masked_select(all_pairs[i], positive_mask[i].bool())
#             pos_hard = pos_sim.topk(self.positive_num, largest=False)[0]  # 最小的 K+（最难正样本）

#         # 提取负样本
#             neg_sim = torch.masked_select(all_pairs[i], negative_mask[i].bool())
#             neg_hard = neg_sim.topk(self.negative_num, largest=True)[0]     # 最大的 K-（最难负样本）
#             neg_random = neg_sim[torch.randperm(len(neg_sim))[:self.negative_num]]

#         # 构造两个组合：hard negative 和 random negative
#             for neg_samples in [neg_hard, neg_random]:
#             # 构造 logits: 每个正样本 vs 所有负样本（+自己）
#             # 我们要为每个正样本构造一个分类任务：它是正类（index=0），其余是负类
#             # 所以 logits = [pos_sim_j, neg_samples[0], ..., neg_samples[K-1]]
#                 for j in range(self.positive_num):
#                     logits = torch.cat([pos_hard[j: j+1], neg_samples], dim=0)  # [1 + K-]
#                     logits = logits.unsqueeze(0) / self.T  # [1, C]
#                     label = torch.zeros(1, dtype=torch.long, device=device)    # label=0 表示第一个是正样本
#                     total_loss += self.cross_entropy(logits, label)
#                     count += 1

#         if count == 0:
#             return torch.zeros([], device=device, requires_grad=True)
#         return total_loss / count






import torch
import torch.nn as nn
from torch import einsum
import math
import random
import torch
import torch.nn as nn
from torch import einsum, positive
import math
import random
import numpy as np
import torch.nn.functional as F


class GraphEncoder(nn.Module):
    """
    将动态图结构 [B, num_subset, V, V] 编码为向量 [B, D]
    使用图卷积和池化，保留拓扑结构信息
    """
    def __init__(self, V=16, num_subset=3, hidden_dim=64, output_dim=256):
        super(GraphEncoder, self).__init__()
        self.V = V
        self.num_subset = num_subset
        self.hidden_dim = hidden_dim

        # Step 1: 对每个 subset 的 adjacency matrix 做图卷积
        # 输入: [B, num_subset, V, V] → reshape 为 [B, num_subset*V, V]
        # 使用 1D Conv 在节点维度上操作（模拟图传播）

        # 投影到隐空间
        self.gc1 = nn.Conv1d(V, hidden_dim, kernel_size=1)  # [B, V, V] → [B, hid, V]
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        # 更深层图交互
        self.gc2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # 全局池化：聚合所有节点
        self.pool = nn.AdaptiveAvgPool1d(1)  # [B, hid, V] → [B, hid, 1]

        # 映射到输出维度
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
        
        
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.normal_(m.weight, 0, math.sqrt(2. / (m.out_channels * m.kernel_size[0])))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, math.sqrt(2. / m.out_features))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, graph):
        """
        Args:
            graph: [B, num_subset, V, V] 动态生成的多个子图（如不同关系）
        Returns:
            g_emb: [B, output_dim]
        """
        B = graph.size(0)
        
        # 方法1: 对每个 subset 分别处理并平均
        graph = graph.mean(1)  # [B, V, V]，融合多个子图关系
        
        # 转置使节点在 channel 维度: [B, V, V] → [B, V, V]
        x = graph  # adjacency matrix 直接作为输入
        
        # 图卷积模拟：在节点维度上做线性变换（等价于 GCN 一次传播）
        x = x.transpose(1, 2)  # [B, V, V] → [B, V, V], 准备对每个节点的邻接向量操作
        x = F.relu(self.bn1(self.gc1(x)))  # [B, hid, V]
        x = F.relu(self.bn2(self.gc2(x)))  # [B, hid, V]

        # 转回 [B, V, hid] 并池化
        x = x.transpose(1, 2)  # [B, V, hid]
        x = x.transpose(1, 2)  # [B, hid, V]
        x = self.pool(x)       # [B, hid, 1]
        x = x.squeeze(-1)      # [B, hid]

        # MLP 映射
        g_emb = self.mlp(x)    # [B, output_dim]
        g_emb = F.normalize(g_emb, dim=-1)  # L2 归一化
        return g_emb







class Structure_InfoNCEGraph(nn.Module):
    def __init__(self, in_channels=128, out_channels=256, mem_size=256,
                 positive_num=64, negative_num=128, T=1.6, class_num=4, label_all=[], V=16):
        super(Structure_InfoNCEGraph, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mem_size = mem_size
        self.positive_num = positive_num
        self.negative_num = negative_num
        self.T = T
        self.class_num = class_num
        self.T_soft=0.5

        # -----------------------------
        # 特征变换层：f 和 g 分别处理
        # -----------------------------
        self.trans_f = nn.Linear(256, out_channels)
        # self.trans_g = nn.Linear(in_channels, out_channels)
        self.trans_g = GraphEncoder(V=V, output_dim=out_channels)

        # 初始化
        nn.init.normal_(self.trans_f.weight, 0, math.sqrt(2. / out_channels))
        nn.init.zeros_(self.trans_f.bias)
        # nn.init.normal_(self.trans_g.weight, 0, math.sqrt(2. / out_channels))
        # nn.init.zeros_(self.trans_g.bias)

        # -----------------------------
        # Memory Bank：f 和 g 各自的 bank
        # -----------------------------
        self.Bank_f = nn.Parameter(torch.zeros((mem_size, out_channels)), requires_grad=False)
        self.Bank_g = nn.Parameter(torch.zeros((mem_size, out_channels)), requires_grad=False)

        # 标签队列
        self.label_all = torch.from_numpy(np.array(label_all))  # (mem_size,)
        self.bank_flag = nn.Parameter(torch.zeros(len(self.label_all)), requires_grad=False)

        # 损失函数
        self.cross_entropy = nn.CrossEntropyLoss()

        # -----------------------------
        # 原型（可选，用于分类损失）
        # -----------------------------
        self.prototypes_f = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
        self.prototypes_g = nn.Parameter(torch.zeros(class_num, out_channels), requires_grad=False)
        self.prototype_counts = torch.zeros(class_num)

        # 类别感知动量（根据你的设置）
        self.momentum_dict = {3: 0.7, 2: 0.8, 1: 0.85, 0: 0.9}  # cls: momentum

    def forward(self, xp, graph, label, input_index=None):
    # """
    # Args:
    #     f: [B, in_channels] 特征向量
    #     graph: [B, num_subset, V, V] 动态图结构
    #     label: [B] 标签（可选，用于可解释性或辅助监督）
    #     input_index: [B] 在 memory bank 中的索引
    # Returns:
    #     loss: 标量，融合的对比损失
    # """
        device = f.device
        B = f.size(0)

    # -----------------------------
    # Step 1: 特征与图结构编码
    # -----------------------------
        f_emb = self.trans_f(xp)                    # [B, D]
        f_emb = F.normalize(f_emb, dim=-1)

        g_emb = self.trans_g(graph)                # [B, D], 来自 GraphEncoder
        g_emb = F.normalize(g_emb, dim=-1)

    # -----------------------------
    # Step 2: 更新 Memory Bank
    # -----------------------------
        if input_index is not None:
            self.Bank_f[input_index] = f_emb.detach()
            self.Bank_g[input_index] = g_emb.detach()
            self.bank_flag[input_index] = 1.0

    # 获取 memory bank 中的向量
        queue_f = self.Bank_f.detach()             # [M, D]
        queue_g = self.Bank_g.detach()             # [M, D]

    # 拼接当前 batch + memory bank
        all_f = torch.cat([f_emb, queue_f], dim=0) # [B+M, D]
        all_g = torch.cat([g_emb, queue_g], dim=0) # [B+M, D]

    # -----------------------------
    # Step 3: 构建 Soft Targets（来自图结构）
    # -----------------------------
    # 使用 g_emb 的相似度作为 soft targets
    # 即：结构相似的样本，应具有更高的对齐概率
        with torch.no_grad():
        # 计算图结构相似度矩阵: [B, B+M]
            sim_gg = einsum('bd,md->bm', g_emb, all_g)  # [B, B+M]
        
        # 可选：使用温度参数控制分布锐度
            sim_gg = sim_gg / self.T_soft  # self.T_soft 可设为 0.1 ~ 0.5
        
        # 移除自相关（可选）
            sim_gg[:, :B][torch.arange(B), torch.arange(B)] = -1e9  # 避免 self-loops 影响

        # 生成 soft targets（归一化为概率分布）
            soft_targets = F.softmax(sim_gg, dim=-1)  # [B, B+M]

    # -----------------------------
    # Step 4: 计算模型预测（f → all_f）
    # -----------------------------
    # 特征相似度：f_emb vs all_f
        sim_ff = einsum('bd,md->bm', f_emb, all_f) / self.T  # [B, B+M], InfoNCE 温度

    # -----------------------------
    # Step 5: Soft Contrastive Loss（KL 形式）
    # -----------------------------
    # 方法 1: 直接最小化 KL(p || q)，等价于交叉熵
        loss = - (soft_targets * F.log_softmax(sim_ff, dim=-1)).sum(dim=-1).mean()

    # -----------------------------
    # Optional: 辅助硬标签损失（可选，用于监督微调）
    # -----------------------------
    # 如果你仍想保留类别监督，可以加一个辅助损失
        if label is not None and hasattr(self, 'prototypes_f'):
            with torch.no_grad():
                bank_label = self.label_all.to(device)
                positive_mask = (label.view(-1,1) == bank_label.view(1,-1)).float()
                if input_index is not None:
                    positive_mask[:, input_index] = 0  # 避免重复
                positive_mask = positive_mask * self.bank_flag.view(1, -1)
    
            sim_with_bank = f_emb @ queue_f.T / self.T
            hard_loss = F.cross_entropy(sim_with_bank, positive_mask, reduction='mean')
            loss = loss + 0.1 * hard_loss  # 权重可调

    # -----------------------------
    # Optional: 更新原型（可选）
    # -----------------------------
        with torch.no_grad():
            for i in range(B):
                cls = label[i].item()
                alpha = self.momentum_dict.get(cls, 0.9)
                self.prototypes_f[cls] = alpha * self.prototypes_f[cls] + (1 - alpha) * f_emb[i]
                self.prototypes_g[cls] = alpha * self.prototypes_g[cls] + (1 - alpha) * g_emb[i]

        return loss

    
    
    
    
    
    
    
    
    
    
    
    
    
