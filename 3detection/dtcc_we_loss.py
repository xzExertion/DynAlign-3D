import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedSupConLoss(nn.Module):
    """
    Weighted Supervised Contrastive Loss

    Args:
        temperature: contrastive temperature
        base_temperature: normalization temperature
        ignore_index: background class id (SUNRGBD 默认365)

    Input:
        features : [N,C]
        labels   : [N]
        confidence : [N]
    """

    def __init__(self, temperature=0.07, base_temperature=0.07, ignore_index=365, eps=1e-8):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, features, labels, confidence=None):
        device = features.device

        # Normalize feature
        features = F.normalize(features, dim=1)

        # Similarity matrix
        logits = torch.matmul(features, features.t())
        logits = logits / self.temperature

        # Numerical Stable
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()

        # Label and positive mask
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.t()).float()

        # Remove background
        valid_mask = (labels.squeeze() < self.ignore_index).float()
        valid_mask = valid_mask.unsqueeze(1)
        mask = mask * valid_mask

        # Remove self
        logits_mask = torch.ones_like(mask)
        logits_mask.fill_diagonal_(0)
        mask = mask * logits_mask

        # Denominator
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + self.eps)

        # Positive number
        positive_num = mask.sum(1)
        positive_num = torch.clamp(positive_num, min=1)

        # Mean log prob
        mean_log_prob = (mask * log_prob).sum(1)
        mean_log_prob = mean_log_prob / positive_num

        # SupCon Loss
        loss = -(self.temperature / self.base_temperature) * mean_log_prob

        # Confidence Weight
        if confidence is not None:
            confidence = confidence.float()
            confidence = torch.sqrt(confidence + 1e-6)
            loss = loss * confidence

        # Ignore background for final reduction
        loss = loss * valid_mask.squeeze()
        loss = loss.sum() / (valid_mask.sum() + self.eps)

        return loss


_supcon_loss = None


def get_supcon_loss(device, ignore_index=365):
    """确保全局只初始化一次 Loss 实例"""
    global _supcon_loss
    if _supcon_loss is None:
        _supcon_loss = WeightedSupConLoss(
            temperature=0.07,
            base_temperature=0.07,
            ignore_index=ignore_index
        ).to(device)
    return _supcon_loss


def dtcc_pc_img_text(pair_img_output, pc_output, text_output):
    device = pair_img_output["pair_img_feat"].device

    # 初始化/获取全局 Loss 实例
    supcon_loss = get_supcon_loss(
        device=device,
        ignore_index=text_output["text_feat"].shape[0]
    )

    # 1. 提取图像特征
    img_feat = pair_img_output["pair_img_feat"]
    img_label = pair_img_output["pair_img_label"]
    img_prob = pair_img_output["pair_img_prob"]

    # 2. 提取点云特征
    pc_feat = pc_output["pc_feat"]
    pc_label = pc_output["pc_label"]
    pc_prob = pc_output["pc_prob"]

    # 3. 提取文本特征并构造伪概率
    text_feat = text_output["text_feat"]
    text_label = text_output["text_label"]
    text_prob = torch.ones(text_label.shape, device=device, dtype=torch.float)

    # 计算动态置信度阈值 (中位数过滤)
    all_prob = torch.cat([img_prob, pc_prob])
    conf_thresh = torch.quantile(all_prob.detach().float(), 0.5)
    conf_thresh = torch.clamp(conf_thresh, min=0.25, max=0.70)

    # 过滤图像预测框
    img_keep = img_prob > conf_thresh
    img_feat = img_feat[img_keep]
    img_label = img_label[img_keep]
    img_prob = img_prob[img_keep]

    # 图像 TopK 保底机制
    if img_feat.shape[0] < 5:
        k = min(5, pair_img_output["pair_img_prob"].shape[0])
        _, idx = torch.topk(pair_img_output["pair_img_prob"], k=k)
        img_feat = pair_img_output["pair_img_feat"][idx]
        img_label = pair_img_output["pair_img_label"][idx]
        img_prob = pair_img_output["pair_img_prob"][idx]

    # 过滤点云预测框
    pc_keep = pc_prob > conf_thresh
    pc_feat = pc_feat[pc_keep]
    pc_label = pc_label[pc_keep]
    pc_prob = pc_prob[pc_keep]

    # 点云 TopK 保底机制
    if pc_feat.shape[0] < 5:
        k = min(5, pc_output["pc_prob"].shape[0])
        _, idx = torch.topk(pc_output["pc_prob"], k=k)
        pc_feat = pc_output["pc_feat"][idx]
        pc_label = pc_output["pc_label"][idx]
        pc_prob = pc_output["pc_prob"][idx]

    # 当前 Batch 点云包含的文本类别（正样本 Anchor）
    unique_cls = torch.unique(pc_label).long()
    batch_text_feat = text_feat[unique_cls]
    batch_text_label = text_label[unique_cls]
    batch_text_prob = torch.ones_like(batch_text_label, dtype=torch.float)

    # 随机抽取负样本类别的文本特征
    class_num = text_feat.shape[0]
    remain = list(set(range(class_num)) - set(unique_cls.cpu().tolist()))
    random.shuffle(remain)
    remain = remain[:30]

    if len(remain) > 0:
        remain = torch.tensor(remain, device=device, dtype=torch.long)
        batch_text_feat = torch.cat([batch_text_feat, text_feat[remain]], dim=0)
        batch_text_label = torch.cat([batch_text_label, text_label[remain]], dim=0)
        batch_text_prob = torch.cat([
            batch_text_prob, 
            torch.ones(remain.shape[0], device=device)
        ], dim=0)

    # 拼接三模态数据进行全局联合对齐
    features = torch.cat([batch_text_feat, pc_feat, img_feat], dim=0)
    labels = torch.cat([batch_text_label, pc_label, img_label], dim=0)
    confidence = torch.cat([batch_text_prob, pc_prob, img_prob], dim=0)

    # 归一化并计算最终加权对比损失
    features = F.normalize(features, dim=1)
    loss = supcon_loss(features, labels, confidence)

    # 兼容原有的 dtcc_loss 接口解包逻辑
    return loss, torch.zeros_like(loss)