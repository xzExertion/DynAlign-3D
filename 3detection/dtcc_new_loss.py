from models.DETR.matcher import build_matcher
import torch.nn.functional as F
import torch
from torch import logit, nn
from criterion import Matcher
from utils.dist import all_reduce_average
from utils.box_util import generalized_box3d_iou
import random

class_prob_statistic = {}
class_prob_num = {}


def cal_sim(z_i,z_j,temperature):
    z_i = z_i / z_i.norm(dim=len(z_i.shape)-1, keepdim=True)
    z_j = z_j / z_j.norm(dim=len(z_j.shape)-1, keepdim=True)
    return z_i @ z_j.t() / temperature

def DTCC_loss(
        objs,
        temperature=0.07,
        hard_negative_k=20,
        label_smoothing=0.1):

    device = objs.device

    criterion = nn.CrossEntropyLoss(
        reduction="none",
        label_smoothing=label_smoothing
    ).to(device)

    total_loss = 0.
    valid_cnt = 0

    feat_dim = objs.shape[1] - 2

    for obj_ind in range(objs.shape[0]):

        obj = objs[obj_ind]

        obj_feat = obj[:feat_dim]

        obj_cls = obj[-2]

        obj_score = obj[-1].detach()

        pos_inds = torch.where(objs[:, -2] == obj_cls)[0]

        pos_inds = pos_inds[pos_inds != obj_ind]

 
        neg_inds = torch.where(objs[:, -2] != obj_cls)[0]

        if len(neg_inds) == 0:
            continue

        neg_feats = objs[neg_inds, :feat_dim]

        neg_sim = cal_sim(
            obj_feat,
            neg_feats,
            temperature
        )

        k = min(hard_negative_k, neg_sim.shape[0])

        hard_neg_sim, _ = torch.topk(
            neg_sim,
            k=k,
            largest=True
        )

        if len(pos_inds) > 0:

            pos_feats = objs[pos_inds, :feat_dim]

            pos_sim = cal_sim(
                obj_feat,
                pos_feats,
                temperature
            )

        else:

            # 没有positive
            pos_sim = torch.tensor(
                [1.0 / temperature],
                device=device
            )

        logits = torch.cat([

            pos_sim.unsqueeze(1),

            hard_neg_sim.repeat(
                pos_sim.shape[0],
                1
            )

        ], dim=1)

        labels = torch.zeros(
            logits.shape[0],
            dtype=torch.long,
            device=device
        )

        loss = criterion(
            logits,
            labels
        )

    
        weight = torch.sqrt(obj_score + 1e-6)

        loss = loss.mean() * weight

        total_loss += loss

        valid_cnt += 1

    if valid_cnt == 0:
        return torch.tensor(
            0.,
            device=device,
            requires_grad=True
        )

    total_loss /= valid_cnt

    return total_loss
    
def dtcc_pc_img_text(pair_img_output, pc_output, text_output):

    assert torch.sum(pair_img_output["pair_img_label"] - pc_output["pc_label"]) == 0
    assert torch.sum(pair_img_output["pair_img_prob"] - pc_output["pc_prob"]) == 0

    class_num = 365

   
    pair_img_feat = pair_img_output["pair_img_feat"]
    pair_img_label = pair_img_output["pair_img_label"].unsqueeze(1)
    pair_img_prob = pair_img_output["pair_img_prob"].unsqueeze(1)

    pair_img_objs = torch.cat(
        [pair_img_feat, pair_img_label, pair_img_prob],
        dim=1
    )

  
    pc_feat = pc_output["pc_feat"]
    pc_label = pc_output["pc_label"].unsqueeze(1)
    pc_prob = pc_output["pc_prob"].unsqueeze(1)

    pc_objs = torch.cat(
        [pc_feat, pc_label, pc_prob],
        dim=1
    )


    all_prob = torch.cat([
        pair_img_objs[:, -1],
        pc_objs[:, -1]
    ])

    conf_thresh = torch.quantile(
        all_prob.detach(),
        0.5
    )

    conf_thresh = torch.clamp(
        conf_thresh,
        min=0.25,
        max=0.70
    )


    valid_ind = torch.where(
        (pair_img_objs[:, -2] < class_num) &
        (pair_img_objs[:, -1] > conf_thresh)
    )[0]

    pair_img_objs = pair_img_objs[valid_ind]

    if pair_img_objs.shape[0] < 10:

        score, idx = torch.topk(
            pair_img_output["pair_img_prob"],
            min(10, pair_img_output["pair_img_prob"].shape[0])
        )

        pair_img_objs = torch.cat([
            pair_img_feat[idx],
            pair_img_label[idx],
            pair_img_prob[idx]
        ], dim=1)


    valid_ind = torch.where(
        (pc_objs[:, -2] < class_num) &
        (pc_objs[:, -1] > conf_thresh)
    )[0]

    pc_objs = pc_objs[valid_ind]

    if pc_objs.shape[0] < 10:

        score, idx = torch.topk(
            pc_output["pc_prob"],
            min(10, pc_output["pc_prob"].shape[0])
        )

        pc_objs = torch.cat([
            pc_feat[idx],
            pc_label[idx],
            pc_prob[idx]
        ], dim=1)


    text_feat = text_output["text_feat"]

    text_label = text_output["text_label"].unsqueeze(1)

    text_prob = torch.ones_like(text_label)

    text_objs = torch.cat([
        text_feat,
        text_label,
        text_prob
    ], dim=1)

    unique_cls = torch.unique(
        pc_objs[:, -2]
    ).long()

    unique_cls = unique_cls[
        unique_cls < class_num
    ]

    unique_text_objs = text_objs[unique_cls]

    remain_num = max(
        20,
        50 - unique_text_objs.shape[0]
    )

    remain_num = min(
        remain_num,
        class_num
    )

    rand_cls = random.sample(
        range(class_num),
        remain_num
    )

    rand_cls = torch.tensor(
        rand_cls,
        device=text_objs.device
    )

    rand_text_objs = text_objs[rand_cls]

    text_objs = torch.cat([
        unique_text_objs,
        rand_text_objs
    ], dim=0)

    dtcc_group_1 = torch.cat([
        text_objs,
        pc_objs
    ], dim=0)

    dtcc_group_2 = torch.cat([
        pc_objs,
        pair_img_objs
    ], dim=0)

    dtcc_loss_1 = DTCC_loss(
        dtcc_group_1
    )

    dtcc_loss_2 = DTCC_loss(
        dtcc_group_2
    )

    return dtcc_loss_1, dtcc_loss_2