import torch
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def valid(config, net, val_loader, criterion):
    device = next(net.parameters()).device
    net.eval()

    total_loss = 0.0
    all_true = []
    all_score = []   # positive-class probability
    all_pred = []

    for pack in val_loader:
        images = pack["imgs"].to(device)            # (B,C,H,W)
        labels = pack["labels"].to(device).long()   # (B,)

        # if model expects 3-ch
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        logits = net(images)                        # (B,num_classes)
        loss = criterion(logits, labels)
        total_loss += float(loss.item())

        probs = torch.softmax(logits, dim=1)        # (B,num_classes)
        pred = probs.argmax(dim=1)                  # (B,)

        # collect for metrics
        all_true.append(labels.detach().cpu())
        all_pred.append(pred.detach().cpu())

        # AUC: take prob of class 1 (positive class)
        if config.class_num == 2:
            all_score.append(probs[:, 1].detach().cpu())
        else:
            # 多分类 AUC 需要 one-vs-rest/ovo；先不默认算，避免误用
            pass

    avg_loss = total_loss / max(len(val_loader), 1)

    y_true = torch.cat(all_true).numpy()
    y_pred = torch.cat(all_pred).numpy()

    # confusion matrix for binary classification
    if config.class_num != 2:
        # 你如果确实要多分类，我可以再给你 macro/micro 指标版本
        raise ValueError("This metric block assumes binary classification (class_num=2).")

    # TN, FP, FN, TP
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()

    eps = 1e-6
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    sen = tp / (tp + fn + eps)   # sensitivity / recall
    spe = tn / (tn + fp + eps)   # specificity
    pre = tp / (tp + fp + eps)   # precision
    f1 = 2 * pre * sen / (pre + sen + eps)

    # AUC
    if len(all_score) > 0:
        y_score = torch.cat(all_score).numpy()
        # roc_auc_score requires both classes present
        auc = roc_auc_score(y_true, y_score) if len(set(y_true.tolist())) == 2 else float("nan")
    else:
        auc = float("nan")

    return [avg_loss, acc, sen, spe, auc, pre, f1]
