import os
import argparse
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscrete
from monai.data import DataLoader, CacheDataset, load_decathlon_datalist

from train import build_model, build_transforms, PATCH_SIZE
from utils import _derive_base_name_from_path


def confusion_counts(pred: torch.Tensor, label: torch.Tensor):
    """Voxel-wise TP/FP/FN/TN between two binary tensors of the same shape."""
    pred = pred.bool()
    label = label.bool()
    tp = (pred & label).sum().item()
    fp = (pred & ~label).sum().item()
    fn = (~pred & label).sum().item()
    tn = (~pred & ~label).sum().item()
    return tp, fp, fn, tn


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int):
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
    return precision, recall, iou, f1


def threshold_free_metrics(probs: torch.Tensor, label: torch.Tensor):
    """AUROC/AUPRC from continuous probabilities vs. binary labels; nan if only one class is present."""
    y_true = label.flatten().numpy().astype(int)
    y_score = probs.flatten().numpy()
    if y_true.min() == y_true.max():
        return float("nan"), float("nan")
    return roc_auc_score(y_true, y_score), average_precision_score(y_true, y_score)


def evaluate(model, val_loader, case_ids, device, threshold=0.5):
    """Run sliding-window inference over the val split and score each case plus an overall micro-average."""
    post = AsDiscrete(threshold=threshold)
    rows = []
    agg_tp = agg_fp = agg_fn = agg_tn = 0
    all_probs, all_labels = [], []

    model.eval()
    with torch.no_grad():
        for case_id, batch in zip(case_ids, tqdm(val_loader, desc="Evaluating", dynamic_ncols=True)):
            inputs = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = sliding_window_inference(inputs, PATCH_SIZE, 4, model)
            pred = post(outputs)
            label_bin = post(labels)

            tp, fp, fn, tn = confusion_counts(pred, label_bin)
            agg_tp += tp
            agg_fp += fp
            agg_fn += fn
            agg_tn += tn

            probs_cpu = outputs.detach().cpu().flatten()
            label_cpu = label_bin.detach().cpu().flatten()
            auroc, auprc = threshold_free_metrics(probs_cpu, label_cpu)
            all_probs.append(probs_cpu)
            all_labels.append(label_cpu)

            precision, recall, iou, f1 = metrics_from_counts(tp, fp, fn, tn)
            rows.append({
                "case": case_id, "precision": precision, "recall": recall,
                "iou": iou, "f1": f1, "auroc": auroc, "auprc": auprc,
            })

    precision, recall, iou, f1 = metrics_from_counts(agg_tp, agg_fp, agg_fn, agg_tn)
    overall_auroc, overall_auprc = threshold_free_metrics(torch.cat(all_probs), torch.cat(all_labels))
    rows.append({
        "case": "OVERALL", "precision": precision, "recall": recall,
        "iou": iou, "f1": f1, "auroc": overall_auroc, "auprc": overall_auprc,
    })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained segmentation model on the valmodel split.")
    parser.add_argument("--net", default="unet", choices=["unet", "unetr", "dynunet", "segresnet"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-json", default="dataset.json")
    parser.add_argument("--model-path", default=None, help="Checkpoint path. Defaults to models/best_metric_model{net}_{split}.pth")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    split_name = args.split_json.replace(".json", "")
    model_name = f"{args.net}_{split_name}"
    model_path = args.model_path or os.path.join("models", f"best_metric_model{model_name}.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    _, val_transforms = build_transforms()
    datasets_json = os.path.join(args.data_dir, args.split_json)
    val_files = load_decathlon_datalist(datasets_json, True, "valmodel")
    case_ids = [_derive_base_name_from_path(f["image"]) for f in val_files]

    val_ds = CacheDataset(
        data=val_files, transform=val_transforms, cache_num=len(val_files), cache_rate=1.0, num_workers=args.num_workers
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.net, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Loaded checkpoint: {model_path}")

    results_df = evaluate(model, val_loader, case_ids, device, threshold=args.threshold)

    os.makedirs(args.output_dir, exist_ok=True)
    results_csv = os.path.join(args.output_dir, f"eval_metrics_{model_name}.csv")
    results_df.to_csv(results_csv, index=False)
    print(f"Saved metrics to {results_csv}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
