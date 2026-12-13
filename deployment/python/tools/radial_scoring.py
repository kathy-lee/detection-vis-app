"""RADIal accuracy as the app scores it (train/evaluate.py: GetFullMetrics at IoU 0.5 over
5-100 m, and the freespace mIoU over the first 124 rows, 0-50 m), rewritten in NumPy so the
benchmark needs neither the backend nor PyTorch; tested equal to the app's code."""
import numpy as np

from radar_detector.networks.t_fftradnet.common import boxes_of, box_nms

THRESHOLDS = np.arange(0.1, 0.96, 0.1)  # the app's sweep, float steps included
NMS_IOU = 0.05  # process_predictions_FFT's default, which GetFullMetrics uses


def _iou(box, boxes):
    inter = (np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
             * np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None))
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter)


def _counts(candidates, labels, threshold, range_min, range_max, iou_threshold):
    tp = fp = fn = 0
    for pred, label in zip(candidates, labels):
        boxes = np.zeros((0, 4))
        if len(pred):
            boxes = boxes_of(box_nms(np.asarray(pred, np.float64), threshold, NMS_IOU))
            boxes = boxes[(boxes[:, 1] >= range_min) & (boxes[:, 1] <= range_max)]
        label = np.asarray(label, np.float64)
        if len(label):
            label = label[(label[:, 0] >= range_min) & (label[:, 0] <= range_max)]
        gt = boxes_of(label) if len(label) else np.zeros((0, 4))
        if len(gt) and len(boxes):
            used = np.zeros(len(gt), bool)
            for box in boxes:
                hits = _iou(box, gt) >= iou_threshold
                if hits.any():
                    tp += 1
                    used |= hits
                else:
                    fp += 1
            fn += int(np.sum(~used))
        elif not len(gt):
            fp += len(boxes)
        else:
            fn += len(gt)
    return tp, fp, fn


def radial_scores(candidates, box_labels, freespace_pred, freespace_true,
                  range_min=5, range_max=100, iou_threshold=0.5) -> dict:
    """candidates: per frame, decoded points [range_m, azimuth_deg, score] before
    thresholding and NMS; box_labels: per frame, rows starting [range_m, azimuth_deg].
    Returns AP, AR and freespace_mIoU in percent."""
    precision, recall = [], []
    for threshold in THRESHOLDS:
        tp, fp, fn = _counts(candidates, box_labels, threshold, range_min, range_max, iou_threshold)
        precision.append(tp / (tp + fp) if tp else 0)
        recall.append(tp / (tp + fn) if tp else 0)
    ious = []
    for pred, true in zip(freespace_pred, freespace_true):
        pred, true = pred[:124].reshape(-1), true[:124].reshape(-1)
        inter = np.sum(pred & true)
        ious.append(np.divide(inter, np.sum(true) + np.sum(pred) - inter))
    return {"AP": float(np.mean(precision)) * 100, "AR": float(np.mean(recall)) * 100,
            "freespace_mIoU": float(np.mean(ious)) * 100}
