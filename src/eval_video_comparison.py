"""Evaluate Original (MobileNetV2 + vote) vs Temporal (MobileNetV2 + Optical Flow + vote)
pipelines on `real_video.mp4` and `real_video_2.mp4` against locked ground-truth intervals.

Does NOT modify or overwrite any existing files in results_exp2/, models_exp2/, or the submission ZIP.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from infer_video_temporal import run_pipeline_on_video


def expand_gt(gt_entry: Dict[str, object]) -> List[str]:
    total = int(gt_entry["decoded_frames"])
    labels = ["unknown"] * total
    for seg in gt_entry["intervals"]:
        for i in range(int(seg["start"]), min(total, int(seg["end"]) + 1)):
            labels[i] = str(seg["label"])
    return labels


def count_switches(seq: List[str]) -> int:
    filtered = [s for s in seq if s in ("standing", "walking")]
    return sum(1 for i in range(1, len(filtered)) if filtered[i] != filtered[i - 1])


def score_run(res: Dict[str, object], gt_labels: List[str]) -> Dict[str, object]:
    recs = res["records"]
    n = min(len(recs), len(gt_labels))

    eval_pairs = []      # (gt, smooth_pred) for labeled frames where person was detected
    eval_all_pairs = []  # (gt, smooth_pred) for ALL labeled frames (no_person counts as miss)
    raw_pairs = []
    cm = {"standing": {"standing": 0, "walking": 0}, "walking": {"standing": 0, "walking": 0}}

    for i in range(n):
        gt = gt_labels[i]
        if gt not in ("standing", "walking"):
            continue
        sp = str(recs[i]["smooth_label"])
        rp = str(recs[i]["raw_label"])
        eval_all_pairs.append((gt, sp))
        if sp in ("standing", "walking"):
            eval_pairs.append((gt, sp))
            cm[gt][sp] += 1
        if rp in ("standing", "walking"):
            raw_pairs.append((gt, rp))

    det_labeled = len(eval_pairs)
    all_labeled = len(eval_all_pairs)
    acc_on_det = sum(1 for g, p in eval_pairs if g == p) / max(1, det_labeled)
    acc_on_all = sum(1 for g, p in eval_all_pairs if g == p) / max(1, all_labeled)
    raw_acc = sum(1 for g, p in raw_pairs if g == p) / max(1, len(raw_pairs))

    per_class = {}
    for cls in ("standing", "walking"):
        other = "walking" if cls == "standing" else "standing"
        tp = cm[cls][cls]
        fp = cm[other][cls]
        fn = cm[cls][other]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support_detected": tp + fn,
        }

    macro_f1 = float(np.mean([per_class["standing"]["f1"], per_class["walking"]["f1"]]))
    raw_switches = count_switches([str(r["raw_label"]) for r in recs[:n]])
    smooth_switches = count_switches([str(r["smooth_label"]) for r in recs[:n]])

    return {
        "frames_total": res["frames_total"],
        "frames_detected": res["frames_detected"],
        "detection_rate_pct": res["detection_rate_pct"],
        "labeled_frames_total": all_labeled,
        "labeled_frames_detected": det_labeled,
        "accuracy_on_detected": round(acc_on_det, 4),
        "accuracy_all_labeled": round(acc_on_all, 4),
        "raw_accuracy_on_detected": round(raw_acc, 4),
        "macro_f1_on_detected": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "raw_switches": raw_switches,
        "smooth_switches": smooth_switches,
        "cpu_fps": res["cpu_fps"],
        "avg_det_ms": res["avg_det_ms"],
        "avg_flow_ms": res["avg_flow_ms"],
        "avg_cls_ms": res["avg_cls_ms"],
        "processing_sec": res["processing_sec"],
    }


def draw_panel(frame: np.ndarray, rec: Dict[str, object], title: str, gt: str, show_motion: bool) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    label = str(rec["smooth_label"])
    conf = float(rec["smooth_conf"])
    color = (46, 204, 113) if label == "walking" else ((255, 165, 0) if label == "standing" else (160, 160, 160))

    box = rec.get("box")
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

    # Top banner
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (w, 86), (18, 18, 18), -1)
    cv2.addWeighted(ov, 0.78, out, 0.22, 0, out)
    cv2.putText(out, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(out, f"{label.upper()}  {conf * 100:.1f}%", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
    if show_motion:
        sub = f"MN:{float(rec['p_walk_mobilenet']):.2f} M:{float(rec['motion_score']):.2f} Fuse:{float(rec['p_walk_used']):.2f} v:{rec['vote_ratio']}"
    else:
        sub = f"MN:{float(rec['p_walk_mobilenet']):.2f} raw:{rec['raw_label']} v:{rec['vote_ratio']}"
    cv2.putText(out, sub, (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 225, 225), 1, cv2.LINE_AA)

    # Bottom GT banner
    ov2 = out.copy()
    cv2.rectangle(ov2, (0, h - 34), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(ov2, 0.78, out, 0.22, 0, out)
    match_txt = ""
    if gt in ("standing", "walking") and label in ("standing", "walking"):
        match_txt = "  [OK]" if gt == label else "  [ERR]"
        m_color = (46, 204, 113) if gt == label else (60, 60, 255)
    else:
        m_color = (190, 190, 190)
    cv2.putText(out, f"f={rec['frame']} t={rec['time_sec']:.2f}s | GT: {gt.upper()}{match_txt}", (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.46, m_color, 1, cv2.LINE_AA)
    return out


def save_side_by_side_video(
    video_path: Path,
    base_res: Dict[str, object],
    temp_res: Dict[str, object],
    gt_labels: List[str],
    out_path: Path,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h))

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(base_res["records"]) or i >= len(temp_res["records"]):
            break
        gt = gt_labels[i] if i < len(gt_labels) else "unknown"
        left = draw_panel(frame, base_res["records"][i], "ORIGINAL (MobileNetV2 + Vote)", gt, show_motion=False)
        right = draw_panel(frame, temp_res["records"][i], "TEMPORAL (Flow + Fusion + Vote)", gt, show_motion=True)
        # Vertical divider line
        combined = np.hstack([left, right])
        cv2.line(combined, (w, 0), (w, h), (255, 255, 255), 2)
        writer.write(combined)
        i += 1
    cap.release()
    writer.release()
    print(f"[OK] Saved side-by-side comparison video: {out_path} ({i} frames)")


def save_timeline_plot(
    video_name: str,
    base_res: Dict[str, object],
    temp_res: Dict[str, object],
    gt_labels: List[str],
    out_path: Path,
) -> None:
    br = base_res["records"]
    tr = temp_res["records"]
    n = min(len(br), len(tr), len(gt_labels))
    t = [float(br[i]["time_sec"]) for i in range(n)]

    gt_y = [1.0 if gt_labels[i] == "walking" else (0.0 if gt_labels[i] == "standing" else np.nan) for i in range(n)]
    p_mn = [float(br[i]["p_walk_mobilenet"]) if float(br[i]["p_walk_mobilenet"]) >= 0 else np.nan for i in range(n)]
    mot = [float(tr[i]["motion_score"]) if tr[i]["box"] is not None else np.nan for i in range(n)]
    p_fu = [float(tr[i]["p_walk_used"]) if float(tr[i]["p_walk_used"]) >= 0 else np.nan for i in range(n)]

    b_sm = [1.0 if br[i]["smooth_label"] == "walking" else (0.0 if br[i]["smooth_label"] == "standing" else np.nan) for i in range(n)]
    t_sm = [1.0 if tr[i]["smooth_label"] == "walking" else (0.0 if tr[i]["smooth_label"] == "standing" else np.nan) for i in range(n)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)

    # Shade GT standing intervals for instant visual clarity
    in_stand = False
    s_start = 0.0
    for i in range(n):
        if gt_labels[i] == "standing" and not in_stand:
            in_stand = True
            s_start = t[i]
        elif gt_labels[i] != "standing" and in_stand:
            in_stand = False
            ax1.axvspan(s_start, t[i], color="#f39c12", alpha=0.14, label="GT: Standing" if s_start == next((t[j] for j in range(n) if gt_labels[j] == "standing"), -1) else "")
            ax2.axvspan(s_start, t[i], color="#f39c12", alpha=0.14)
    if in_stand:
        ax1.axvspan(s_start, t[-1], color="#f39c12", alpha=0.14)
        ax2.axvspan(s_start, t[-1], color="#f39c12", alpha=0.14)

    ax1.plot(t, p_mn, color="#8e44ad", linewidth=1.2, alpha=0.8, label="MobileNetV2 P(walking)")
    ax1.plot(t, mot, color="#2980b9", linewidth=1.5, alpha=0.9, label="Optical-Flow Motion Score (EMA)")
    ax1.plot(t, p_fu, color="#27ae60", linewidth=1.6, label="Fused P(walking)")
    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("Score / Prob")
    ax1.set_title(f"{video_name} — Appearance vs Optical Flow vs Fused Probability")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.step(t, gt_y, where="post", color="#2c3e50", linewidth=2.5, alpha=0.55, label="Ground Truth")
    ax2.step(t, b_sm, where="post", color="#e67e22", linewidth=1.6, label="Original Smoothed (N=12)")
    ax2.step(t, t_sm, where="post", color="#27ae60", linewidth=2.0, linestyle="-", label="Temporal Fused Smoothed (N=12)")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Standing", "Walking"])
    ax2.set_ylim(-0.2, 1.2)
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Predicted Activity")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved timeline plot: {out_path}")


def motion_distribution_stats(res: Dict[str, object], gt_labels: List[str]) -> Dict[str, object]:
    stats = {}
    for cls in ("standing", "walking"):
        vals_low, vals_full, vals_bg, vals_shift = [], [], [], []
        for i, r in enumerate(res["records"]):
            if i < len(gt_labels) and gt_labels[i] == cls and r["box"] is not None:
                vals_low.append(float(r["lower_flow_pct"]))
                vals_full.append(float(r["full_flow_pct"]))
                vals_bg.append(float(r["bg_flow_px"]))
                vals_shift.append(float(r["bbox_shift_pct"]))
        if vals_low:
            stats[cls] = {
                "n": len(vals_low),
                "lower_flow_pct_median": round(float(np.median(vals_low)), 3),
                "lower_flow_pct_p25_p75": [round(float(np.percentile(vals_low, 25)), 3), round(float(np.percentile(vals_low, 75)), 3)],
                "full_flow_pct_median": round(float(np.median(vals_full)), 3),
                "bg_flow_px_median": round(float(np.median(vals_bg)), 3),
                "bbox_shift_pct_median": round(float(np.median(vals_shift)), 3),
            }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-motion", type=float, default=0.45)
    ap.add_argument("--low-thresh", type=float, default=0.35)
    ap.add_argument("--high-thresh", type=float, default=1.45)
    ap.add_argument("--ema-alpha", type=float, default=0.25)
    ap.add_argument("--smooth-window", type=int, default=12)
    ap.add_argument("--tag", type=str, default="default")
    args = ap.parse_args()

    out_dir = Path("results_temporal")
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_all = json.loads((out_dir / "ground_truth.json").read_text(encoding="utf-8"))

    full_summary = {
        "params": {
            "w_motion": args.w_motion,
            "low_thresh": args.low_thresh,
            "high_thresh": args.high_thresh,
            "ema_alpha": args.ema_alpha,
            "smooth_window": args.smooth_window,
            "tag": args.tag,
        },
        "videos": {},
    }

    for vname in ("real_video.mp4", "real_video_2.mp4"):
        vp = Path(vname)
        gt_labels = expand_gt(gt_all[vname])
        print(f"\n================ {vname} ================")
        base_res = run_pipeline_on_video(vp, smooth_window=args.smooth_window, use_temporal=False)
        temp_res = run_pipeline_on_video(
            vp,
            smooth_window=args.smooth_window,
            use_temporal=True,
            w_motion=args.w_motion,
            low_thresh=args.low_thresh,
            high_thresh=args.high_thresh,
            ema_alpha=args.ema_alpha,
        )

        base_m = score_run(base_res, gt_labels)
        temp_m = score_run(temp_res, gt_labels)
        mot_stats = motion_distribution_stats(temp_res, gt_labels)

        print(f"[ORIGINAL] det={base_m['detection_rate_pct']}% | acc(det)={base_m['accuracy_on_detected']:.4f} | acc(all)={base_m['accuracy_all_labeled']:.4f} | F1={base_m['macro_f1_on_detected']:.4f} | sw(raw/sm)={base_m['raw_switches']}/{base_m['smooth_switches']} | FPS={base_m['cpu_fps']} | per_cls={base_m['per_class']}")
        print(f"[TEMPORAL] det={temp_m['detection_rate_pct']}% | acc(det)={temp_m['accuracy_on_detected']:.4f} | acc(all)={temp_m['accuracy_all_labeled']:.4f} | F1={temp_m['macro_f1_on_detected']:.4f} | sw(raw/sm)={temp_m['raw_switches']}/{temp_m['smooth_switches']} | FPS={temp_m['cpu_fps']} (flow={temp_m['avg_flow_ms']}ms) | per_cls={temp_m['per_class']}")
        print(f"[MOTION STATS] {json.dumps(mot_stats)}")

        full_summary["videos"][vname] = {
            "original": base_m,
            "temporal": temp_m,
            "motion_distribution": mot_stats,
        }

        if args.tag == "default" or args.tag == "final":
            save_side_by_side_video(vp, base_res, temp_res, gt_labels, out_dir / f"compare_{vp.stem}.mp4")
            save_timeline_plot(vname, base_res, temp_res, gt_labels, out_dir / f"timeline_{vp.stem}.png")

    (out_dir / f"comparison_metrics_{args.tag}.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved results_temporal/comparison_metrics_{args.tag}.json")


if __name__ == "__main__":
    main()
