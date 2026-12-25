"""Semi-automatic respiratory surrogate tracking and candidate frame selection.

Select a stable diaphragm/organ boundary patch and a stationary bone patch.
Use unoverlaid fluoroscopy, ideally with a complete respiratory cycle and
constant contrast visibility. Candidates require visual/clinical confirmation.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, savgol_filter


def roi_value(value):
    values = tuple(int(v) for v in value.split(","))
    if len(values) != 4 or min(values) < 0 or min(values[2:]) < 8:
        raise argparse.ArgumentTypeError("ROI must be x,y,width,height, width/height >= 8")
    return values


def track(images, roi, radius):
    x, y, width, height = roi
    frame_height, frame_width = images[0].shape
    if x + width > frame_width or y + height > frame_height:
        raise ValueError("ROI lies outside the tracking image")
    template = images[0][y:y + height, x:x + width]
    if template.std() < 1:
        raise ValueError("Selected ROI contains too little texture")
    left, top = max(0, x - radius), max(0, y - radius)
    right = min(frame_width, x + width + radius)
    bottom = min(frame_height, y + height + radius)
    values, scores = [], []
    for image in images:
        response = cv2.matchTemplate(image[top:bottom, left:right], template,
                                     cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        values.append(location[1] + top - y)
        scores.append(score)
    return np.array(values, float), np.array(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("phase_candidates"))
    parser.add_argument("--start", type=int, default=0, help="First frame, zero-based")
    parser.add_argument("--stop", type=int, help="Last frame, inclusive")
    parser.add_argument("--roi", type=roi_value, help="Moving patch x,y,w,h on 1024-wide preview")
    parser.add_argument("--reference-roi", type=roi_value, help="Stationary bone patch x,y,w,h")
    parser.add_argument("--radius", type=int, default=55, help="Search radius in preview pixels")
    parser.add_argument("--correlation", type=float, default=0.85)
    parser.add_argument("--prominence", type=float, default=3, help="Minimum extremum prominence, pixels")
    parser.add_argument("--min-separation", type=float, default=1.0, help="Between same-type peaks, seconds")
    parser.add_argument("--down-is-caudal", action="store_true", help="Confirm image orientation before assigning respiratory names")
    parser.add_argument("--baseline-frame", type=int, help="Optional manually confirmed quiet-breathing baseline")
    args = parser.parse_args()
    if args.start < 0 or args.radius < 1 or args.prominence <= 0:
        parser.error("Invalid start, radius or prominence")
    if not args.down_is_caudal:
        parser.error("Verify caudal is down before passing --down-is-caudal")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new or empty output folder")
    args.output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    gray, indices, times = [], [], []
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.stop is not None and i > args.stop):
                break
            if i >= args.start:
                scale = 1024 / frame.shape[1]
                small = cv2.resize(frame, (1024, round(frame.shape[0] * scale)))
                gray.append(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0))
                indices.append(i)
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            i += 1
    finally:
        cap.release()
    if len(gray) < 7 or not np.all(np.diff(times) > 0):
        raise ValueError("Need at least seven frames with increasing decoder timestamps")
    if args.roi is None or args.reference_roi is None:
        preview = cv2.cvtColor(gray[0], cv2.COLOR_GRAY2BGR)
        if args.roi is None:
            args.roi = tuple(cv2.selectROI("Select moving boundary patch; Enter to accept", preview, False))
        if args.reference_roi is None:
            args.reference_roi = tuple(cv2.selectROI("Select stationary vertebral patch; Enter to accept", preview, False))
        cv2.destroyAllWindows()
    if min(args.roi[2:] + args.reference_roi[2:]) < 8:
        raise ValueError("ROI selection cancelled or too small")
    motion, score = track(gray, args.roi, args.radius)
    reference, reference_score = track(gray, args.reference_roi, args.radius)
    displacement = motion - reference
    good = (score >= args.correlation) & (reference_score >= args.correlation)
    good &= (np.abs(motion) < args.radius) & (np.abs(reference) < args.radius)
    if good.sum() < 7:
        raise ValueError("Too few reliable frames. Review both ROIs.")
    dt = float(np.median(np.diff(times)))
    # Resample the trace before smoothing when frame timing is slightly uneven.
    grid = np.arange(times[0], times[-1] + dt * 0.1, dt)
    regular = np.interp(grid, np.array(times)[good], displacement[good])
    window = max(3, round(0.6 / dt) | 1)
    window = min(window, len(grid) if len(grid) % 2 else len(grid) - 1)
    smoothed = savgol_filter(regular, window, min(2, window - 1))
    selected = []
    for sign, geometric_label in [(1, "caudal_extremum"), (-1, "cranial_extremum")]:
        peaks, _ = find_peaks(sign * smoothed, prominence=args.prominence,
                              distance=max(1, round(args.min_separation / dt)))
        for peak in peaks:
            k = int(np.argmin(np.abs(np.array(times) - grid[peak])))
            if not good[max(0, k - 1):min(len(good), k + 2)].all():
                continue
            label = geometric_label
            if args.down_is_caudal:
                label = "candidate_end_inspiration" if sign == 1 else "candidate_end_expiration"
            selected.append((indices[k], times[k], label))
    selected.sort()
    # Require consecutive opposite extrema within a reliable half-cycle.
    # Choose the largest excursion, breaking ties by acquisition order.
    trace = np.interp(times, grid, smoothed)
    choices = []
    for first, last in zip(selected, selected[1:]):
        a, b = first[0] - args.start, last[0] - args.start
        if first[2] == last[2] or b - a < 2 or not good[a:b+1].all():
            continue
        if np.max(np.diff(times[a:b+1])) > 2.5 * dt:
            continue
        high, low = (a, b) if "inspiration" in first[2] else (b, a)
        excursion = trace[high] - trace[low]
        if excursion >= args.prominence:
            choices.append((excursion, high, low))
    picks = []
    if choices:
        _, insp, exp = max(choices, key=lambda x: x[0])
        a, b = sorted((insp, exp))
        if args.baseline_frame is None:
            mid = (trace[insp] + trace[exp]) / 2
            base = min(range(a+1, b), key=lambda k: abs(trace[k]-mid))
            name = "mid_excursion_proxy"
        else:
            base = args.baseline_frame - args.start
            if not (0 <= base < len(good) and good[base]) or base in (insp, exp):
                raise ValueError("Baseline must be reliable, distinct and inside the interval")
            name = "user_quiet_baseline"
        picks = [(indices[k], times[k], label) for k, label in
                 [(base, name), (insp, "candidate_end_inspiration"),
                  (exp, "candidate_end_expiration")]]
    with (args.output / "keyframes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_zero_based", "time_s", "label"])
        writer.writerows(picks)
    with (args.output / "motion_trace.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_zero_based", "time_s", "moving_dy_px", "reference_dy_px", "corrected_dy_px", "moving_correlation", "reference_correlation", "quality_pass"])
        writer.writerows(zip(indices, times, motion, reference, displacement, score, reference_score, good))
    with (args.output / "candidate_frames.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_zero_based", "time_s", "candidate_label"])
        writer.writerows(selected)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(times, displacement, ".", label="Tracked surrogate, bone-corrected")
    axes[0].plot(grid, smoothed, label="Smoothed trace")
    axes[0].scatter(np.array(times)[~good], displacement[~good], marker="x", color="red", label="Low correlation")
    for frame_index, timestamp, label in picks:
        axes[0].axvline(timestamp, alpha=.4)
        axes[0].text(timestamp, axes[0].get_ylim()[1], str(frame_index), va="top")
    axes[0].set_ylabel("Downward displacement (px)")
    axes[0].legend(fontsize=8)
    axes[1].plot(times, score, label="Moving ROI")
    axes[1].plot(times, reference_score, label="Bone ROI")
    axes[1].axhline(args.correlation, color="red", linestyle="--")
    axes[1].set(xlabel="Export time (s)", ylabel="Template correlation")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output / "motion_quality.png", dpi=180)
    plt.close(fig)
    config = dict(vars(args))
    config.pop("video")
    config.pop("output")
    config.update(source_fps=fps, phase_assignment="surrogate-based candidates requiring review")
    (args.output / "settings.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    names = {key: label for key, _, label in picks}
    selected_indices = set(names)
    cap = cv2.VideoCapture(str(args.video))
    try:
        for index in range(max(indices) + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if index in selected_indices:
                ok, encoded = cv2.imencode(".png", frame)
                if not ok:
                    raise RuntimeError("PNG encoding failed")
                (args.output / f"{names[index]}_{index:04d}.png").write_bytes(encoded.tobytes())
                selected_indices.remove(index)
    finally:
        cap.release()
    if not picks or selected_indices:
        raise SystemExit("No complete reliable triplet. Inspect trace, interval and both ROIs.")
    print("Three frames exported. Check keyframes.csv and motion_quality.png before use.")


if __name__ == "__main__":
    main()


