"""Validate a completed bounce pair and export CPU-only comparisons to a new directory."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np


def load_run(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("status") != "complete" or len(manifest.get("samples", [])) != 1:
        raise ValueError(f"Expected one completed sample: {directory}")
    config, sample = manifest["config"], manifest["samples"][0]
    if (config["seeds"], config["num_frames"], config["height"], config["width"], config["fps"]) != ([42], 49, 480, 720, 8):
        raise ValueError("Expected seed 42, 49 frames, 720x480, 8 fps")
    if len(manifest.get("prompts", [])) != 1 or (sample["seed"], sample["num_frames"]) != (42, 49):
        raise ValueError("Unexpected prompt or sample metadata")
    if sample.get("prompt") != manifest["prompts"][0]:
        raise ValueError("Sample prompt differs from manifest")
    video = directory / sample["file"]
    if hashlib.sha256(video.read_bytes()).hexdigest() != sample["sha256"]:
        raise ValueError(f"Video SHA256 mismatch: {video}")
    capture, frames = cv2.VideoCapture(str(video)), []
    try:
        if not math.isclose(capture.get(cv2.CAP_PROP_FPS), 8, abs_tol=1e-6):
            raise ValueError(f"Unexpected actual FPS: {video}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (480, 720, 3) or len(frames) >= 49:
                raise ValueError(f"Unexpected actual dimensions or frame count: {video}")
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) != 49:
        raise ValueError(f"Expected 49 readable frames, got {len(frames)}: {video}")
    return manifest, video, np.stack(frames)


def red_tracks(frames):
    tracks = []
    for frame in frames:
        blue, green, red = cv2.split(frame.astype(np.int16))
        mask = ((red > 80) & (red > 1.4 * green) & (red > 1.4 * blue) & (red - green > 35)).astype(np.uint8)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if count > 1 else 0
        tracks.append(None if not largest or stats[largest, cv2.CC_STAT_AREA] < 100 else {
            "centroid_xy": centers[largest].tolist(), "bbox_xywh": stats[largest, :4].tolist(),
            "area_pixels": int(stats[largest, cv2.CC_STAT_AREA])})
    return tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline-dir", "guided-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    baseline, baseline_video, left = load_run(args.baseline_dir.resolve())
    guided, guided_video, right = load_run(args.guided_dir.resolve())
    if baseline.get("method") != "original_cogvideox_2b" or guided.get("method") not in ("event-guidance", "global-guidance"):
        raise ValueError("Expected baseline and physics-guided methods")
    for key in ("prompts", "config", "checkpoint_source", "dtype", "offload"):
        if key not in baseline or baseline[key] != guided.get(key):
            raise ValueError(f"Comparison invariant differs: {key}")
    schedulers = [{k: v for k, v in run["scheduler_config"].items() if k != "_class_name"} for run in (baseline, guided)]
    if schedulers[0] != schedulers[1]:
        raise ValueError("Scheduler settings differ")
    difference = left.astype(np.float32) - right.astype(np.float32)
    mae, mse = float(np.abs(difference).mean()), float(np.square(difference).mean())
    tracks = {"baseline": red_tracks(left), "guided": red_tracks(right)}
    paired = [(i, float(np.linalg.norm(np.subtract(a["centroid_xy"], b["centroid_xy"]))))
              for i, (a, b) in enumerate(zip(tracks["baseline"], tracks["guided"])) if a and b]
    distances = [distance for _, distance in paired]
    report = {"baseline_dir": str(args.baseline_dir.resolve()), "guided_dir": str(args.guided_dir.resolve()),
              "verified": {"sha256": True, "matched_prompt_config_seed": True, "frames": 49, "width": 720, "height": 480, "fps": 8},
              "pixel_metrics": {"mean_absolute_rgb_0_to_255": mae, "mean_absolute_percent_full_scale": mae / 255 * 100,
                                "rmse_rgb_0_to_255": math.sqrt(mse), "psnr_db": None if mse == 0 else 10 * math.log10(255 ** 2 / mse),
                                "exact_decoded_match": mse == 0, "max_absolute_rgb": float(np.abs(difference).max()),
                                "per_frame_mae": np.abs(difference).mean(axis=(1, 2, 3)).tolist()},
              "red_component_heuristic": {"description": "Largest 8-connected red component, >=100 pixels; R>80, R>1.4G, R>1.4B, R-G>35.",
                  "caveat": "Color centroid is a heuristic, not verified object tracking or a physical-correctness score. PSNR null means identical decoded frames.",
                  "detected_frames": {name: sum(row is not None for row in rows) for name, rows in tracks.items()},
                  "paired_frames": [i for i, _ in paired], "paired_centroid_distances_pixels": distances,
                  "mean_centroid_distance_pixels": float(np.mean(distances)) if distances else None,
                  "max_centroid_distance_pixels": max(distances) if distances else None, "tracks": tracks}}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    physics = guided["physics"]["config"]
    label = f"{guided['method']} / strength {float(physics['strength']):g} / steps {' '.join(str(int(x)) for x in physics['guidance_steps'])}"
    filters = []
    for index, text in enumerate(("Baseline / seed 42", label)):
        filters.append(f"[{index}:v]pad=iw:ih+40:0:40:color=black,drawtext=text='{text}':fontcolor=white:fontsize=20:x=12:y=10[v{index}]")
    filters.append("[v0][v1]hstack=inputs=2[v]")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-filter_complex_threads", "1",
                    "-i", str(baseline_video), "-i", str(guided_video), "-filter_complex", ";".join(filters),
                    "-map", "[v]", "-an", "-c:v", "libx264", "-threads", "2", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(output / "comparison.mp4")], check=True)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(output / "comparison.mp4")],
        check=True, capture_output=True, text=True).stdout)["streams"][0]
    if (probe["width"], probe["height"], probe["avg_frame_rate"], int(probe["nb_read_frames"])) != (1440, 520, "8/1", 49):
        raise ValueError("Comparison export failed frame validation")
    report.update(status="complete", comparison_probe=probe)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output_dir": str(output), "status": "complete", "pixel_metrics": report["pixel_metrics"],
                      "paired_centroid_mean_pixels": report["red_component_heuristic"]["mean_centroid_distance_pixels"]}, indent=2))


if __name__ == "__main__":
    main()
