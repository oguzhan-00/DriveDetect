from __future__ import annotations
import json
from pathlib import Path
from typing import Dict
from .pipeline import PipelineResult

def write_stats_json(result: PipelineResult, path: Path) -> None:
    payload = {
        "video": {"width": result.meta.width, "height": result.meta.height,
                  "fps": result.meta.fps, "frames": len(result.records)},
        "target_color": result.color,
        "reacquisitions": result.reacquisitions,
        "detector_reacquisitions": result.detector_reacquisitions,
        "processing_fps": round(result.processing_fps, 1),
        "units": "pixels in the first-frame reference plane",
        "stats": result.stats.to_dict(),
        "config": result.config.to_dict(),
    }
    ms = result.metric_stats
    if ms is not None:  
        cfg = result.config
        payload["metric"] = {
            "ground_model": result.metric_source,
            "meters_per_pixel": cfg.meters_per_pixel,
            "path_length_m": round(ms.path_length_px, 2),
            "speed_m_s": {k: round(v, 3) for k, v in (
                ("mean", ms.mean_speed_px_s), ("median", ms.median_speed_px_s),
                ("p95", ms.p95_speed_px_s), ("max", ms.max_speed_px_s))},
            "speed_kmh": {k: round(v * 3.6, 2) for k, v in (
                ("mean", ms.mean_speed_px_s), ("median", ms.median_speed_px_s),
                ("p95", ms.p95_speed_px_s), ("max", ms.max_speed_px_s))},
            "caveat": ("assumes flat ground, constant altitude and the user-supplied altitude / field of view / "
                       "tilt."),
        }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_plots(result: PipelineResult, out_dir: Path) -> Dict[str, Path]:
    import matplotlib
    matplotlib.use("Agg") # hız grafıgı ıcın
    import matplotlib.pyplot as plt

    paths: Dict[str, Path] = {}
    traj = result.trajectory

    fig, ax = plt.subplots(figsize=(7, 3.2)) # 7 ye 3.2 boyutunda grafık olustur
    if result.metric_speeds is not None:
        ax.plot(traj.times, result.metric_speeds * 3.6, lw=1.2)
        ax.set_ylabel("speed [km/h]")
    else:
        ax.plot(traj.times, result.speeds, lw=1.2) # x ekseni = zaman, y ekseni hız
        ax.set_ylabel("speed [px/s]")
    ax.set_xlabel("time [s]"); ax.set_title("Target speed"); ax.grid(alpha=0.3) # alpha: saydamlık
    paths["speed"] = out_dir / "speed.png"
    fig.savefig(paths["speed"], dpi=130, bbox_inches="tight"); plt.close(fig)

    if result.heatmap is not None: # ısı haritası icin
        hm = result.heatmap
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(hm.values, extent=hm.extent, cmap="inferno", aspect="equal") # inferno renk isimleri hot, plasma, gray var ? / aspect: x ve y eksen uzunlugu esit
        fig.colorbar(im, ax=ax, label="occupancy")
        ax.set_title("Position heatmap"); ax.set_xlabel("x [px]"); ax.set_ylabel("y [px]")
        paths["heatmap"] = out_dir / "heatmap.png" # cıktı
        fig.savefig(paths["heatmap"], dpi=130, bbox_inches="tight"); plt.close(fig)
    return paths


def save_outputs(result: PipelineResult, out_dir, data_files: bool = False) -> Dict[str, Path]:
    """speed.png and heatmap.png dosyası yazdırma"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    if data_files: # --data_files ile calıstırılırsa json ver
        paths["stats"] = out / "stats.json"
        write_stats_json(result, paths["stats"])
    paths.update(write_plots(result, out))
    if result.output_video:
        paths["video"] = Path(result.output_video)
    return paths