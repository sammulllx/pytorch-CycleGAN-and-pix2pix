from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


@dataclass
class SampleMetrics:
    name: str
    short_l1: float
    full_l1: float
    short_psnr: float
    full_psnr: float
    short_ssim: float
    full_ssim: float

    @property
    def delta_l1(self) -> float:
        return self.full_l1 - self.short_l1

    @property
    def delta_psnr(self) -> float:
        return self.full_psnr - self.short_psnr

    @property
    def delta_ssim(self) -> float:
        return self.full_ssim - self.short_ssim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare short and full facades pix2pix runs.")
    parser.add_argument("--dataset_dir", type=Path, default=Path("datasets/facades"))
    parser.add_argument("--short_dir", type=Path, default=Path("results/facades_pix2pix/test_latest/images"))
    parser.add_argument("--full_dir", type=Path, default=Path("results/facades_pix2pix_full/test_latest/images"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/facades_pix2pix_compare"))
    return parser.parse_args()


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def split_input_target(dataset_path: Path) -> tuple[Image.Image, Image.Image]:
    image = load_rgb(dataset_path)
    width, height = image.size
    middle = width // 2
    target = image.crop((0, 0, middle, height))
    model_input = image.crop((middle, 0, width, height))
    return model_input, target


def compute_metrics(prediction: Image.Image, target: Image.Image) -> tuple[float, float, float]:
    pred_np = np.asarray(prediction).astype(np.float32)
    target_np = np.asarray(target).astype(np.float32)
    l1 = float(np.mean(np.abs(pred_np - target_np)) / 255.0)
    psnr = float(peak_signal_noise_ratio(target_np, pred_np, data_range=255))
    ssim = float(structural_similarity(target_np, pred_np, channel_axis=2, data_range=255))
    return l1, psnr, ssim


def sorted_sample_names(result_dir: Path) -> list[str]:
    names = set()
    for path in result_dir.glob("*.png"):
        stem = path.stem
        if stem.endswith("_fake"):
            names.add(stem[: -len("_fake")])
        elif stem.endswith("_fake_B"):
            names.add(stem[: -len("_fake_B")])
    return sorted(names)


def load_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        return ImageFont.load_default()


def compose_strip(name: str, model_input: Image.Image, short_pred: Image.Image, full_pred: Image.Image, target: Image.Image) -> Image.Image:
    font = load_font()
    label_height = 30
    gap = 8
    panels = [
        ("input", model_input),
        ("short", short_pred),
        ("full", full_pred),
        ("target", target),
    ]
    panel_width, panel_height = panels[0][1].size
    canvas = Image.new(
        "RGB",
        (len(panels) * panel_width + (len(panels) + 1) * gap, panel_height + label_height + 2 * gap),
        (250, 250, 250),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 4), name, fill=(0, 0, 0), font=font)
    for index, (label, panel) in enumerate(panels):
        x = gap + index * (panel_width + gap)
        y = label_height + gap
        canvas.paste(panel, (x, y))
        draw.rectangle((x - 1, y - 1, x + panel_width, y + panel_height), outline=(180, 180, 180), width=1)
        draw.text((x, label_height - 20), label, fill=(0, 0, 0), font=font)
    return canvas


def format_row(metrics: SampleMetrics) -> dict[str, str]:
    return {
        "name": metrics.name,
        "short_l1": f"{metrics.short_l1:.6f}",
        "full_l1": f"{metrics.full_l1:.6f}",
        "delta_l1": f"{metrics.delta_l1:.6f}",
        "short_psnr": f"{metrics.short_psnr:.4f}",
        "full_psnr": f"{metrics.full_psnr:.4f}",
        "delta_psnr": f"{metrics.delta_psnr:.4f}",
        "short_ssim": f"{metrics.short_ssim:.6f}",
        "full_ssim": f"{metrics.full_ssim:.6f}",
        "delta_ssim": f"{metrics.delta_ssim:.6f}",
    }


def write_csv(rows: list[SampleMetrics], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "name",
                "short_l1",
                "full_l1",
                "delta_l1",
                "short_psnr",
                "full_psnr",
                "delta_psnr",
                "short_ssim",
                "full_ssim",
                "delta_ssim",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(format_row(row))


def summarize(rows: list[SampleMetrics]) -> dict[str, object]:
    short_wins = sum(1 for row in rows if row.delta_ssim < 0)
    full_wins = sum(1 for row in rows if row.delta_ssim > 0)
    ties = len(rows) - short_wins - full_wins
    summary = {
        "num_samples": len(rows),
        "short_mean": {
            "l1": mean(row.short_l1 for row in rows),
            "psnr": mean(row.short_psnr for row in rows),
            "ssim": mean(row.short_ssim for row in rows),
        },
        "full_mean": {
            "l1": mean(row.full_l1 for row in rows),
            "psnr": mean(row.full_psnr for row in rows),
            "ssim": mean(row.full_ssim for row in rows),
        },
        "delta_mean": {
            "l1": mean(row.delta_l1 for row in rows),
            "psnr": mean(row.delta_psnr for row in rows),
            "ssim": mean(row.delta_ssim for row in rows),
        },
        "ssim_win_count": {
            "short": short_wins,
            "full": full_wins,
            "tie": ties,
        },
        "top_full_improvements": [format_row(row) for row in sorted(rows, key=lambda row: row.delta_ssim, reverse=True)[:5]],
        "top_short_advantages": [format_row(row) for row in sorted(rows, key=lambda row: row.delta_ssim)[:5]],
    }
    return summary


def write_report(summary: dict[str, object], output_path: Path) -> None:
    short_mean = summary["short_mean"]
    full_mean = summary["full_mean"]
    delta_mean = summary["delta_mean"]
    win_count = summary["ssim_win_count"]
    top_full = summary["top_full_improvements"]
    top_short = summary["top_short_advantages"]
    lines = [
        "# facades_pix2pix 完整版 vs 缩短版对比报告",
        "",
        "## 总结",
        f"- 测试样本数：{summary['num_samples']}",
        f"- 缩短版平均 L1：{short_mean['l1']:.6f}",
        f"- 完整版平均 L1：{full_mean['l1']:.6f}",
        f"- 平均 L1 变化（完整版 - 缩短版）：{delta_mean['l1']:.6f}",
        f"- 缩短版平均 PSNR：{short_mean['psnr']:.4f}",
        f"- 完整版平均 PSNR：{full_mean['psnr']:.4f}",
        f"- 平均 PSNR 变化（完整版 - 缩短版）：{delta_mean['psnr']:.4f}",
        f"- 缩短版平均 SSIM：{short_mean['ssim']:.6f}",
        f"- 完整版平均 SSIM：{full_mean['ssim']:.6f}",
        f"- 平均 SSIM 变化（完整版 - 缩短版）：{delta_mean['ssim']:.6f}",
        f"- 以 SSIM 计，完整版更好的样本数：{win_count['full']}",
        f"- 以 SSIM 计，缩短版更好的样本数：{win_count['short']}",
        f"- SSIM 持平样本数：{win_count['tie']}",
        "",
        "## 肉眼观察建议",
        "- 优先看并排对比图中的窗户边缘、建筑立柱、重复纹理和背景天空过渡。",
        "- 完整版如果训练充分，通常会在轮廓稳定性、局部纹理一致性和伪影控制上更稳。",
        "- 若个别样本完整版反而更差，通常表现为局部纹理过拟合、窗户区域重复图案异常或边界更硬。",
        "",
        "## 完整版提升最明显的样本（按 SSIM）",
    ]
    for row in top_full:
        lines.append(
            f"- {row['name']}: delta_ssim={row['delta_ssim']}, delta_psnr={row['delta_psnr']}, delta_l1={row['delta_l1']}"
        )
    lines.extend(["", "## 缩短版反而更好的样本（按 SSIM）"])
    for row in top_short:
        lines.append(
            f"- {row['name']}: delta_ssim={row['delta_ssim']}, delta_psnr={row['delta_psnr']}, delta_l1={row['delta_l1']}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(sample_names: list[str], output_dir: Path) -> None:
    html = [
        "<html><head><meta charset='utf-8'><title>facades pix2pix compare</title></head><body>",
        "<h1>facades_pix2pix 完整版 vs 缩短版</h1>",
        "<p>每张对比图从左到右依次为 input / short / full / target。</p>",
    ]
    for name in sample_names:
        html.append(f"<h3>{name}</h3>")
        html.append(f"<img src='images/{name}_compare.png' style='max-width: 100%; border: 1px solid #ccc;'>")
    html.append("</body></html>")
    (output_dir / "index.html").write_text("\n".join(html) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    images_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    sample_names = sorted_sample_names(args.short_dir)
    rows: list[SampleMetrics] = []
    for name in sample_names:
        short_fake_path = args.short_dir / f"{name}_fake_B.png"
        full_fake_path = args.full_dir / f"{name}_fake_B.png"
        if not short_fake_path.exists():
            short_fake_path = args.short_dir / f"{name}_fake.png"
        if not full_fake_path.exists():
            full_fake_path = args.full_dir / f"{name}_fake.png"
        dataset_path = args.dataset_dir / "test" / f"{name}.jpg"
        if not short_fake_path.exists():
            raise FileNotFoundError(f"Missing short result for {name}: {short_fake_path}")
        if not full_fake_path.exists():
            raise FileNotFoundError(f"Missing full result for {name}: {full_fake_path}")
        if not dataset_path.exists():
            raise FileNotFoundError(f"Missing dataset image for {name}: {dataset_path}")

        model_input, target = split_input_target(dataset_path)
        short_pred = load_rgb(short_fake_path)
        full_pred = load_rgb(full_fake_path)

        short_l1, short_psnr, short_ssim = compute_metrics(short_pred, target)
        full_l1, full_psnr, full_ssim = compute_metrics(full_pred, target)

        rows.append(
            SampleMetrics(
                name=name,
                short_l1=short_l1,
                full_l1=full_l1,
                short_psnr=short_psnr,
                full_psnr=full_psnr,
                short_ssim=short_ssim,
                full_ssim=full_ssim,
            )
        )

        strip = compose_strip(name, model_input, short_pred, full_pred, target)
        strip.save(images_dir / f"{name}_compare.png")

    write_csv(rows, output_dir / "metrics.csv")
    summary = summarize(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, output_dir / "report.md")
    write_html([row.name for row in rows], output_dir)


if __name__ == "__main__":
    main()
