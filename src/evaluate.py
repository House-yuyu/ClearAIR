
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from clearair import AiOIRDataset, ClearAIR, ClearAIRConfig
from clearair.dataset import ALLWEATHER_TEST_DATASETS, CDD11_SUBSETS

_THREE_TASK_COLS = ("SOTS-Outdoor", "Rain100L", "bsd68_sigma15", "bsd68_sigma25", "bsd68_sigma50")
_FIVE_TASK_COLS = ("SOTS-Outdoor", "Rain100L", "bsd68_sigma25", "GoPro", "LOLv1")
_ALLWEATHER_COLS = ALLWEATHER_TEST_DATASETS
_CDD11_COLS = CDD11_SUBSETS
_CDD11_GROUPS = {
    "single": _CDD11_COLS[0:4],
    "double": _CDD11_COLS[4:9],
    "triple": _CDD11_COLS[9:11],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--benchmark", choices=("aioir", "allweather", "cdd11"), default=None)
    parser.add_argument("--protocol", choices=("adair", "allweather", "cdd11"), default=None)
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=["denoise", "dehaze", "derain"],
        help="Three-task default; add deblur lowlight for the five-task protocol.",
    )
    parser.add_argument("--paper-layout", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aux-device", default=None)
    parser.add_argument(
        "--dummy-aux",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--deqa-model", default=None)
    parser.add_argument("--deqa-4bit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--sam2-model", default=None)
    parser.add_argument("--sam2-config", default=None)
    parser.add_argument("--sam2-pred-iou-thresh", type=float, default=None)
    parser.add_argument("--daclip-checkpoint", default=None)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tile-overlap", type=int, default=32)
    parser.add_argument("--noise-sigmas", nargs="+", type=int, default=[15, 25, 50])
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--adair-protocol",
        action="store_true",
        help=(
            "Match official AdaIR testing: BSD68 at sigma 15/25/50, Rain100L, SOTS-Outdoor "
            "(plus GoPro/LOLv1 when deblur/lowlight are passed); centered 16-multiple crop "
            "and direct full-image single-forward inference."
        ),
    )
    parser.add_argument(
        "--dataset-names",
        nargs="+",
        default=None,
        help="Evaluate only these benchmark names (case-insensitive), e.g. bsd68 SOTS-Outdoor Rain100L.",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=1.0,
        help="Deterministically sample this fraction from each selected benchmark (0 < ratio <= 1).",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--crop-border", type=int, default=0)
    parser.add_argument("--y-channel", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--quantize-uint8", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional directory to save restored RGB PNG outputs grouped by dataset.",
    )
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def _load_model(args: argparse.Namespace, device: torch.device) -> ClearAIR:
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_cfg = checkpoint.get("cfg", {}) if isinstance(checkpoint, dict) else {}
    valid_fields = {field.name for field in fields(ClearAIRConfig)}
    cfg_kwargs = {key: value for key, value in saved_cfg.items() if key in valid_fields}

    if args.dummy_aux is not None:
        cfg_kwargs["dummy_auxiliaries"] = args.dummy_aux
    else:
        cfg_kwargs.setdefault("dummy_auxiliaries", False)
    if args.aux_device is not None:
        cfg_kwargs["auxiliary_device"] = args.aux_device
    elif not cfg_kwargs["dummy_auxiliaries"]:
        cfg_kwargs["auxiliary_device"] = str(device)
    for name in ("deqa_model_path", "sam2_model_path", "sam2_config", "daclip_checkpoint_path"):
        arg_name = name.removesuffix("_path")
        value = getattr(args, arg_name, None)
        if value is not None:
            cfg_kwargs[name] = value
    if args.deqa_4bit is not None:
        cfg_kwargs["deqa_load_in_4bit"] = args.deqa_4bit
    if args.sam2_pred_iou_thresh is not None:
        cfg_kwargs["sam2_pred_iou_thresh"] = args.sam2_pred_iou_thresh

    model = ClearAIR(ClearAIRConfig(**cfg_kwargs)).to(device)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model") or checkpoint.get("ema") or checkpoint
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def _positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, stride))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def _forward(model: ClearAIR, image: torch.Tensor) -> torch.Tensor:
    if image.is_cuda:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(image).float()
    return model(image).float()


@torch.inference_mode()
def infer_tiled(model: ClearAIR, image: torch.Tensor, tile_size: int, overlap: int) -> torch.Tensor:
    """Run whole-image (tile_size=0) or tiled inference."""
    if tile_size == 0:
        _, _, height, width = image.shape
        pad_h = (-height) % 8
        pad_w = (-width) % 8
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
        return _forward(model, image)[..., :height, :width]
    if tile_size <= 0:
        raise ValueError("tile-size must be non-negative")
    if not 0 <= overlap < tile_size:
        raise ValueError("tile-overlap must satisfy 0 <= overlap < tile-size")
    _, _, height, width = image.shape
    stride = tile_size - overlap
    output = torch.zeros_like(image, dtype=torch.float32)
    weights = torch.zeros_like(image, dtype=torch.float32)
    for top in _positions(height, tile_size, stride):
        for left in _positions(width, tile_size, stride):
            tile = image[..., top:min(top + tile_size, height), left:min(left + tile_size, width)]
            tile_h, tile_w = tile.shape[-2:]
            if tile_h != tile_size or tile_w != tile_size:
                tile = F.pad(tile, (0, tile_size - tile_w, 0, tile_size - tile_h), mode="replicate")
            restored = _forward(model, tile)[..., :tile_h, :tile_w]
            output[..., top:top + tile_h, left:left + tile_w] += restored
            weights[..., top:top + tile_h, left:left + tile_w] += 1
    return output / weights.clamp_min(1)


def _metric_arrays(
    pred: torch.Tensor,
    target: torch.Tensor,
    crop_border: int,
    y_channel: bool,
    quantize_uint8: bool = False,
):
    pred = pred.float().clamp(0, 1)
    target = target.float().clamp(0, 1)
    if quantize_uint8:
        pred = torch.round(pred * 255.0) / 255.0
        target = torch.round(target * 255.0) / 255.0
    if crop_border:
        if pred.shape[-2] <= 2 * crop_border or pred.shape[-1] <= 2 * crop_border:
            raise ValueError("crop-border is larger than the evaluated image")
        pred = pred[..., crop_border:-crop_border, crop_border:-crop_border]
        target = target[..., crop_border:-crop_border, crop_border:-crop_border]
    if y_channel:
        weights = pred.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1) / 255.0
        pred = ((pred * weights).sum(dim=1, keepdim=True) + 16.0 / 255.0).clamp(0.0, 1.0)
        target = ((target * weights).sum(dim=1, keepdim=True) + 16.0 / 255.0).clamp(0.0, 1.0)
    return pred, target


def _metrics_rgb(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    try:
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    except ImportError as exc:  # pragma: no cover - depends on optional eval extra
        raise RuntimeError("Evaluation metrics require scikit-image; install `pip install -e '.[evaluation]'`.") from exc
    pred_np = pred.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
    target_np = target.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
    if pred_np.shape[2] == 1:
        pred_np, target_np = pred_np[..., 0], target_np[..., 0]
        channel_axis = None
    else:
        channel_axis = -1
    psnr_val = float(peak_signal_noise_ratio(target_np, pred_np, data_range=1.0))
    win_size = 11 if min(pred_np.shape[:2]) >= 11 else None
    ssim_val = float(
        structural_similarity(
            target_np, pred_np, data_range=1.0, channel_axis=channel_axis, win_size=win_size
        )
    )
    return psnr_val, ssim_val


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    p, _ = _metrics_rgb(pred, target)
    return p


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    _, s = _metrics_rgb(pred, target)
    return s


def _evaluate_group(
    model: ClearAIR,
    dataset: AiOIRDataset,
    device: torch.device,
    tile_size: int,
    tile_overlap: int,
    crop_border: int,
    y_channel: bool,
    sample_ratio: float,
    max_samples: int | None,
    save_dir: Path | None = None,
    sigma: int | None = None,
    quantize_uint8: bool = False,
) -> list[dict]:
    if not 0 < sample_ratio <= 1:
        raise ValueError("sample-ratio must satisfy 0 < ratio <= 1")
    sample_count = max(1, math.ceil(len(dataset) * sample_ratio))
    if max_samples is not None:
        sample_count = min(sample_count, max_samples)
    if sample_count <= 0:
        return []
    if sample_count == len(dataset):
        indices = range(len(dataset))
    else:
        indices = [index * len(dataset) // sample_count for index in range(sample_count)]

    stems = [(s.dataset, (s.input_path or s.target_path).stem) for s in dataset.samples]
    has_unique_stems = len(stems) == len(set(stems))
    used_filenames: dict[Path, set[str]] = defaultdict(set)

    rows: list[dict] = []
    for position, index in enumerate(indices, start=1):
        sample = dataset[index]
        lq = sample["lq"].unsqueeze(0).to(device)
        gt = sample["gt"].unsqueeze(0).to(device)
        pred_rgb = infer_tiled(model, lq, tile_size, tile_overlap)
        pred, gt_m = _metric_arrays(pred_rgb, gt, crop_border, y_channel, quantize_uint8=quantize_uint8)
        psnr_val, ssim_val = _metrics_rgb(pred, gt_m)
        row = {
            "dataset": sample["dataset"],
            "degradation": sample["deg"],
            "psnr": psnr_val,
            "ssim": ssim_val,
        }
        if save_dir is not None:
            group_dir_name = f"{sample['dataset']}_sigma{sigma}" if sigma is not None else sample["dataset"]
            out_dir = save_dir / group_dir_name
            out_dir.mkdir(parents=True, exist_ok=True)
            sample_meta = dataset.samples[index]
            src_path = sample_meta.input_path or sample_meta.target_path
            filename = f"{src_path.stem}.png" if has_unique_stems else f"{src_path.parent.name}__{src_path.stem}.png"
            if filename in used_filenames[out_dir]:
                filename = f"{index:04d}_{src_path.stem}.png"
            used_filenames[out_dir].add(filename)
            rgb_np = pred_rgb.float().clamp(0, 1).squeeze(0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()
            Image.fromarray(rgb_np).save(out_dir / filename)
            row["filename"] = filename
        rows.append(row)
        if position % 25 == 0 or position == sample_count:
            print(f"[eval] {sample['dataset']}: {position}/{sample_count} (from {len(dataset)})")
    return rows


def _summarize(rows: Iterable[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)
    result = {}
    for name, values in sorted(grouped.items()):
        result[name] = {
            "count": len(values),
            "psnr": math.fsum(row["psnr"] for row in values) / len(values),
            "ssim": math.fsum(row["ssim"] for row in values) / len(values),
        }
    if all(col in result for col in _FIVE_TASK_COLS):
        cols = _FIVE_TASK_COLS
        result["TableMean_5Col"] = {
            "count": sum(result[col]["count"] for col in cols),
            "psnr": math.fsum(result[col]["psnr"] for col in cols) / 5.0,
            "ssim": math.fsum(result[col]["ssim"] for col in cols) / 5.0,
            "columns": list(cols),
        }
    elif all(col in result for col in _THREE_TASK_COLS) and "GoPro" not in result and "LOLv1" not in result:
        cols = _THREE_TASK_COLS
        result["TableMean_5Col"] = {
            "count": sum(result[col]["count"] for col in cols),
            "psnr": math.fsum(result[col]["psnr"] for col in cols) / 5.0,
            "ssim": math.fsum(result[col]["ssim"] for col in cols) / 5.0,
            "columns": list(cols),
        }
    if all(col in result for col in _ALLWEATHER_COLS):
        cols = _ALLWEATHER_COLS
        result["TableMean_4Col"] = {
            "count": sum(result[col]["count"] for col in cols),
            "psnr": math.fsum(result[col]["psnr"] for col in cols) / 4.0,
            "ssim": math.fsum(result[col]["ssim"] for col in cols) / 4.0,
            "columns": list(cols),
        }
    if all(col in result for col in _CDD11_COLS):
        for gname, gcols in _CDD11_GROUPS.items():
            result[f"Group_{gname}"] = {
                "count": sum(result[col]["count"] for col in gcols),
                "psnr": math.fsum(result[col]["psnr"] for col in gcols) / len(gcols),
                "ssim": math.fsum(result[col]["ssim"] for col in gcols) / len(gcols),
                "columns": list(gcols),
            }
        cols = _CDD11_COLS
        result["TableMean_11Sub"] = {
            "count": sum(result[col]["count"] for col in cols),
            "psnr": math.fsum(result[col]["psnr"] for col in cols) / len(cols),
            "ssim": math.fsum(result[col]["ssim"] for col in cols) / len(cols),
            "columns": list(cols),
        }
    if all_rows := [row for values in grouped.values() for row in values]:
        result["Average_ImageWeighted"] = {
            "count": len(all_rows),
            "psnr": math.fsum(row["psnr"] for row in all_rows) / len(all_rows),
            "ssim": math.fsum(row["ssim"] for row in all_rows) / len(all_rows),
        }
    return result


def main() -> None:
    args = parse_args()
    if args.adair_protocol and args.protocol is None:
        args.protocol = "adair"
    if args.protocol == "adair":
        args.adair_protocol = True
    benchmark = args.benchmark or (
        args.protocol if args.protocol in {"allweather", "cdd11"} else "aioir"
    )
    if args.protocol in {"allweather", "cdd11"}:
        if args.crop_border:
            raise ValueError(f"{args.protocol} protocol uses crop_border=0.")
        args.tile_size = 0
        args.tile_overlap = 0
        if args.y_channel is None:
            args.y_channel = args.protocol == "allweather"
        if args.quantize_uint8 is None:
            args.quantize_uint8 = True
    else:
        if args.y_channel is None:
            args.y_channel = False
        if args.quantize_uint8 is None:
            args.quantize_uint8 = False

    if args.adair_protocol:
        if args.sample_ratio != 1.0 or args.max_samples is not None:
            raise ValueError("AdaIR protocol evaluates every image; omit sample-ratio and max-samples.")
        if args.crop_border or args.y_channel:
            raise ValueError("AdaIR protocol uses RGB metrics without border cropping.")
        if set(args.noise_sigmas) != {15, 25, 50}:
            raise ValueError("AdaIR protocol requires noise sigmas 15, 25, and 50.")
        if args.dataset_names is None:
            deg_set = {d.lower() for d in args.degradations}
            names = []
            if "denoise" in deg_set:
                names.append("bsd68")
            if "dehaze" in deg_set:
                names.append("SOTS-Outdoor")
            if "derain" in deg_set:
                names.append("Rain100L")
            if "deblur" in deg_set:
                names.append("GoPro")
            if "lowlight" in deg_set or "enhance" in deg_set:
                names.append("LOLv1")
            args.dataset_names = names
        args.seed = 0
        args.tile_size = 0
        args.tile_overlap = 0
        np.random.seed(args.seed)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = _load_model(args, device)
    all_rows: list[dict] = []
    requested_benchmarks = (
        {name.casefold() for name in args.dataset_names}
        if args.dataset_names is not None
        else None
    )

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    if benchmark in {"allweather", "cdd11"}:
        dataset = AiOIRDataset(
            root=args.data_root,
            degradations=args.dataset_names,
            train=False,
            benchmark=benchmark,
        )
        if requested_benchmarks is not None:
            dataset.samples = [
                sample for sample in dataset.samples
                if sample.dataset.casefold() in requested_benchmarks
            ]
        if not dataset.samples:
            raise RuntimeError(f"No matching test samples found for benchmark={benchmark}.")
        by_ds: dict[str, list] = defaultdict(list)
        for sample in dataset.samples:
            by_ds[sample.dataset].append(sample)
        for ds_name, ds_samples in by_ds.items():
            dataset.samples = ds_samples
            rows = _evaluate_group(
                model, dataset, device, args.tile_size, args.tile_overlap,
                args.crop_border, args.y_channel, args.sample_ratio, args.max_samples,
                save_dir=save_dir, sigma=None, quantize_uint8=args.quantize_uint8,
            )
            all_rows.extend(rows)
    else:
        for degradation in args.degradations:
            sigmas = args.noise_sigmas if degradation.lower() == "denoise" else [None]
            for sigma in sigmas:
                dataset = AiOIRDataset(
                    root=args.data_root,
                    degradations=[degradation],
                    train=False,
                    paper_layout=args.paper_layout,
                    noise_sigmas=args.noise_sigmas if sigma is None else [sigma],
                    noise_seed=args.seed,
                    adair_test_protocol=args.adair_protocol,
                    benchmark="aioir",
                )
                if requested_benchmarks is not None:
                    dataset.samples = [
                        sample for sample in dataset.samples
                        if sample.dataset.casefold() in requested_benchmarks
                    ]
                    if not dataset.samples:
                        continue
                rows = _evaluate_group(
                    model, dataset, device, args.tile_size, args.tile_overlap,
                    args.crop_border, args.y_channel, args.sample_ratio, args.max_samples,
                    save_dir=save_dir, sigma=sigma, quantize_uint8=args.quantize_uint8,
                )
                if sigma is not None:
                    for row in rows:
                        row["sigma"] = sigma
                        row["dataset"] = f"{row['dataset']}_sigma{sigma}"
                all_rows.extend(rows)

    summary = _summarize(all_rows)
    for name, values in summary.items():
        print(f"{name:>22s}  n={values['count']:>4d}  PSNR={values['psnr']:.4f}  SSIM={values['ssim']:.5f}")
    payload = {"summary": summary, "samples": all_rows, "args": vars(args)}
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[save] {path}")


if __name__ == "__main__":
    main()
