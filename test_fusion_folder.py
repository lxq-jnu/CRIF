"""
Folder-based fusion testing (merged from test_fusion_no_text.py + test_fusion_text.py).
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import clip

from model.crif_model import CRIF_Net


def _list_images(folder: str):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    folder_p = Path(folder)
    if not folder_p.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = [p for p in folder_p.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: p.name)
    return files


def _match_pairs(ir_dir: str, vis_dir: str, match_by: str = 'name'):
    ir_files = _list_images(ir_dir)
    vis_files = _list_images(vis_dir)

    if match_by not in {'name', 'stem'}:
        raise ValueError("match_by must be one of: name, stem")

    def key_fn(p: Path):
        return p.name if match_by == 'name' else p.stem

    ir_map = {}
    for p in ir_files:
        k = key_fn(p)
        if k in ir_map:
            raise ValueError(f"Duplicate IR key '{k}' under {ir_dir}")
        ir_map[k] = p

    vis_map = {}
    for p in vis_files:
        k = key_fn(p)
        if k in vis_map:
            raise ValueError(f"Duplicate VIS key '{k}' under {vis_dir}")
        vis_map[k] = p

    keys = sorted(set(ir_map.keys()) & set(vis_map.keys()))
    missing_in_vis = sorted(set(ir_map.keys()) - set(vis_map.keys()))
    missing_in_ir = sorted(set(vis_map.keys()) - set(ir_map.keys()))

    return [(ir_map[k], vis_map[k]) for k in keys], missing_in_vis, missing_in_ir


def _read_rgb(path: str):
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def _read_ir_as_rgb(path: str):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")

    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 3:
        # OpenCV reads color as BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unexpected IR image shape: {img.shape} for {path}")

    return img


def _to_tensor01(img_rgb_uint8: np.ndarray, device: torch.device):
    t = torch.from_numpy(img_rgb_uint8).float() / 255.0
    t = t.permute(2, 0, 1).unsqueeze(0).contiguous()  # [1, 3, H, W]
    return t.to(device)


def _resize_down_to_multiple_of(x: torch.Tensor, multiple: int = 16):
    h, w = int(x.shape[-2]), int(x.shape[-1])
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (h, w), False
    x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
    return x, (h, w), True


def _fusion_forward_only(model: CRIF_Net, image_ir: torch.Tensor, image_vis: torch.Tensor):
    """Run fusion branch only (no text encoder, no segmentation).

    Args:
        model: CRIF_Net
        image_ir: [B, 3, H, W] in [0, 1]
        image_vis: [B, 3, H, W] in [0, 1]
    Returns:
        fused_image: [B, 3, H, W] in [0, 1]
    """
    if not hasattr(model, 'fusion_forward_only'):
        raise AttributeError("CRIF_Net is missing fusion_forward_only(); please update model/crif_model.py")
    return model.fusion_forward_only(image_ir, image_vis)


def _load_model(args, device, use_text: bool):
    """Build CRIF_Net and load a checkpoint, filtering shape-incompatible keys.

    For the text-free path the Stage2 controllable decoder weights (fusion_decoder_ctrl.*)
    are dropped (unused). For the text path they are kept; if a Stage1-only checkpoint is
    loaded, the controllable decoder is bootstrapped from the global decoder via
    sync_ctrl_from_global().
    """
    model = CRIF_Net(
        clip_model=args.clip_model,
        tunelang=args.tunelang,
        do=512,
        leaky=True,
        length=args.time,
        input_size=args.size,
    ).to(device)

    if not os.path.isfile(args.resume):
        raise FileNotFoundError(f"No checkpoint found at: {args.resume}")

    print(f"Loading checkpoint '{args.resume}'")
    checkpoint = torch.load(args.resume, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)

    model_state = model.state_dict()
    filtered_state = {}
    dropped_by_prefix = 0
    dropped_by_shape = 0

    for k, v in (state_dict or {}).items():
        if not use_text and str(k).startswith('fusion_decoder_ctrl.'):
            dropped_by_prefix += 1
            continue
        if k not in model_state:
            continue
        if hasattr(v, 'shape') and hasattr(model_state[k], 'shape') and v.shape != model_state[k].shape:
            dropped_by_shape += 1
            continue
        filtered_state[k] = v

    if dropped_by_prefix or dropped_by_shape:
        print(
            f"[Checkpoint] filtered state_dict: dropped_by_prefix={dropped_by_prefix}, "
            f"dropped_by_shape={dropped_by_shape}, kept={len(filtered_state)}"
        )

    incompatible = model.load_state_dict(filtered_state, strict=False)

    if use_text:
        missing_keys = list(getattr(incompatible, 'missing_keys', []) or [])
        if missing_keys and hasattr(model, 'sync_ctrl_from_global'):
            missing_ctrl = any(k.startswith('fusion_decoder_ctrl.') or k.startswith('fusion_adapter_ctrl.')
                               for k in missing_keys)
            if missing_ctrl:
                model.sync_ctrl_from_global()

    model.eval()
    return model


def get_args():
    parser = argparse.ArgumentParser(description='Test fusion on folder-based IR/VIS pairs (text-free or fixed-text)')
    parser.add_argument('--gpu', default='1', help='gpu id')
    parser.add_argument('--resume', type=str, metavar='PATH',
                        default='./saved_models_stage1_500epoches/batch8_20260217_best_loss_model_best.pth.tar',
                        help='path to checkpoint. Text mode needs a Stage2 checkpoint; text-free mode works with either.')

    parser.add_argument('--text_query', type=str, default='',
                        help='fixed text query applied to EVERY image pair. If non-empty, runs Stage1 global + '
                             'Stage2 controllable fusion (saves both outputs); if empty, runs text-free '
                             'fusion_forward_only (Stage1 global fusion only).')

    parser.add_argument('--ir_dir', default='/data/ImageFusion/MSRS/detection/ir', type=str)
    parser.add_argument('--vis_dir', default='/data/ImageFusion/MSRS/detection/vi', type=str)
    parser.add_argument('--output_dir', default='./fusion_output', type=str)

    parser.add_argument('--match_by', default='name', choices=['name', 'stem'],
                        help="How to pair IR/VIS images: 'name' requires exact filename match; 'stem' matches by basename without extension")

    parser.add_argument('--clip_model', default='RN50', type=str)
    parser.add_argument('--tunelang', action='store_true', default=False)
    parser.add_argument('--time', default=20, type=int, help='maximum time steps (lang length) per batch (kept for compatibility)')
    parser.add_argument('--size', default=480, type=int, help='input_size used for model init (does not resize inputs)')

    parser.add_argument('--limit', default=-1, type=int, help='only process first N pairs, -1 means all')

    parser.add_argument('--debug', action='store_true', default=False)
    parser.add_argument('--debug_first_n', default=5, type=int, help='print debug stats for first N images')

    return parser.parse_args()


def _setup_device(gpu: str):
    gpu_id = int(gpu)
    if torch.cuda.is_available():
        visible_count = torch.cuda.device_count()
        if gpu_id >= visible_count:
            print(f"Warning: requested gpu {gpu_id} but torch sees {visible_count} visible CUDA device(s). Falling back to cuda:0")
            gpu_id = 0
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device('cpu')
    return device


def main():
    args = get_args()

    use_text = bool(args.text_query and args.text_query.strip())
    mode = 'text-controlled' if use_text else 'text-free'
    print(f"=== Fusion mode: {mode} ===")

    device = _setup_device(args.gpu)
    os.makedirs(args.output_dir, exist_ok=True)

    pairs, missing_in_vis, missing_in_ir = _match_pairs(args.ir_dir, args.vis_dir, match_by=args.match_by)
    if missing_in_vis:
        print(f"[WARN] {len(missing_in_vis)} IR files have no match in VIS dir (showing up to 10): {missing_in_vis[:10]}")
    if missing_in_ir:
        print(f"[WARN] {len(missing_in_ir)} VIS files have no match in IR dir (showing up to 10): {missing_in_ir[:10]}")

    if args.limit is not None and int(args.limit) > 0:
        pairs = pairs[: int(args.limit)]

    print(f"Found {len(pairs)} paired images")

    model = _load_model(args, device, use_text)

    with torch.no_grad():
        for idx, (ir_path, vis_path) in enumerate(pairs):
            out_name = vis_path.stem + '.png'
            out_path = os.path.join(args.output_dir, out_name)

            ir_rgb = _read_ir_as_rgb(str(ir_path))
            vis_rgb = _read_rgb(str(vis_path))

            if args.debug and idx < int(args.debug_first_n):
                try:
                    ir_dtype = str(ir_rgb.dtype)
                    vis_dtype = str(vis_rgb.dtype)
                    ir_min = float(np.min(ir_rgb))
                    ir_max = float(np.max(ir_rgb))
                    vis_min = float(np.min(vis_rgb))
                    vis_max = float(np.max(vis_rgb))
                    print(
                        f"[Debug][{idx+1}] Input '{out_name}': "
                        f"IR dtype={ir_dtype} min={ir_min:.3f} max={ir_max:.3f}, "
                        f"VIS dtype={vis_dtype} min={vis_min:.3f} max={vis_max:.3f}"
                    )
                except Exception as exc:
                    print(f"[Debug][{idx+1}] Failed to inspect input stats for '{out_name}': {exc}")

            if ir_rgb.shape[:2] != vis_rgb.shape[:2]:
                raise ValueError(
                    f"IR/VIS size mismatch for pair: ir='{ir_path.name}' {ir_rgb.shape[:2]} vs "
                    f"vis='{vis_path.name}' {vis_rgb.shape[:2]}. "
                    f"This script uses original image sizes (no resizing). Please align sizes beforehand."
                )

            ir_t = _to_tensor01(ir_rgb, device)
            vis_t = _to_tensor01(vis_rgb, device)

            vis_t, (orig_h, orig_w), resized_for_model = _resize_down_to_multiple_of(vis_t, multiple=16)
            ir_t, _, _ = _resize_down_to_multiple_of(ir_t, multiple=16)

            fused_global = None
            if use_text:
                phrase = args.text_query.strip()
                phrase_lower = phrase.lower()
                word_id = clip.tokenize(phrase_lower, model.length, truncate=True).to(device)
                word_mask = ~(word_id == 0)

                # Match inference_single.py: run global(Stage1) forward once, then Stage2 controllable forward.
                model.training_stage = 1
                _mask_out_global, fused_global = model(ir_t, vis_t, word_id, word_mask, [phrase])
                model.training_stage = 2
                _mask_out, fused = model(ir_t, vis_t, word_id, word_mask, [phrase])
            else:
                fused = _fusion_forward_only(model, ir_t, vis_t)

            if args.debug and idx < int(args.debug_first_n):
                try:
                    fused_fp32 = fused.detach().float()
                    f_min = float(fused_fp32.min().item())
                    f_max = float(fused_fp32.max().item())
                    f_mean = float(fused_fp32.mean().item())
                    f_std = float(fused_fp32.std().item())
                    has_nan = bool(torch.isnan(fused_fp32).any().item())
                    has_inf = bool(torch.isinf(fused_fp32).any().item())
                    ratio_lt0 = float((fused_fp32 < 0.0).float().mean().item())
                    ratio_gt1 = float((fused_fp32 > 1.0).float().mean().item())
                    print(
                        f"[Debug][{idx+1}] Fused tensor: min={f_min:.4f} max={f_max:.4f} "
                        f"mean={f_mean:.4f} std={f_std:.4f} nan={has_nan} inf={has_inf} "
                        f"ratio<0={ratio_lt0:.6f} ratio>1={ratio_gt1:.6f}"
                    )
                except Exception as exc:
                    print(f"[Debug][{idx+1}] Failed to inspect fused stats for '{out_name}': {exc}")

            if resized_for_model:
                fused = fused[..., :orig_h, :orig_w]
                if fused_global is not None:
                    fused_global = fused_global[..., :orig_h, :orig_w]

            fused_np = fused[0].detach().cpu().numpy().transpose(1, 2, 0)
            if args.debug and idx < int(args.debug_first_n):
                try:
                    fused_np_float = fused_np.astype(np.float32)
                    clip_low = float(np.mean(fused_np_float <= 0.0))
                    clip_high = float(np.mean(fused_np_float >= 1.0))
                    print(f"[Debug][{idx+1}] Fused np clip ratios (0/1): low={clip_low:.6f} high={clip_high:.6f}")
                except Exception as exc:
                    print(f"[Debug][{idx+1}] Failed to inspect fused numpy stats for '{out_name}': {exc}")
            fused_np = np.clip(fused_np * 255.0, 0, 255).astype(np.uint8)
            fused_bgr = cv2.cvtColor(fused_np, cv2.COLOR_RGB2BGR)

            ok = cv2.imwrite(out_path, fused_bgr)
            if not ok:
                raise RuntimeError(f"Failed to write output image: {out_path}")

            print(f"[{idx+1}/{len(pairs)}] saved: {out_name}")

            if fused_global is not None:
                fused_global_np = fused_global[0].detach().cpu().numpy().transpose(1, 2, 0)
                fused_global_np = np.clip(fused_global_np * 255.0, 0, 255).astype(np.uint8)
                fused_global_bgr = cv2.cvtColor(fused_global_np, cv2.COLOR_RGB2BGR)
                stage1_path = os.path.join(args.output_dir, f'{vis_path.stem}_stage1_global.png')
                if not cv2.imwrite(stage1_path, fused_global_bgr):
                    raise RuntimeError(f"Failed to write output image: {stage1_path}")
                print(f"[{idx+1}/{len(pairs)}] saved: {os.path.basename(stage1_path)} (Stage1 global)")


if __name__ == '__main__':
    main()
