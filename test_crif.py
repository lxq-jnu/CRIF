import os
import argparse
import json
import contextlib
import warnings
warnings.filterwarnings('ignore')
from collections import defaultdict
import cv2
import numpy as np


import torch
import torch.nn.parallel
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, ToTensor, Normalize
from torch.autograd import Variable

from model.crif_model import CRIF_Net
from dataset.data_loader import MMRIS_Dataset
from utils.parsing_metrics import *
from utils.utils import AverageMeter

def _to_uint8_3ch_from_map(map2d: np.ndarray):
    m = map2d.astype(np.float32)
    m_min = float(np.min(m))
    m_max = float(np.max(m))
    denom = (m_max - m_min) if (m_max - m_min) > 1e-8 else 1.0
    m = (m - m_min) / denom
    m = np.clip(m * 255.0, 0, 255).astype(np.uint8)
    return np.stack([m, m, m], axis=-1)

def _tensor_feature_to_vis(t: torch.Tensor):
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        return None
    tt = t.detach().float().cpu()
    if tt.ndim == 4:
        tt = tt[0]
    if tt.ndim != 3:
        return None
    c, _h, _w = tt.shape
    if c == 3:
        arr = tt.numpy().transpose(1, 2, 0)
        m_min = float(np.min(arr))
        m_max = float(np.max(arr))
        denom = (m_max - m_min) if (m_max - m_min) > 1e-8 else 1.0
        arr = (arr - m_min) / denom
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    arr = tt.mean(dim=0).numpy()
    return _to_uint8_3ch_from_map(arr)

def _tensor_image01_to_bgr_uint8(t: torch.Tensor):
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        return None
    tt = t.detach().float().cpu()
    if tt.ndim == 4:
        tt = tt[0]
    if tt.ndim != 3:
        return None
    arr = tt.numpy().transpose(1, 2, 0)
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def _mark_max_luma(bgr: np.ndarray):
    if bgr is None:
        return None, None
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    idx = int(np.argmax(luma))
    h, w = luma.shape
    y = idx // w
    x = idx % w
    out = bgr.copy()
    cv2.circle(out, (int(x), int(y)), 8, (0, 0, 255), 2)
    cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
    return out, (int(x), int(y), float(luma[y, x]))

def _register_decoder_hooks(model, debug_state, debug_buffers):
    def make_hook(name):
        def _hook(_module, _inputs, output):
            if not debug_state.get('enabled', False):
                return
            tag = debug_state.get('tag', '')
            if not tag:
                return
            buf = debug_buffers.setdefault(tag, {})
            if isinstance(output, torch.Tensor):
                buf[name] = output.detach().cpu()
        return _hook

    for decoder_name in ('fusion_decoder', 'fusion_decoder_ctrl'):
        decoder = getattr(model, decoder_name, None)
        if decoder is None:
            continue
        if hasattr(decoder, 'up4'):
            try:
                decoder.up4.register_forward_hook(make_hook(f'{decoder_name}.up4'))
            except Exception:
                pass
        if hasattr(decoder, 'refine'):
            try:
                decoder.refine.register_forward_hook(make_hook(f'{decoder_name}.refine'))
            except Exception:
                pass

def _save_fusion_debug(out_dir: str, base_name: str, tag: str, fused_out: torch.Tensor, debug_buffers: dict):
    os.makedirs(out_dir, exist_ok=True)
    fused_bgr = _tensor_image01_to_bgr_uint8(fused_out)
    fused_marked, info = _mark_max_luma(fused_bgr)
    if fused_marked is not None:
        cv2.imwrite(os.path.join(out_dir, f'{base_name}_{tag}_fused_marked.png'), fused_marked)

    buf = debug_buffers.get(tag, {})
    up4 = buf.get('fusion_decoder.up4', None)
    if up4 is None:
        up4 = buf.get('fusion_decoder_ctrl.up4', None)
    up4_vis = _tensor_feature_to_vis(up4)
    if up4_vis is not None:
        up4_marked, _ = _mark_max_luma(up4_vis)
        cv2.imwrite(os.path.join(out_dir, f'{base_name}_{tag}_up4.png'), up4_marked if up4_marked is not None else up4_vis)

    refine_out = buf.get('fusion_decoder.refine', None)
    if refine_out is None:
        refine_out = buf.get('fusion_decoder_ctrl.refine', None)
    refine_vis = _tensor_feature_to_vis(refine_out)
    if refine_vis is not None:
        refine_marked, _ = _mark_max_luma(refine_vis)
        cv2.imwrite(os.path.join(out_dir, f'{base_name}_{tag}_refine_pre_tanh.png'), refine_marked if refine_marked is not None else refine_vis)

    if isinstance(refine_out, torch.Tensor):
        post = torch.tanh(refine_out) * 0.5 + 0.5
        post_bgr = _tensor_image01_to_bgr_uint8(post)
        post_marked, _ = _mark_max_luma(post_bgr)
        if post_bgr is not None:
            cv2.imwrite(os.path.join(out_dir, f'{base_name}_{tag}_refine_post_tanh.png'), post_marked if post_marked is not None else post_bgr)

    if info is not None:
        x, y, v = info
        with open(os.path.join(out_dir, f'{base_name}_{tag}_max_luma.txt'), 'w', encoding='utf-8') as f:
            f.write(f'x={x}, y={y}, luma={v}\n')

def create_visualization_grid(ir_img, vis_img, gt_mask, fused_img, fused_feat_img, pred_mask, phrase, iou, 
                            fused_img_label='Fused', fused_feat_label='Fused Feat', padding=10):
    """
    创建包含所有结果的可视化网格
    Args:
        ir_img: IR图像 [H, W, 3] BGR
        vis_img: VIS图像 [H, W, 3] BGR
        gt_mask: GT掩码 [H, W] 或 [H, W, 1]
        fused_img: 融合图像 [H, W, 3] BGR
        fused_feat_img: 融合特征图像 [H, W, 3] BGR
        pred_mask: 预测掩码 [H, W] 或 [H, W, 1]
        phrase: 文本描述
        iou: IoU分数
        fused_img_label: fused_img的标签文字
        fused_feat_label: fused_feat_img的标签文字
    Returns:
        grid_img: 拼接后的图像
    """
    # 统一所有图像尺寸到最小公共尺寸
    h, w = ir_img.shape[:2]
    target_h, target_w = h, w
    
    # 确保所有图像都具有相同的尺寸
    def resize_image(img, target_h, target_w):
        if len(img.shape) == 2:
            img = cv2.resize(img, (target_w, target_h))
        else:
            img = cv2.resize(img, (target_w, target_h))
        return img
    
    ir_img = resize_image(ir_img, target_h, target_w)
    vis_img = resize_image(vis_img, target_h, target_w)
    fused_img = resize_image(fused_img, target_h, target_w)
    fused_feat_img = resize_image(fused_feat_img, target_h, target_w)
    gt_mask = resize_image(gt_mask, target_h, target_w)
    pred_mask = resize_image(pred_mask, target_h, target_w)
    
    # 将灰度掩码转为3通道热力图或双色掩码
    def mask_to_heatmap(mask, foreground_color=None, background_color=None):
        mask_gray = mask.copy()
        if len(mask_gray.shape) == 3:
            mask_gray = mask_gray[:, :, 0]
        mask_gray = mask_gray.astype(np.float32)
        if mask_gray.max() <= 1.0:
            mask_gray = mask_gray * 255.0
        mask_gray = np.clip(mask_gray, 0, 255).astype(np.uint8)
        
        if foreground_color is not None and background_color is not None:
            binary_mask = (mask_gray >= 128).astype(np.uint8)
            heatmap = np.zeros((mask_gray.shape[0], mask_gray.shape[1], 3), dtype=np.uint8)
            heatmap[:] = background_color
            heatmap[binary_mask == 1] = foreground_color
            return heatmap

        heatmap = cv2.applyColorMap(mask_gray, cv2.COLORMAP_JET)
        return heatmap

    # 转换掩码为热力图
    gt_heatmap = mask_to_heatmap(gt_mask, foreground_color=(0, 0, 255), background_color=(255, 0, 0))  # 红前景 / 蓝背景
    pred_heatmap = mask_to_heatmap(pred_mask, foreground_color=(0, 0, 255), background_color=(255, 0, 0))
    
    # 删除拼图中的文字标签，仅保留IoU显示
    ir_labeled = ir_img
    vis_labeled = vis_img
    gt_labeled = gt_heatmap
    fused_labeled = fused_img
    fused_feat_labeled = fused_feat_img
    pred_labeled = pred_heatmap
    
    # 水平拼接 - 使用目标尺寸
    row1 = np.ones((target_h, padding, 3), dtype=np.uint8) * 255
    row2 = np.ones((target_h, padding, 3), dtype=np.uint8) * 255
    
    # 第一行：IR, VIS, GT
    top_row = np.hstack([ir_labeled, row1, vis_labeled, row1, gt_labeled])
    
    # 第二行：Fused(RIS), Fused(Global), Pred
    bottom_row = np.hstack([fused_labeled, row2, fused_feat_labeled, row2, pred_labeled])
    
    # 垂直拼接
    h_separator = np.ones((padding, top_row.shape[1], 3), dtype=np.uint8) * 255
    grid = np.vstack([top_row, h_separator, bottom_row])
    
    # 添加顶部文字标题
    title_height = 60
    title_bar = np.ones((title_height, grid.shape[1], 3), dtype=np.uint8) * 255
    
    # 顶部白框中显示文本与IoU
    font = cv2.FONT_HERSHEY_SIMPLEX
    phrase_text = f"Query: {phrase}"
    if len(phrase_text) > 80:
        phrase_text = phrase_text[:77] + '...'
    cv2.putText(title_bar, phrase_text, (10, 35), font, 0.7, (0, 0, 0), 2)

    iou_text = f"IoU:{iou:.3f}"
    (tw, th), _ = cv2.getTextSize(iou_text, font, 0.7, 2)
    cv2.putText(title_bar, iou_text, (max(10, title_bar.shape[1] - tw - 10), 35), font, 0.7, (0, 0, 0), 2)
    
    # 组合
    final_grid = np.vstack([title_bar, grid])
    
    return final_grid

def get_args():
    parser = argparse.ArgumentParser(description='CRIF-Net Testing')
    parser.add_argument('--gpu', default='0', help='gpu id')
    parser.add_argument('--workers', default=4, type=int, help='num workers for data loading')

    parser.add_argument('--clip_model', default='RN50', type=str, help='clip model backbone name (e.g., RN50, RN101)')
    parser.add_argument('--batch_size', default=1, type=int, help='batch size')
    parser.add_argument('--size', default=416, type=int, help='image size (for dataset compatibility, actual processing uses original size)')
    
    # Data paths
    parser.add_argument('--data_root', type=str, default=os.environ.get('MM_RIS_ROOT', './data'),
                        help='path to MM-RIS dataset root (default: ./data; can also be set with MM_RIS_ROOT)')
    parser.add_argument('--test_json', type=str, default=None,
                        help='path to test index json (default: <data_root>/test_index.json, '
                             'generated by utils/convert_parquet_to_png.py)')
    
    parser.add_argument('--tunelang', dest='tunelang', default=False, action='store_true')
    parser.add_argument('--time', default=20, type=int, help='maximum time steps (lang length) per batch')
    
    parser.add_argument('--resume', required=True, type=str, metavar='PATH',
                        help='path to checkpoint')
    parser.add_argument('--use_ema_weights', action='store_true', default=False,
                        help='use ema_state_dict from checkpoint if available')
    parser.add_argument('--seg_thresh', default=0.35, type=float, 
                        help='seg score above this value means foreground')
    parser.add_argument('--seg_thresh_sweep', default='', type=str,
                        help='comma-separated thresholds for IoU sweep, e.g. "0.3,0.35,0.4,0.45,0.5"')
    parser.add_argument('--output_dir', default='./output', type=str,
                        help='directory to save output images')
    parser.add_argument('--test_stage', default=1, type=int, choices=[1, 2],
                        help='Test stage: 1=Stage1 joint (global fusion + segmentation), 2=Stage2 controllable fusion')
    parser.add_argument('--use_original_size', action='store_true',
                        help='Use original image size for testing (requires batch_size=1)')
    parser.add_argument('--debug_fusion', action='store_true', default=False)
    parser.add_argument('--debug_fusion_dir', default='', type=str)
    parser.add_argument('--debug_fusion_max_batches', default=20, type=int)

    args = parser.parse_args()
    
    # Force batch_size=1 when using original size
    if args.use_original_size and args.batch_size != 1:
        print(f'Warning: use_original_size=True requires batch_size=1, setting batch_size=1')
        args.batch_size = 1
    os.makedirs(args.output_dir, exist_ok=True)
    return args

def main():
    args = get_args()

    # Resolve the test index: accept an explicit path, otherwise fall back to
    # <data_root>/test_index.json as written by utils/convert_parquet_to_png.py.
    if not args.test_json:
        args.test_json = os.path.join(args.data_root, 'test_index.json')

    # Set GPU
    gpu_id = int(args.gpu)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available, but a GPU was requested')
    visible_count = torch.cuda.device_count()
    if gpu_id >= visible_count:
        gpu_id = 0
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    cudnn.benchmark = True

    if not os.path.isfile(args.resume):
        print(f"No checkpoint found at '{args.resume}'")
        return

    # Build the dataset and load weights without verbose initialization output.
    with open(os.devnull, 'w') as devnull, contextlib.redirect_stdout(devnull):
        # 不使用CLIP归一化，改为在数据加载器内部直接归一化到[0,1]
        test_dataset = MMRIS_Dataset(
            json_path=args.test_json,
            data_root=args.data_root,
            imsize=args.size,
            transform=None,  # 不使用transform，直接在dataset内部归一化
            augment=False,
            max_query_len=args.time,
            test_mode=True,  # 测试模式返回13个值
            use_original_size=args.use_original_size  # 使用原始图像尺寸
        )

        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 pin_memory=True, num_workers=args.workers)

        # Model
        model = CRIF_Net(
            clip_model=args.clip_model,
            tunelang=args.tunelang,
            do=512,
            leaky=True,
            length=args.time,
            input_size=args.size
        )
        model = model.to(device)

        debug_state = {'enabled': False, 'tag': ''}
        debug_buffers = {}
        _register_decoder_hooks(model, debug_state, debug_buffers)

        # Load checkpoint
        checkpoint = torch.load(args.resume, map_location=device)
        state_dict = checkpoint.get('state_dict', checkpoint)

        # Save original projout weights before loading for dynamic resizing.
        if isinstance(state_dict, dict) and 'projout.weight' in state_dict:
            model._original_projout_weight = state_dict['projout.weight'].clone()

        if args.use_ema_weights and isinstance(checkpoint, dict) and 'ema_state_dict' in checkpoint:
            state_dict = checkpoint['ema_state_dict']

        # 稳健权重加载：stage1测试时丢弃stage2可控解码器权重，并跳过形状不匹配的键
        model_state = model.state_dict()
        filtered_state = {}
        for k, v in (state_dict or {}).items():
            if args.test_stage == 1 and str(k).startswith('fusion_decoder_ctrl.'):
                continue
            if k not in model_state:
                continue
            if hasattr(v, 'shape') and hasattr(model_state[k], 'shape') and v.shape != model_state[k].shape:
                continue
            filtered_state[k] = v

        model.load_state_dict(filtered_state, strict=False)

    # Set the active testing stage so the model selects the correct decoder.
    model.training_stage = args.test_stage
    model.ctrl_mask_thresh = float(getattr(args, 'seg_thresh', 0.35))

    # Test
    model.eval()
    
    test_stage = int(getattr(args, 'test_stage', 1))
    compute_seg_metrics = (test_stage == 1)

    miou_seg = AverageMeter() if compute_seg_metrics else None
    overall_intersection = 0.0
    overall_union = 0.0
    sweep_thresholds = []
    sweep_miou = {}
    prec = {}
    thresholds = np.arange(0.5, 1, 0.1)

    if compute_seg_metrics:
        sweep_str = getattr(args, 'seg_thresh_sweep', '')
        if isinstance(sweep_str, str) and sweep_str.strip():
            try:
                sweep_thresholds = [float(x) for x in sweep_str.split(',') if x.strip() != '']
            except Exception:
                sweep_thresholds = []
        sweep_thresholds = [t for t in sweep_thresholds if 0.0 < float(t) < 1.0]
        sweep_miou = {float(t): AverageMeter() for t in sweep_thresholds}

        for thresh in thresholds:
            prec[thresh] = AverageMeter()

    image_instance_counts = defaultdict(int)
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(test_loader):
            imgs_ir, imgs_vis, word_id, word_mask, bbox, seg_map, ratio, dw, dh, im_id, phrase, draw_img_ir, draw_img_vis = batch_data
            
            imgs_ir = imgs_ir.to(device)
            imgs_vis = imgs_vis.to(device)
            word_id = word_id.to(device)
            word_mask = word_mask.to(device)
            seg_map = seg_map.to(device)

            orig_h, orig_w = int(imgs_vis.shape[-2]), int(imgs_vis.shape[-1])
            resized_for_model = False
            if getattr(args, 'use_original_size', False):
                pad_h = (16 - (orig_h % 16)) % 16
                pad_w = (16 - (orig_w % 16)) % 16
                if pad_h != 0 or pad_w != 0:
                    imgs_ir = F.pad(imgs_ir, (0, pad_w, 0, pad_h), mode='replicate')
                    imgs_vis = F.pad(imgs_vis, (0, pad_w, 0, pad_h), mode='replicate')
                    resized_for_model = True
            
            # Forward - 模型返回2个输出（简化架构）：
            # - mask_out: 分割mask
            # - fused_image: RIS decoder输出
            # Model expects a list of strings, phrase is a single string per batch item
            if getattr(args, 'test_stage', 1) == 2:
                model.training_stage = 1
                debug_state['enabled'] = bool(getattr(args, 'debug_fusion', False) and batch_idx < int(getattr(args, 'debug_fusion_max_batches', 0)))
                debug_state['tag'] = 'stage1_global'
                mask_out_global, fused_global = model(imgs_ir, imgs_vis, word_id, word_mask, [phrase[0]])
                model.training_stage = 2
                debug_state['enabled'] = bool(getattr(args, 'debug_fusion', False) and batch_idx < int(getattr(args, 'debug_fusion_max_batches', 0)))
                debug_state['tag'] = 'stage2_ctrl'
                mask_out, fused_image = model(imgs_ir, imgs_vis, word_id, word_mask, [phrase[0]])
            else:
                model.training_stage = 1
                debug_state['enabled'] = bool(getattr(args, 'debug_fusion', False) and batch_idx < int(getattr(args, 'debug_fusion_max_batches', 0)))
                debug_state['tag'] = 'stage1_global'
                mask_out, fused_image = model(imgs_ir, imgs_vis, word_id, word_mask, [phrase[0]])
                fused_global = fused_image
            debug_state['enabled'] = False
            debug_state['tag'] = ''
            mask_out = mask_out.sigmoid()

            if resized_for_model:
                mask_out = mask_out[..., :orig_h, :orig_w]
                fused_image = fused_image[..., :orig_h, :orig_w]
                fused_global = fused_global[..., :orig_h, :orig_w]
            
            # Process predictions
            # NOTE: Regardless of --use_original_size, we always save visualization outputs
            # at the original image resolution (draw_img_vis size).
            save_h, save_w = int(draw_img_vis[0].shape[0]), int(draw_img_vis[0].shape[1])
            
            # For evaluation, keep the native resolution of mask_out/seg_map as produced by the loader/model.
            mask_out_np = mask_out[0].data.cpu().numpy().transpose(1, 2, 0)
            mask_out_np = np.ascontiguousarray(mask_out_np)
            # Squeeze to remove channel dimension if present
            if mask_out_np.ndim == 3 and mask_out_np.shape[2] == 1:
                mask_out_np = mask_out_np.squeeze(-1)
            
            # GT mask也是原图尺寸
            seg_map_np = np.ascontiguousarray(seg_map[0, 0].cpu().numpy())
            
            seg_iou = 0.0
            if compute_seg_metrics:
                # Calculate metrics - 使用原始尺寸的mask
                mask_for_eval = mask_out_np

                seg_iou, seg_prec, inter_cnt, union_cnt = cal_seg_iou2(seg_map_np, mask_for_eval, args.seg_thresh)
                miou_seg.update(seg_iou, 1)
                overall_intersection += float(inter_cnt)
                overall_union += float(union_cnt)
                for thresh in thresholds:
                    prec[thresh].update(seg_prec[thresh], 1)

                if sweep_miou:
                    for t in sweep_thresholds:
                        mask_t = mask_out_np
                        seg_iou_t, _ = cal_seg_iou(seg_map_np, mask_t, float(t))
                        sweep_miou[float(t)].update(seg_iou_t, 1)

            # Save outputs
            if True:
                # Stage-specific output processing
                test_stage = getattr(args, 'test_stage', 3)

                # Process fused outputs (model output resolution may differ from original size when
                # --use_original_size is not used). Always resize saved outputs to (save_h, save_w).
                fused_np_f = fused_image[0].data.detach().float().cpu().numpy().transpose(1, 2, 0)
                fused_np_f = np.ascontiguousarray(fused_np_f)
                if fused_np_f.shape[0] != save_h or fused_np_f.shape[1] != save_w:
                    fused_np_f = cv2.resize(fused_np_f, (save_w, save_h), interpolation=cv2.INTER_LINEAR)
                fused_np = np.clip(fused_np_f * 255.0, 0.0, 255.0).astype(np.uint8)
                fused_np = np.ascontiguousarray(fused_np)
                fused_np_bgr = cv2.cvtColor(fused_np, cv2.COLOR_RGB2BGR)

                fused_global_np_f = fused_global[0].data.detach().float().cpu().numpy().transpose(1, 2, 0)
                fused_global_np_f = np.ascontiguousarray(fused_global_np_f)
                if fused_global_np_f.shape[0] != save_h or fused_global_np_f.shape[1] != save_w:
                    fused_global_np_f = cv2.resize(fused_global_np_f, (save_w, save_h), interpolation=cv2.INTER_LINEAR)
                fused_global_np = np.clip(fused_global_np_f * 255.0, 0.0, 255.0).astype(np.uint8)
                fused_global_np = np.ascontiguousarray(fused_global_np)
                fused_global_np_bgr = cv2.cvtColor(fused_global_np, cv2.COLOR_RGB2BGR)

                # Save pred mask (uint8) at original size
                mask_out_np_save = mask_out_np
                if mask_out_np_save.shape[0] != save_h or mask_out_np_save.shape[1] != save_w:
                    mask_out_np_save = cv2.resize(mask_out_np_save, (save_w, save_h), interpolation=cv2.INTER_LINEAR)
                mask_save = np.ascontiguousarray((mask_out_np_save * 255.0).astype(np.uint8))

                image_name_raw = im_id[0]
                if isinstance(image_name_raw, torch.Tensor):
                    image_name = str(int(image_name_raw.item()))
                else:
                    image_name = str(image_name_raw)

                # Get GT mask (uint8) at original size
                seg_map_np_save = seg_map_np
                if seg_map_np_save.shape[0] != save_h or seg_map_np_save.shape[1] != save_w:
                    seg_map_np_save = cv2.resize(seg_map_np_save, (save_w, save_h), interpolation=cv2.INTER_NEAREST)
                gt_mask_save = np.ascontiguousarray((seg_map_np_save * 255).astype(np.uint8))

                # Stage-specific visualization + filenames
                instance_index = image_instance_counts[image_name]
                image_instance_counts[image_name] += 1
                base_name = f"{image_name}_{instance_index:02d}"
                
                if getattr(args, 'debug_fusion', False) and batch_idx < int(getattr(args, 'debug_fusion_max_batches', 0)):
                    dbg_dir = getattr(args, 'debug_fusion_dir', '')
                    if not isinstance(dbg_dir, str) or not dbg_dir.strip():
                        dbg_dir = os.path.join(args.output_dir, 'debug_fusion')
                    _save_fusion_debug(dbg_dir, base_name, 'stage1_global', fused_global, debug_buffers)
                    if test_stage != 1:
                        _save_fusion_debug(dbg_dir, base_name, 'stage2_ctrl', fused_image, debug_buffers)

                if test_stage == 1:
                    fused_filename = f'{base_name}_fused_global.png'
                else:
                    fused_filename = f'{base_name}_fused_ris.png'
                    fused_global_filename = f'{base_name}_fused_global.png'

                # Save single-image outputs per sample (no visualization grid)
                cv2.imwrite(os.path.join(args.output_dir, f'{base_name}_gt.png'), gt_mask_save)
                cv2.imwrite(os.path.join(args.output_dir, f'{base_name}_pred.png'), mask_save)
                cv2.imwrite(os.path.join(args.output_dir, fused_filename), fused_np_bgr)
                if test_stage != 1:
                    cv2.imwrite(os.path.join(args.output_dir, fused_global_filename), fused_global_np_bgr)

                if compute_seg_metrics:
                    print(f'[{batch_idx}/{len(test_loader)}] {base_name}: Stage{test_stage} IoU={seg_iou:.4f}, Phrase: {phrase[0]}')
                else:
                    print(f'[{batch_idx}/{len(test_loader)}] {base_name}: Stage{test_stage}, Phrase: {phrase[0]}')
    
    if compute_seg_metrics:
        # Print results
        print('\n' + '='*50)
        print('Test Results:')
        print('='*50)
        print('='*50)
        print(f'Mean IoU: {miou_seg.avg:.4f}')
        oiou = float((overall_intersection + 1e-10) / (overall_union + 1e-10))
        print(f'Overall IoU (oIoU): {oiou:.4f}')
        best_thr = None
        best_miou = -1.0
        if sweep_miou:
            sweep_items = []
            for t in sorted(sweep_thresholds):
                v = float(sweep_miou[float(t)].avg)
                sweep_items.append(f"{float(t):.2f}={v:.4f}")
                if v > best_miou:
                    best_miou = v
                    best_thr = float(t)
            if best_thr is not None:
                print(f"IoU_sweep {{{', '.join(sweep_items)}}}, best@{best_thr:.2f}={best_miou:.4f}")
        print('\nPrecision at different thresholds:')
        for thresh in thresholds:
            print(f"  P@{thresh:.2f}: {prec[thresh].avg:.4f}")
        print('='*50)

        metrics = {
            'seg': {
                'mean_iou': float(miou_seg.avg),
                'overall_iou': float(oiou),
                'p_at': {f"{float(thresh):.2f}": float(prec[thresh].avg) for thresh in thresholds},
                'sweep': {
                    'thresholds': [float(t) for t in sorted(sweep_thresholds)],
                    'miou': {f"{float(t):.2f}": float(sweep_miou[float(t)].avg) for t in sorted(sweep_thresholds)},
                    'best_threshold': None,
                    'best_miou': None,
                }
            },
            'meta': {
                'checkpoint': getattr(args, 'resume', None),
                'test_stage': int(getattr(args, 'test_stage', 1)),
                'seg_thresh': float(getattr(args, 'seg_thresh', 0.35)),
                'seg_thresh_sweep': getattr(args, 'seg_thresh_sweep', ''),
                'use_original_size': bool(getattr(args, 'use_original_size', False)),
            }
        }

        if sweep_miou and best_thr is not None:
            metrics['seg']['sweep']['best_threshold'] = float(best_thr)
            metrics['seg']['sweep']['best_miou'] = float(best_miou)
        else:
            metrics['seg']['sweep'] = None

        metrics_path = os.path.join(args.output_dir, 'metrics.json')
        try:
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            print(f"Saved metrics to: {metrics_path}")
        except Exception as exc:
            print(f"[ERROR] Failed to save metrics json to {metrics_path}: {exc}")

    test_stage = getattr(args, 'test_stage', 1)
    print(f'\nOutput Files (Stage {test_stage}):')
    print('  *_gt.png             - Ground truth mask')
    print('  *_pred.png           - Predicted mask')
    if test_stage == 1:
        print('  *_fused_global.png   - RIS decoder output with GlobalFusionLoss')
    else:
        print('  *_fused_ris.png      - Controllable fusion output (mask-conditioned)')
        print('  *_fused_global.png   - Global fusion output (no mask conditioning)')
    print('='*50)

if __name__ == "__main__":
    main()
