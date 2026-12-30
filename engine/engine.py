import time
import matplotlib as mpl
mpl.use('Agg')

import cv2
import numpy as np
import torch
import torch.nn.parallel
import torch.optim
from torch.autograd import Variable

import torch.nn.functional as F
from utils.parsing_metrics import cal_seg_iou, cal_seg_iou_loss
from utils.utils import AverageMeter, center_bbox_loss, dice_loss, sigmoid_focal_loss
from torch.cuda.amp import autocast, GradScaler

# Gradient clipping thresholds - Three-tier strategy
STAGE1_GRAD_CLIP = 800.0  # Base threshold for backbone modules
STAGE1_SEG_GRAD_CLIP = 1000.0  # Allow larger gradients for segmentation branch
STAGE1_CROSSMODAL_GRAD_CLIP = 200.0  # Strict clipping for cross-modal projection layers
STAGE2_GRAD_CLIP = 800.0

CENTER_BBOX_LOSS_W = 0.5

# Gradient anomaly detection
PREV_GRAD_NORM = None  # Track previous gradient norm for sudden drop detection


def check_gradients(model, batch_idx, print_freq=50):
    """
    检查梯度爆炸和消失
    Returns: dict with gradient statistics
    """
    grad_stats = {
        'total_norm': 0.0,
        'max_grad': 0.0,
        'min_grad': float('inf'),
        'nan_count': 0,
        'inf_count': 0,
        'zero_count': 0,
        'total_params': 0,
        'exploding_params': [],  # grad > 100
        'vanishing_params': [],  # grad < 1e-7
    }
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.data
            grad_stats['total_params'] += 1
            
            # 检查NaN/Inf
            nan_count = torch.isnan(grad).sum().item()
            inf_count = torch.isinf(grad).sum().item()
            grad_stats['nan_count'] += nan_count
            grad_stats['inf_count'] += inf_count
            
            if nan_count > 0 or inf_count > 0:
                continue
            
            # 计算梯度统计
            grad_norm = grad.norm(2).item()
            grad_max = grad.abs().max().item()
            grad_min = grad.abs().min().item()
            
            grad_stats['total_norm'] += grad_norm ** 2
            grad_stats['max_grad'] = max(grad_stats['max_grad'], grad_max)
            grad_stats['min_grad'] = min(grad_stats['min_grad'], grad_min)
            
            # 检查梯度爆炸 (grad > 100)
            if grad_max > 100:
                grad_stats['exploding_params'].append((name, grad_max))
            
            # 检查梯度消失 (grad < 1e-7)
            if grad_norm < 1e-7:
                grad_stats['vanishing_params'].append((name, grad_norm))
                grad_stats['zero_count'] += 1
    
    grad_stats['total_norm'] = grad_stats['total_norm'] ** 0.5
    
    # 只在需要时打印（减少日志量）
    should_print = (batch_idx % print_freq == 0)
    
    if should_print:
        print(f"  [Grad] norm={grad_stats['total_norm']:.4f}, max={grad_stats['max_grad']:.4f}, "
              f"NaN={grad_stats['nan_count']}, Inf={grad_stats['inf_count']}, Zero={grad_stats['zero_count']}")
        
        # 分类显示爆炸梯度参数
        if len(grad_stats['exploding_params']) > 0:
            crossmodal_explode = [p for p in grad_stats['exploding_params'] if 'lang_tf_enc' in p[0] or 'text_encoder' in p[0]]
            seg_explode = [p for p in grad_stats['exploding_params'] if 'mask_decoder' in p[0] or 'encoder.norm' in p[0]]
            other_explode = [p for p in grad_stats['exploding_params'] if p not in crossmodal_explode and p not in seg_explode]
            
            print(f"  [WARNING] Gradient EXPLODING in {len(grad_stats['exploding_params'])} params:")
            if crossmodal_explode:
                print(f"    CrossModal: {crossmodal_explode[0][0]}={crossmodal_explode[0][1]:.1f} (clip@200)")
            if seg_explode:
                print(f"    Segmentation: {seg_explode[0][0]}={seg_explode[0][1]:.1f} (clip@1000)")
            if other_explode:
                print(f"    Backbone: {other_explode[0][0]}={other_explode[0][1]:.1f} (clip@800)")
        
        if grad_stats['zero_count'] > grad_stats['total_params'] * 0.5:
            print(f"  [WARNING] Gradient VANISHING: {grad_stats['zero_count']}/{grad_stats['total_params']} params have near-zero gradients")

    return grad_stats

def train_epoch(model, optimizer, data_loader, epoch, args, global_fusion_criterion, regional_fusion_criterion, regional_vis_fusion_criterion, seg_criterion, logger, scaler=None, ema=None):
    print('train at epoch %d'%epoch)
    
    # 初始化scaler（如果未传入）
    if scaler is None:
        scaler = GradScaler()
    
    # 获取当前学习率
    current_lr = optimizer.param_groups[0]['lr']
    print(f'Current learning rate: {current_lr:.6e}')
    logger.info(f'Epoch {epoch}: Learning rate = {current_lr:.6e}')
    
    batch_time = AverageMeter()
    losses = AverageMeter()
    dice_losses = AverageMeter()
    sigmoid_focal_losses = AverageMeter()
    center_bbox_losses = AverageMeter()
    fusion_losses = AverageMeter()
    global_fusion_losses = AverageMeter()  # 全局融合损失
    regional_fusion_losses = AverageMeter()  # 关注区域融合损失
    regional_vis_fusion_losses = AverageMeter()  # 关注区域可见光融合损失

    # 初始化梯度消失保护计数器
    if not hasattr(args, 'grad_vanish_streak'):
        args.grad_vanish_streak = 0

    def update_grad_vanish_guard(grad_stats):
        """Log gradient anomalies without interrupting training."""
        if grad_stats is None:
            return
        total_params = max(1, grad_stats.get('total_params', 0))
        zero_count = grad_stats.get('zero_count', 0)
        zero_ratio = zero_count / total_params
        
        if zero_count > 500:
            critical_msg = (
                f"[Grad Guard] CRITICAL gradient vanishing detected! "
                f"Zero={zero_count}/{total_params} ({zero_ratio:.2%}). "
                f"Training will continue."
            )
            print(critical_msg)
            logger.error(critical_msg)
            return
        
        # 原有的渐进式监控
        if zero_ratio >= args.grad_vanish_ratio:
            args.grad_vanish_streak += 1
            warning_msg = (
                f"[Grad Guard] Vanishing ratio {zero_ratio:.2%} "
                f"(Zero={zero_count}/{total_params}), "
                f"streak={args.grad_vanish_streak}/{args.grad_vanish_patience}"
            )
            print(warning_msg)
            logger.warning(warning_msg)
            if args.grad_vanish_streak >= args.grad_vanish_patience:
                trigger_msg = (
                    "[Grad Guard] High near-zero gradient ratio persists. Training will continue."
                )
                print(trigger_msg)
                logger.error(trigger_msg)
                return
        else:
            if args.grad_vanish_streak != 0:
                logger.info(
                    f"[Grad Guard] Vanishing ratio recovered to {zero_ratio:.2%}, "
                    "resetting streak counter"
                )
            args.grad_vanish_streak = 0
    cos_losses = AverageMeter()
    model.train()
    if getattr(args, 'training_stage', 1) == 2:
        m = model.module if hasattr(model, 'module') else model
        train_backbone = bool(getattr(args, 'stage2_train_backbone', False))
        train_text = bool(getattr(args, 'stage2_train_text', False))
        train_fusion = bool(getattr(args, 'stage2_train_fusion', False))
        train_ctrl = bool(getattr(args, 'stage2_train_ctrl', True))
        freeze_seg = bool(getattr(args, 'stage2_freeze_seg', True))

        ctrl_names = (
            'fusion_decoder_ctrl',
            'fusion_adapter_ctrl',
            'ctrl_fusion_proj',
            'ctrl_fusion_unproj',
            'ctrl_text_proj',
            'ctrl_mask_prompt',
            'ctrl_mask_pool',
            'ctrl_attn',
            'ctrl_to_mod',
        )
        seg_names = (
            'encoder',
            'mask_decoder',
            'lang_tf_enc',
            'crif_decoder',
            'crif_proj',
        )
        fusion_names = (
            'fusion_high_ir',
            'fusion_high_vis',
            'fpn_ir',
            'fpn_vis',
            'detail_aggregator',
            'fusion_adapter',
            'fusion_decoder',
            'global_fusion',
            'global_gate',
        )

        def _set_named_modules(mod_names, train: bool):
            for n in mod_names:
                mod = getattr(m, n, None)
                if mod is None:
                    continue
                mod.train() if train else mod.eval()

        if not train_backbone:
            _set_named_modules(('image_encoder_ir', 'image_encoder_vis'), train=False)
        if not train_text:
            _set_named_modules(('text_encoder',), train=False)
        if not train_fusion:
            _set_named_modules(fusion_names, train=False)
        if freeze_seg:
            _set_named_modules(seg_names, train=False)

        if train_backbone:
            _set_named_modules(('image_encoder_ir', 'image_encoder_vis'), train=True)
        if train_text:
            _set_named_modules(('text_encoder',), train=True)
        if train_fusion:
            _set_named_modules(fusion_names, train=True)
        if not freeze_seg:
            _set_named_modules(seg_names, train=True)
        if train_ctrl:
            _set_named_modules(ctrl_names, train=True)
        else:
            _set_named_modules(ctrl_names, train=False)
    end = time.time()
    
    model_for_check = model.module if hasattr(model, 'module') else model
    if not hasattr(model_for_check, 'image_encoder_ir'):
        raise ValueError("CRIF-Net requires dual-stream model with 'image_encoder_ir'.")

    for batch_idx, batch_data in enumerate(data_loader):
        if len(batch_data) == 7:
            # CRIF-Net: dual-stream with IR+VIS + phrase_texts
            imgs_ir, imgs_vis, word_id, word_mask, bbox, seg_map, phrase_texts = batch_data
            imgs_ir = imgs_ir.cuda(non_blocking=True)
            imgs_vis = imgs_vis.cuda(non_blocking=True)
            word_id = word_id.cuda(non_blocking=True)
            word_mask = word_mask.cuda(non_blocking=True)
            bbox = bbox.cuda(non_blocking=True)
            seg_map = seg_map.cuda(non_blocking=True)
            image_ir = Variable(imgs_ir)
            image_vis = Variable(imgs_vis)
            word_id = Variable(word_id)
            word_mask = Variable(word_mask)
            bbox = Variable(bbox)
            seg_map = Variable(seg_map)
            # phrase_texts 是 list of str，不需要转 cuda

            amp_enabled = (scaler is not None) and torch.cuda.is_available()
            with autocast(enabled=amp_enabled):
                # 模型返回2个输出（简化架构）：
                # - mask_out: 分割mask
                # - fused_image: RIS decoder输出（Stage 1用GlobalLoss，Stage 3用RegionalLoss）
                mask_out, fused_image = model(image_ir, image_vis, word_id, word_mask, phrase_texts)
            
            # 非有限数值仅记录，不做nan_to_num/clamp/skip，让GradScaler在backward/step阶段处理
            if (not torch.isfinite(fused_image).all()) or (not torch.isfinite(mask_out).all()):
                if batch_idx % args.print_freq == 0:
                    msg = f"[NonFinite] Batch {batch_idx}: output has NaN/Inf."
                    try:
                        if scaler is not None:
                            msg += f" GradScaler scale={scaler.get_scale():.1f}"
                    except Exception:
                        pass
                    logger.warning(msg)
            
            # Let the model learn natural logit ranges through training
            # Only monitor for debugging (no intervention)
            if batch_idx % (args.print_freq * 5) == 0:
                with torch.no_grad():
                    mask_logit_max = mask_out.abs().max().item()
                    if mask_logit_max > 50.0:  # Only warn for extreme values
                        print(f"  [INFO] Mask logits range: max={mask_logit_max:.2f}")
            
            device = image_ir.device
            # Initialize losses
            seg_iou = torch.zeros((), device=device)
            
            # ============ Compute Segmentation Loss ============
            # Downsample seg_map to match mask_out's 1/2 resolution
            # mask_out: [B, 1, H/2, W/2], seg_map: [B, 1, H, W]
            mask_h, mask_w = mask_out.shape[-2:]
            if seg_map.shape[-2:] != (mask_h, mask_w):
                # Downsample seg_map using nearest neighbor (preserve binary mask)
                seg_map_resized = F.interpolate(seg_map.float(), size=(mask_h, mask_w), 
                                               mode='nearest')
            else:
                seg_map_resized = seg_map.float()
            
            # Convert to float32 for loss computation
            mask_out_fp32 = mask_out.float()
            # IMPORTANT: seg loss must use the same spatial resolution as mask_out
            seg_map_fp32 = seg_map_resized.float()
            
            dice_loss_ = dice_loss(mask_out_fp32, seg_map_fp32)
            label_smoothing = 0.0
            with torch.no_grad():
                fg_ratio = seg_map_fp32.flatten(1).mean(1)
                alpha_t = (0.75 - (fg_ratio / 0.2) * 0.5).clamp(0.25, 0.75)
                gamma_t = (2.0 - (fg_ratio / 0.2) * 1.0).clamp(1.0, 2.0)
            sigmoid_focal_loss_ = sigmoid_focal_loss(mask_out_fp32, seg_map_fp32, alpha=alpha_t, gamma=gamma_t, label_smoothing=label_smoothing)
            center_bbox_loss_ = center_bbox_loss(mask_out_fp32, bbox, bbox_ref_size=(seg_map.size(-2), seg_map.size(-1)))
            seg_loss = dice_loss_ + sigmoid_focal_loss_ + CENTER_BBOX_LOSS_W * center_bbox_loss_
            
            # Compute IoU for monitoring (after sigmoid)
            with torch.no_grad():
                mask_out_prob = torch.sigmoid(mask_out_fp32)
                mask_out_np = mask_out_prob.cpu().numpy()
                seg_map_np = seg_map_fp32.cpu().numpy()
                seg_iou = cal_seg_iou_loss(seg_map_np, mask_out_np, args.seg_thresh)

            # ============ Two-Stage Joint Training Loss Strategy ==========
            training_stage = getattr(args, 'training_stage', 2)  # Default to stage 2

            # ============ Compute Fusion Loss (Stage-specific) ==========
            global_fusion_loss = torch.zeros((), device=device)
            regional_fusion_loss = torch.zeros((), device=device)
            regional_vis_fusion_loss = torch.zeros((), device=device)
            global_fusion_dict = {}
            regional_fusion_dict = {}
            regional_vis_fusion_dict = {}

            if global_fusion_criterion is not None and regional_fusion_criterion is not None and regional_vis_fusion_criterion is not None:
                ir_denorm = torch.clamp(image_ir, 0, 1)
                vis_denorm = torch.clamp(image_vis, 0, 1)
                fused_denorm = torch.clamp(fused_image, 0, 1)

                # Now all outputs are already at input size, no need to resize
                # ir_denorm, vis_denorm, fused_denorm, mask_out are all [B, C, H, W]
                # seg_map is also at input size [B, 1, H, W]
                seg_mask_resized = seg_map

                # Stage 1: GlobalFusionLoss (no mask guidance, global fusion)
                # Stage 2: RegionalWeightedFusionLoss (mask guidance, controllable fusion)
                if training_stage == 1:
                    global_fusion_loss, global_fusion_dict = global_fusion_criterion(
                        vis_denorm, ir_denorm, fused_denorm
                    )
                    fusion_loss_ = global_fusion_loss
                else:
                    gt_mask_for_fusion = (seg_mask_resized.float() > 0.5).float()
                    regional_fusion_loss, regional_fusion_dict = regional_fusion_criterion(
                        vis_denorm, ir_denorm, fused_denorm,
                        seg_mask=gt_mask_for_fusion
                    )
                    regional_vis_fusion_loss, regional_vis_fusion_dict = regional_vis_fusion_criterion(
                        vis_denorm, ir_denorm, fused_denorm,
                        seg_mask=gt_mask_for_fusion
                    )
                    w_ir = float(getattr(args, 'w_fusion_ir', 1.0))
                    w_vis = float(getattr(args, 'w_fusion_vis', 0.0))
                    fusion_loss_ = w_ir * regional_fusion_loss + w_vis * regional_vis_fusion_loss
            else:
                fusion_loss_ = torch.zeros((), device=device)
            
            # ============ Stage-specific Loss Combination ============
            # 新的两阶段策略：两个阶段都进行联合训练
            if training_stage == 1:
                # Stage 1: Joint training (GlobalFusionLoss + SegmentationLoss)
                loss = args.w_seg * seg_loss + args.w_fusion * fusion_loss_
            else:  # training_stage == 2
                loss = args.w_fusion * fusion_loss_

            # Loss component logging for all stages
            if batch_idx % args.print_freq == 0:
                logger.info(
                    '[Seg Loss] Dice={:.4f}, Focal={:.4f}, Center={:.4f}, Total={:.4f}'.format(
                        dice_loss_.item(), sigmoid_focal_loss_.item(), center_bbox_loss_.item(), seg_loss.item()
                    )
                )
                if training_stage == 1 and global_fusion_dict:
                    # Protect logging from NaN values.
                    component_str = ', '.join(
                        f'{k}={v.item():.4f}' if torch.isfinite(v).all() else f'{k}=NaN'
                        for k, v in global_fusion_dict.items()
                    )
                    logger.info(f'[Fusion Loss - Stage1] {component_str}, WeightedSeg={args.w_seg * seg_loss.item():.4f}')
                elif training_stage == 2 and (regional_fusion_dict or regional_vis_fusion_dict):
                    w_ir = float(getattr(args, 'w_fusion_ir', 1.0))
                    w_vis = float(getattr(args, 'w_fusion_vis', 0.0))
                    ir_str = ''
                    vis_str = ''
                    if regional_fusion_dict:
                        ir_str = ', '.join(f'{k}={v.item():.4f}' for k, v in regional_fusion_dict.items())
                    if regional_vis_fusion_dict:
                        vis_str = ', '.join(f'{k}={v.item():.4f}' for k, v in regional_vis_fusion_dict.items())
                    logger.info(
                        f'[Fusion Loss - Stage2] w_ir={w_ir:.3f}, w_vis={w_vis:.3f}, '
                        f'IR({ir_str}), VIS({vis_str}), '
                        f'WeightedFusion={args.w_fusion * fusion_loss_.item():.4f}'
                    )

            # 合并loss字典（添加前缀区分）- for all stages
            fusion_dict = {
                'global_' + k: v for k, v in global_fusion_dict.items()
            }
            fusion_dict.update({
                'regional_ir_' + k: v for k, v in regional_fusion_dict.items()
            })
            fusion_dict.update({
                'regional_vis_' + k: v for k, v in regional_vis_fusion_dict.items()
            })
            fusion_dict['total'] = fusion_loss_
                
            # 仅记录非有限loss，不做修复/clip/dummy，让GradScaler处理
            if not torch.isfinite(loss):
                if batch_idx % args.print_freq == 0:
                    msg = f"[NonFinite] Batch {batch_idx}: loss has NaN/Inf."
                    try:
                        if scaler is not None:
                            msg += f" GradScaler scale={scaler.get_scale():.1f}"
                    except Exception:
                        pass
                    logger.warning(msg)

            if batch_idx == 0 and epoch == 0:
                if isinstance(loss, torch.Tensor) and (loss.device != device):
                    raise RuntimeError(f"Device mismatch: loss on {loss.device}, expected {device}")
                for n, p in model.named_parameters():
                    if p.requires_grad and (p.device != device):
                        raise RuntimeError(f"Device mismatch: param '{n}' on {p.device}, expected {device}")

            optimizer.zero_grad()
            
                # Keep the unscale state outside the retry branch.
            unscale_called = False
            
            if scaler is not None:
                scaler.scale(loss).backward()

                def ensure_unscaled():
                    nonlocal unscale_called
                    if not unscale_called:
                        scaler.unscale_(optimizer)
                        unscale_called = True
                
                # Apply adaptive gradient clipping.
                # 问题1：固定小阈值(20)在低LR时压缩小梯度→消失
                # 问题2：完全移除裁剪→从checkpoint恢复时Adam动量遇到大梯度→爆炸
                # Three-tier gradient clipping for Stage 1
                ensure_unscaled()
                
                if training_stage == 1:
                    seg_params = []
                    crossmodal_params = []
                    other_params = []
                    
                    # Cross-modal layer keywords
                    crossmodal_keywords = [
                        'lang_tf_enc.visual_proj',
                        'lang_tf_enc.text_proj',
                        'lang_tf_enc.dense_q',
                        'lang_tf_enc.dense_k',
                        'lang_tf_enc.dense_v',
                        'lang_tf_enc.cross_attn_layers',
                        'lang_tf_enc.output_proj',
                        'text_encoder.transformer'  # When tunelang=True
                    ]

                    seg_names_raw = getattr(args, 'seg_param_names', [])
                    if isinstance(seg_names_raw, (str, bytes)):
                        seg_names_raw = [seg_names_raw]
                    elif not isinstance(seg_names_raw, (list, tuple, set)):
                        seg_names_raw = [seg_names_raw]
                    seg_names = []
                    for sn in seg_names_raw:
                        if sn is None:
                            continue
                        if isinstance(sn, bytes):
                            try:
                                sn = sn.decode('utf-8', errors='ignore')
                            except Exception:
                                sn = str(sn)
                        elif not isinstance(sn, str):
                            sn = str(sn)
                        if sn:
                            seg_names.append(sn)
                    for param_name, param in model.named_parameters():
                        if param.grad is not None:
                            # Ensure param_name is a string for safe comparison
                            if not isinstance(param_name, str):
                                continue
                            # Priority 1: Segmentation branch
                            if seg_names and any(seg_name in param_name for seg_name in seg_names):
                                seg_params.append(param)
                            # Priority 2: Cross-modal projection layers
                            elif any(kw in param_name for kw in crossmodal_keywords):
                                crossmodal_params.append(param)
                            # Priority 3: Other parameters
                            else:
                                other_params.append(param)
                    
                    # Apply three-tier clipping and compute total norm
                    seg_norm = torch.nn.utils.clip_grad_norm_(seg_params, max_norm=STAGE1_SEG_GRAD_CLIP) if seg_params else 0.0
                    cross_norm = torch.nn.utils.clip_grad_norm_(crossmodal_params, max_norm=STAGE1_CROSSMODAL_GRAD_CLIP) if crossmodal_params else 0.0
                    other_norm = torch.nn.utils.clip_grad_norm_(other_params, max_norm=STAGE1_GRAD_CLIP) if other_params else 0.0
                    total_grad_norm = max(seg_norm, cross_norm, other_norm)
                else:
                    # Stage 2: uniform clipping
                    total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=STAGE2_GRAD_CLIP)

                # Optional global clipping (safety net). Disabled by default.
                if getattr(args, 'grad_clip_max_norm', 0.0) and float(args.grad_clip_max_norm) > 0.0:
                    total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_max_norm))
                
                # Detect abrupt gradient drops before updating the optimizer.
                global PREV_GRAD_NORM
                if PREV_GRAD_NORM is not None and PREV_GRAD_NORM > 10.0:
                    grad_drop_ratio = (PREV_GRAD_NORM - total_grad_norm) / PREV_GRAD_NORM
                    if grad_drop_ratio > 0.8 and total_grad_norm < 10.0:
                        if batch_idx % args.print_freq == 0:
                            print(f"  [WARNING] Gradient norm sudden drop: {PREV_GRAD_NORM:.2f} → {total_grad_norm:.2f} ({grad_drop_ratio*100:.1f}% drop)")
                            print(f"  → Gradient drop detected; continuing without special handling")
                PREV_GRAD_NORM = total_grad_norm
                
                # 检查梯度中的NaN/Inf - 关键修复：跳过batch而不是清零梯度
                has_nan_inf = False
                nan_params = []
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            has_nan_inf = True
                            nan_params.append(name)
                
                if has_nan_inf:
                    ensure_unscaled()
                    if batch_idx % args.print_freq == 0:
                        print(f"  [WARNING] NaN/Inf gradients in {len(nan_params)} parameters - ATTEMPTING RECOVERY")
                        if len(nan_params) <= 10:
                            print(f"    Affected params: {nan_params}")
                        try:
                            print(f"    GradScaler scale: {scaler.get_scale():.1f}")
                        except Exception:
                            pass
                    
                    # 关键修复：不要做额外forward+dummy loss的“恢复更新”（会进一步破坏数值稳定性）
                    # 交给GradScaler的内置机制：scaler.step会在检测到inf/nan时自动跳过step，并在scaler.update时降低scale
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    continue
                
                # 梯度检测（在裁剪后）并触发保护机制
                if batch_idx % args.print_freq == 0:
                    grad_stats = check_gradients(model, batch_idx, args.print_freq)
                    update_grad_vanish_guard(grad_stats)
                
                # Periodically clear the CUDA cache to limit memory fragmentation.
                if batch_idx > 0 and batch_idx % 200 == 0:
                    torch.cuda.empty_cache()
                
                scaler.step(optimizer)
                scaler.update()

                if ema is not None:
                    ema_model = model.module if hasattr(model, 'module') else model
                    ema.update(ema_model)
                
                # Update learning rate scheduler (iteration-based)
                if hasattr(args, 'scheduler') and args.scheduler is not None:
                    args.scheduler.step()
            else:
                loss.backward()
                # 更aggressive的梯度裁剪以稳定训练
                total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                
                # 检查梯度中的NaN/Inf - 跳过batch而不是清零梯度
                has_nan_inf = False
                nan_params = []
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            has_nan_inf = True
                            nan_params.append(name)
                
                if has_nan_inf:
                    if batch_idx % args.print_freq == 0:
                        print(f"  [WARNING] NaN/Inf gradients in {len(nan_params)} parameters - SKIPPING batch")
                    optimizer.zero_grad()
                    continue
                
                # 梯度检测（在裁剪后）并触发保护机制
                if batch_idx % args.print_freq == 0:
                    grad_stats = check_gradients(model, batch_idx, args.print_freq)
                    update_grad_vanish_guard(grad_stats)
                
                # Periodically clear the CUDA cache to limit memory fragmentation.
                if batch_idx > 0 and batch_idx % 200 == 0:
                    torch.cuda.empty_cache()
                
                optimizer.step()

                if ema is not None:
                    ema_model = model.module if hasattr(model, 'module') else model
                    ema.update(ema_model)
                
                # Update learning rate scheduler (iteration-based)
                if hasattr(args, 'scheduler') and args.scheduler is not None:
                    args.scheduler.step()

            losses.update(loss.item(), imgs_ir.size(0))
            dice_losses.update(dice_loss_.item(), imgs_ir.size(0))
            sigmoid_focal_losses.update(sigmoid_focal_loss_.item(), imgs_ir.size(0))
            center_bbox_losses.update(center_bbox_loss_.item(), imgs_ir.size(0))
            
            # Update fusion losses
            if global_fusion_criterion is not None:
                fusion_losses.update(fusion_loss_.item(), imgs_ir.size(0))
                global_fusion_losses.update(global_fusion_loss.item(), imgs_ir.size(0))
                regional_fusion_losses.update(regional_fusion_loss.item(), imgs_ir.size(0))
                regional_vis_fusion_losses.update(regional_vis_fusion_loss.item(), imgs_ir.size(0))
            
            # seg_iou can be float (stage 1) or tensor (stage 2/3)
            if isinstance(seg_iou, (int, float)):
                cos_losses.update(seg_iou, imgs_ir.size(0))
            else:
                cos_losses.update(seg_iou.mean().item(), imgs_ir.size(0))
            
        else:
            # Original single-stream model
            raise ValueError(f"CRIF dual-stream training expects 7 items, got {len(batch_data)}")
        
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # 确保定期打印（即使batch_idx不是print_freq的整数倍）
        should_print = (batch_idx % args.print_freq == 0) or (batch_idx == len(data_loader) - 1)
        
        if should_print:
            # 计算预计剩余时间
            eta_seconds = batch_time.avg * (len(data_loader) - batch_idx)
            eta_minutes = eta_seconds / 60.0
            eta_time = time.strftime('%H:%M:%S', time.gmtime(eta_seconds))
            
            # 计算已用时间（分钟）
            elapsed_minutes = batch_time.avg * (batch_idx + 1) / 60.0
            
            # 获取当前学习率
            current_lr = optimizer.param_groups[0]['lr']
            training_stage = getattr(args, 'training_stage', 2)
            
            # Stage-specific logging format
            if training_stage == 1:
                # Stage 1: Joint training (GlobalFusionLoss + SegmentationLoss)
                print_str = 'Epoch [{0}][{1}/{2}] [Stage1-Joint] | ' \
                    'Loss {loss.avg:.4f} (Seg:{seg:.3f} GlobalFus:{gfus:.3f}) | ' \
                    'IoU {iou.avg:.4f} | ' \
                    'LR {lr:.2e} | ' \
                    'Time {elapsed:.1f}m/{eta} (ETA: {eta_min:.1f}m)' \
                    .format(epoch, batch_idx, len(data_loader), 
                            loss=losses, 
                            seg=dice_losses.avg + sigmoid_focal_losses.avg + CENTER_BBOX_LOSS_W * center_bbox_losses.avg,
                            gfus=global_fusion_losses.avg,
                            iou=cos_losses,
                            lr=current_lr,
                            elapsed=elapsed_minutes,
                            eta=eta_time,
                            eta_min=eta_minutes)
            else:  # training_stage == 2
                # Stage 2: Joint training (RegionalWeightedFusionLoss + SegmentationLoss)
                print_str = 'Epoch [{0}][{1}/{2}] [Stage2-Controllable] | ' \
                    'Loss {loss.avg:.4f} (Seg:{seg:.3f} RegionalFus(IR:{rfus:.3f} VIS:{vfus:.3f})) | ' \
                    'IoU {iou.avg:.4f} | ' \
                    'LR {lr:.2e} | ' \
                    'Time {elapsed:.1f}m/{eta} (ETA: {eta_min:.1f}m)' \
                    .format(epoch, batch_idx, len(data_loader), 
                            loss=losses, 
                            seg=dice_losses.avg + sigmoid_focal_losses.avg + CENTER_BBOX_LOSS_W * center_bbox_losses.avg,
                            rfus=regional_fusion_losses.avg,
                            vfus=regional_vis_fusion_losses.avg,
                            iou=cos_losses,
                            lr=current_lr,
                            elapsed=elapsed_minutes,
                            eta=eta_time,
                            eta_min=eta_minutes)
            # 仅使用logger避免重复输出
            logger.info(print_str)

    return losses.avg, cos_losses.avg


def evaluate_epoch(model, data_loader, epoch, args, global_fusion_criterion, regional_fusion_criterion, regional_vis_fusion_criterion, logger):
    """
    Validation pass that mirrors train_epoch forward logic but without gradient updates.
    Returns (avg_loss, avg_iou, avg_fusion_loss)
    """
    if data_loader is None or len(data_loader) == 0:
        return 0.0, 0.0, 0.0
    
    model.eval()
    losses = AverageMeter()
    dice_losses = AverageMeter()
    sigmoid_focal_losses = AverageMeter()
    center_bbox_losses = AverageMeter()
    fusion_losses = AverageMeter()
    global_fusion_losses = AverageMeter()
    regional_fusion_losses = AverageMeter()
    regional_vis_fusion_losses = AverageMeter()
    miou_seg = AverageMeter()

    sweep_thresholds = []
    sweep_str = getattr(args, 'seg_thresh_sweep', '')
    if isinstance(sweep_str, str) and sweep_str.strip():
        try:
            sweep_thresholds = [float(x) for x in sweep_str.split(',') if x.strip() != '']
        except Exception:
            sweep_thresholds = []
    sweep_thresholds = [t for t in sweep_thresholds if 0.0 < float(t) < 1.0]
    sweep_miou = {float(t): AverageMeter() for t in sweep_thresholds}
    
    # Precision at different thresholds (optional - can be disabled for faster validation)
    # prec = dict()
    # thresholds = np.arange(0.5, 1, 0.05)
    # for thresh in thresholds:
    #     prec[thresh] = AverageMeter()
    
    training_stage = getattr(args, 'training_stage', 2)
    model_for_check = model.module if hasattr(model, 'module') else model
    if not hasattr(model_for_check, 'image_encoder_ir'):
        raise ValueError("CRIF-Net requires dual-stream model with 'image_encoder_ir'.")
    
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(data_loader):
            # Unified interface: evaluate_epoch always expects validation mode data (13 items for dual-stream)
            # Dual-stream validation with fixed-size input - simplified IoU calculation
            if len(batch_data) != 13:
                raise ValueError(f"Dual-stream validation expects 13 items, got {len(batch_data)}. "
                               f"Ensure val_dataset has test_mode=True")
            imgs_ir, imgs_vis, word_id, word_mask, bbox, seg_map, ratio, dw, dh, im_id, phrase_texts, draw_img_ir, draw_img_vis = batch_data
            imgs_ir = imgs_ir.cuda(non_blocking=True)
            imgs_vis = imgs_vis.cuda(non_blocking=True)
            word_id = word_id.cuda(non_blocking=True)
            word_mask = word_mask.cuda(non_blocking=True)
            bbox = bbox.cuda(non_blocking=True)
            seg_map = seg_map.cuda(non_blocking=True)
            
            with autocast():
                mask_out, fused_image = model(imgs_ir, imgs_vis, word_id, word_mask, phrase_texts)
                
                # Resize mask to the original image size for evaluation
                # mask_out shape: [B, 1, H/2, W/2] (e.g., [B, 1, 192, 192] for 384 input)
                # Need to: 1) resize to args.size, 2) crop padding, 3) resize to original
                mask_out_prob = torch.sigmoid(mask_out.float())
                
                batch_size = imgs_ir.size(0)
                # Process each sample individually for original size evaluation
                for i in range(batch_size):
                    # Get single sample
                    # NOTE:
                    # cal_seg_iou expects gt shape [1, H, W] and pred shape [H, W].
                    # If pred is [H, W, 1], NumPy will broadcast with gt [1, H, W]
                    # into a wrong [H, H, W] tensor, causing near-zero IoU.
                    mask_single = mask_out_prob[i, 0].detach().cpu().numpy()  # [H_pred, W_pred]
                    seg_map_single = seg_map[i].detach().cpu().numpy()  # [1, H, W]
                    
                    # Step 1: Resize mask from H/2×W/2 to args.size×args.size
                    mask_resized = cv2.resize(mask_single, (args.size, args.size),
                                             interpolation=cv2.INTER_LINEAR)
                    if mask_resized.ndim == 3:
                        mask_resized = mask_resized.squeeze(-1)
                    # Step 2: Crop padding to get actual image region
                    ih = seg_map_single.shape[-2]
                    iw = seg_map_single.shape[-1]
                    ratio_val = float(ratio[i])
                    nh = int(ih * ratio_val)
                    nw = int(iw * ratio_val)
                    top = int(dh[i])
                    bottom = nh + top
                    left = int(dw[i])
                    right = nw + left
                    
                    # Crop the padded region
                    mask_cropped = mask_resized[top:bottom, left:right]
                    
                    # Step 3: Resize to original image dimensions
                    new_shape = (iw, ih)  # width, height for cv2.resize
                    mask_final = cv2.resize(mask_cropped, new_shape, 
                                           interpolation=cv2.INTER_LINEAR)
                    
                    # Calculate IoU on original size
                    seg_iou_single, _ = cal_seg_iou(seg_map_single, mask_final, args.seg_thresh)
                    miou_seg.update(seg_iou_single, 1)

                    if sweep_miou:
                        for t in sweep_thresholds:
                            seg_iou_t, _ = cal_seg_iou(seg_map_single, mask_final, float(t))
                            sweep_miou[float(t)].update(seg_iou_t, 1)
                
                # For loss calculation (on fixed size - not used in validation)
                # Keep for consistency but not critical for val metrics
                mask_out_fp32 = mask_out.float()
                # IMPORTANT: seg loss must use the same spatial resolution as mask_out
                mask_h, mask_w = mask_out_fp32.shape[-2:]
                if seg_map.shape[-2:] != (mask_h, mask_w):
                    seg_map_resized = F.interpolate(seg_map.float(), size=(mask_h, mask_w), mode='nearest')
                else:
                    seg_map_resized = seg_map.float()
                seg_map_fp32 =seg_map_resized.float()
                with torch.no_grad():
                    fg_ratio = seg_map_fp32.flatten(1).mean(1)
                    alpha_t = (0.75 - (fg_ratio / 0.2) * 0.5).clamp(0.25, 0.75)
                    gamma_t = (2.0 - (fg_ratio / 0.2) * 1.0).clamp(1.0, 2.0)
                dice_loss_ = dice_loss(mask_out_fp32, seg_map_fp32)
                sigmoid_focal_loss_ = sigmoid_focal_loss(mask_out_fp32, seg_map_fp32, alpha=alpha_t, gamma=gamma_t)
                center_bbox_loss_ = center_bbox_loss(mask_out_fp32, bbox, bbox_ref_size=(seg_map.size(-2), seg_map.size(-1)))
                seg_loss = dice_loss_ + sigmoid_focal_loss_ + CENTER_BBOX_LOSS_W * center_bbox_loss_
                
                global_fusion_loss = torch.tensor(0.0, device=mask_out.device)
                regional_fusion_loss = torch.tensor(0.0, device=mask_out.device)
                regional_vis_fusion_loss = torch.tensor(0.0, device=mask_out.device)
                fusion_loss_ = torch.tensor(0.0, device=mask_out.device)
                
                if global_fusion_criterion is not None and regional_fusion_criterion is not None:
                    ir_denorm = torch.clamp(imgs_ir, 0, 1)
                    vis_denorm = torch.clamp(imgs_vis, 0, 1)
                    fused_denorm = torch.clamp(fused_image, 0.01, 0.99)
                    
                    if training_stage == 1:
                        global_fusion_loss, _ = global_fusion_criterion(
                            vis_denorm, ir_denorm, fused_denorm
                        )
                        fusion_loss_ = global_fusion_loss
                    else:
                        gt_mask_for_fusion = (seg_map.float() > 0.5).float()
                        regional_fusion_loss, _ = regional_fusion_criterion(
                            vis_denorm, ir_denorm, fused_denorm,
                            seg_mask=gt_mask_for_fusion
                        )
                        if regional_vis_fusion_criterion is not None:
                            regional_vis_fusion_loss, _ = regional_vis_fusion_criterion(
                                vis_denorm, ir_denorm, fused_denorm,
                                seg_mask=gt_mask_for_fusion
                            )
                        w_ir = float(getattr(args, 'w_fusion_ir', 1.0))
                        w_vis = float(getattr(args, 'w_fusion_vis', 0.0))
                        fusion_loss_ = w_ir * regional_fusion_loss + w_vis * regional_vis_fusion_loss
                
                loss = args.w_seg * seg_loss + args.w_fusion * fusion_loss_
                if training_stage != 1:
                    loss = args.w_fusion * fusion_loss_
            
            losses.update(loss.item(), seg_map.size(0))
            dice_losses.update(dice_loss_.item(), seg_map.size(0))
            sigmoid_focal_losses.update(sigmoid_focal_loss_.item(), seg_map.size(0))
            center_bbox_losses.update(center_bbox_loss_.item(), seg_map.size(0))
            fusion_losses.update(fusion_loss_.item(), seg_map.size(0))
            if training_stage == 1:
                global_fusion_losses.update(global_fusion_loss.item(), seg_map.size(0))
            else:
                regional_fusion_losses.update(regional_fusion_loss.item(), seg_map.size(0))
                regional_vis_fusion_losses.update(regional_vis_fusion_loss.item(), seg_map.size(0))
    
    model.train()
    
    # Log validation results (simplified - only main metrics)
    logger.info(
        f"[Validation] Epoch {epoch+1}: loss={float(losses.avg):.4f}, "
        f"Dice={float(dice_losses.avg):.4f}, Focal={float(sigmoid_focal_losses.avg):.4f}, Center={float(center_bbox_losses.avg):.4f}, "
        f"IoU={float(miou_seg.avg):.4f}"
    )

    if sweep_miou:
        sweep_items = []
        best_thr = None
        best_miou = -1.0
        for t in sorted(sweep_thresholds):
            v = float(sweep_miou[float(t)].avg)
            sweep_items.append(f"{float(t):.2f}={v:.4f}")
            if v > best_miou:
                best_miou = v
                best_thr = float(t)
        if best_thr is not None:
            logger.info(f"[Validation] Epoch {epoch+1}: IoU_sweep {{{', '.join(sweep_items)}}}, best@{best_thr:.2f}={best_miou:.4f}")
    # Skip precision logging for cleaner output
    
    return losses.avg, miou_seg.avg, fusion_losses.avg
