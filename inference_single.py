"""
单图推理脚本
手动指定红外图像、可见光图像和文本查询，输出6图拼接可视化
"""
import os
import sys
import argparse
import re
import contextlib
import warnings
warnings.filterwarnings('ignore')
import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import clip

from model.crif_model import CRIF_Net

def _run_text_free_fusion(model, img_ir_tensor, img_vis_tensor):
    """
    Runs the pure image-fusion path (no text, no mask control).
    Returns a tensor with shape [B, 3, H, W].
    """
    if not hasattr(model, 'fusion_forward_only'):
        raise AttributeError("CRIF_Net is missing fusion_forward_only(); please update model/crif_model.py")
    return model.fusion_forward_only(img_ir_tensor, img_vis_tensor)


def _load_crif_model(device, clip_model, tunelang, checkpoint_path, input_size=480):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Build the model and load weights without verbose initialization output.
    with open(os.devnull, 'w') as devnull, contextlib.redirect_stdout(devnull):
        model = CRIF_Net(
            clip_model=clip_model,
            tunelang=tunelang,
            do=512,
            leaky=True,
            length=17,
            input_size=input_size
        )
        model = model.to(device)

        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get('state_dict', checkpoint)

        model_state = model.state_dict()
        filtered_state = {}
        for k, v in state_dict.items():
            if k not in model_state:
                continue
            if hasattr(v, 'shape') and hasattr(model_state[k], 'shape') and v.shape != model_state[k].shape:
                continue
            filtered_state[k] = v

        missing, unexpected = model.load_state_dict(filtered_state, strict=False)

        if missing and hasattr(model, 'sync_ctrl_from_global'):
            missing_ctrl = any(
                k.startswith('fusion_decoder_ctrl.') or k.startswith('fusion_adapter_ctrl.')
                for k in missing
            )
            if missing_ctrl:
                model.sync_ctrl_from_global()

    model.eval()
    return model


def preprocess_image(img_path, imsize, is_ir=False):
    """
    预处理图像
    Args:
        img_path: 图像路径
        imsize: 目标尺寸
        is_ir: 是否为红外图像
    Returns:
        img_tensor: 预处理后的tensor (1, 3, H, W)
        img_orig: 原始图像用于可视化 (H, W, 3) RGB
    """
    if is_ir:
        # 红外图像：灰度读取后转3通道
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"IR image not found: {img_path}")
        img_orig = np.stack([img] * 3, axis=-1)  # (H, W, 3)
    else:
        # 可见光图像：BGR读取后转RGB
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"VIS image not found: {img_path}")
        img_orig = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # (H, W, 3)
    
    # 归一化到[0,1]并转为tensor
    img_tensor = img_orig.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_tensor.transpose(2, 0, 1)).float()  # (3, H, W)
    img_tensor = img_tensor.unsqueeze(0)  # (1, 3, H, W)
    
    return img_tensor, img_orig

def _infer_text_bias_mode(text: str):
    t = (text or '').lower()
    if re.search(r'\b(?:infrared|ir)\b', t) or ('红外' in t):
        return 'ir'
    if re.search(r'\b(?:visible|vis)\b', t) or ('可见' in t):
        return 'vis'
    return 'ir'


def _extract_referring_phrase_after_of(text: str):
    """Strip a known control prefix while preserving 'of' inside the target.

    Examples:
        "Please enhance the infrared signature of the person in front of the car."
            -> "the person in front of the car"
        "Please restore the visible details of the nearest person walking on the road." ->
            "the nearest person walking on the road"

    If no suitable pattern is found, returns the original text.
    """
    s = (text or '').strip()
    prefix = re.match(
        r'^(?:please\s+)?(?:enhance\s+the\s+infrared\s+signature|'
        r'restore\s+the\s+visible\s+details)\s+of\s+',
        s, re.IGNORECASE,
    )
    if not prefix:
        return s

    ref = s[prefix.end():].rstrip(' .。!！?？,，;；:：')
    return ref or s


def inference(ir_path, vis_path, text_query=None, checkpoint_stage1='', checkpoint_stage2='',
              output_path='output_inference.png', imsize=416, gpu='0',
              clip_model='RN50', seg_thresh=0.35,
              tunelang=False, use_original_size=True, use_ema_weights=False,
              stage1_only=False):
    # 设置GPU
    cudnn.benchmark = True
    gpu_id = int(gpu)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available, but a GPU was requested')
    visible_count = torch.cuda.device_count()
    if gpu_id >= visible_count:
        print(f"Warning: requested gpu {gpu_id} but torch sees {visible_count} visible CUDA device(s). Falling back to cuda:0")
        gpu_id = 0
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    
    print(f"Loading images...")
    print(f"  IR:  {ir_path}")
    print(f"  VIS: {vis_path}")
    if text_query is None:
        raise ValueError("text_query must be provided")
    print(f"  Query: {text_query}")
    referring_text = _extract_referring_phrase_after_of(text_query)
    if referring_text != text_query:
        print(f"  Referring: {referring_text}")
    
    # 预处理图像
    img_ir_tensor, img_ir_orig = preprocess_image(ir_path, imsize, is_ir=True)
    img_vis_tensor, img_vis_orig = preprocess_image(vis_path, imsize, is_ir=False)

    orig_h, orig_w = img_vis_orig.shape[:2]
    resized_for_model = False
    padded_for_model = False
    pad_h = 0
    pad_w = 0
    if not use_original_size:
        img_ir_tensor = torch.nn.functional.interpolate(img_ir_tensor, size=(imsize, imsize), mode='bilinear', align_corners=False)
        img_vis_tensor = torch.nn.functional.interpolate(img_vis_tensor, size=(imsize, imsize), mode='bilinear', align_corners=False)
        resized_for_model = True
    else:
        pad_h = (16 - (orig_h % 16)) % 16
        pad_w = (16 - (orig_w % 16)) % 16
        if pad_h != 0 or pad_w != 0:
            img_ir_tensor = torch.nn.functional.pad(img_ir_tensor, (0, pad_w, 0, pad_h), mode='replicate')
            img_vis_tensor = torch.nn.functional.pad(img_vis_tensor, (0, pad_w, 0, pad_h), mode='replicate')
            resized_for_model = True
            padded_for_model = True
    
    # 移动到GPU
    img_ir_tensor = img_ir_tensor.to(device)
    img_vis_tensor = img_vis_tensor.to(device)
    
    model_stage1 = _load_crif_model(
        device, clip_model, tunelang, checkpoint_stage1,
        input_size=imsize,
    )
    model_stage2 = None
    if checkpoint_stage2 and not stage1_only:
        model_stage2 = _load_crif_model(
            device, clip_model, tunelang, checkpoint_stage2,
            input_size=imsize,
        )
        model_stage2.ctrl_mask_thresh = float(seg_thresh)
    else:
        if checkpoint_stage2 is None or str(checkpoint_stage2).strip() == "":
            stage1_only = True
        if stage1_only:
            print("[Stage1-only] Skipping Stage2 model loading.")
        elif not checkpoint_stage2:
            print("[Stage1-only] No Stage2 checkpoint provided; running Stage1 only.")

    text_query_lower = referring_text.lower()
    word_id = clip.tokenize(text_query_lower, 17, truncate=True)
    word_mask = ~(word_id == 0)
    word_id = word_id.to(device)
    word_mask = word_mask.to(device)

    with torch.no_grad():
        model_stage1.training_stage = 1
        mask_out_stage1, fused_stage1 = model_stage1(img_ir_tensor, img_vis_tensor, word_id, word_mask, [referring_text])
        mask_out_stage1 = mask_out_stage1.sigmoid()

        fused_stage1_textfree = _run_text_free_fusion(model_stage1, img_ir_tensor, img_vis_tensor)

        mask_out_stage2 = None
        fused_stage2 = None
        fused_global_stage2 = None
        if model_stage2 is not None:
            model_stage2.training_stage = 1
            _mask_out_global_stage2, fused_global_stage2 = model_stage2(
                img_ir_tensor, img_vis_tensor, word_id, word_mask, [referring_text]
            )
            model_stage2.training_stage = 2
            mask_out_stage2, fused_stage2 = model_stage2(
                img_ir_tensor, img_vis_tensor, word_id, word_mask, [referring_text]
            )
            mask_out_stage2 = mask_out_stage2.sigmoid()

    if resized_for_model:
        if padded_for_model:
            fused_stage1 = fused_stage1[..., :orig_h, :orig_w]
            fused_stage1_textfree = fused_stage1_textfree[..., :orig_h, :orig_w]
            mask_out_stage1 = mask_out_stage1[..., :orig_h, :orig_w]
            if mask_out_stage2 is not None:
                mask_out_stage2 = mask_out_stage2[..., :orig_h, :orig_w]
            if fused_global_stage2 is not None:
                fused_global_stage2 = fused_global_stage2[..., :orig_h, :orig_w]
        else:
            fused_stage1 = torch.nn.functional.interpolate(fused_stage1, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            fused_stage1_textfree = torch.nn.functional.interpolate(fused_stage1_textfree, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            mask_out_stage1 = torch.nn.functional.interpolate(mask_out_stage1, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            if mask_out_stage2 is not None:
                mask_out_stage2 = torch.nn.functional.interpolate(mask_out_stage2, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            if fused_global_stage2 is not None:
                fused_global_stage2 = torch.nn.functional.interpolate(fused_global_stage2, size=(orig_h, orig_w), mode='bilinear', align_corners=False)

    mask_stage1_np = mask_out_stage1[0].data.cpu().numpy().transpose(1, 2, 0)
    if mask_stage1_np.ndim == 3 and mask_stage1_np.shape[2] == 1:
        mask_stage1_np = mask_stage1_np.squeeze(-1)

    mask_stage2_np = None
    if mask_out_stage2 is not None:
        mask_stage2_np = mask_out_stage2[0].data.cpu().numpy().transpose(1, 2, 0)
        if mask_stage2_np.ndim == 3 and mask_stage2_np.shape[2] == 1:
            mask_stage2_np = mask_stage2_np.squeeze(-1)

    if resized_for_model and fused_stage2 is not None:
        if padded_for_model:
            fused_stage2 = fused_stage2[..., :orig_h, :orig_w]
        else:
            fused_stage2 = torch.nn.functional.interpolate(fused_stage2, size=(orig_h, orig_w), mode='bilinear', align_corners=False)

    fused_stage1_np = fused_stage1[0].data.cpu().numpy().transpose(1, 2, 0)
    fused_stage1_np = np.clip(fused_stage1_np * 255, 0, 255).astype(np.uint8)
    fused_stage1_np_bgr = cv2.cvtColor(fused_stage1_np, cv2.COLOR_RGB2BGR)

    fused_stage1_textfree_np = fused_stage1_textfree[0].data.cpu().numpy().transpose(1, 2, 0)
    fused_stage1_textfree_np = np.clip(fused_stage1_textfree_np * 255, 0, 255).astype(np.uint8)
    fused_stage1_textfree_np_bgr = cv2.cvtColor(fused_stage1_textfree_np, cv2.COLOR_RGB2BGR)

    fused_stage2_np_bgr = None
    if fused_stage2 is not None:
        fused_stage2_np = fused_stage2[0].data.cpu().numpy().transpose(1, 2, 0)
        fused_stage2_np = np.clip(fused_stage2_np * 255, 0, 255).astype(np.uint8)
        fused_stage2_np_bgr = cv2.cvtColor(fused_stage2_np, cv2.COLOR_RGB2BGR)

    mask_stage2_save = None
    if mask_stage2_np is not None:
        mask_stage2_save = (mask_stage2_np * 255).astype(np.uint8)
    
    src_base_name = os.path.splitext(os.path.basename(ir_path))[0]

    output_path_str = str(output_path or '')
    output_path_is_dir = (
        (output_path_str.endswith(os.sep) or output_path_str.endswith('/'))
        or (os.path.isdir(output_path_str))
        or (os.path.splitext(os.path.basename(output_path_str))[1] == '')
    )
    output_dir = (output_path_str.rstrip('/').rstrip(os.sep) or '.') if output_path_is_dir else (os.path.dirname(output_path_str) or '.')
    os.makedirs(output_dir, exist_ok=True)

    base_name = src_base_name

    stage2_available = (mask_stage2_save is not None and fused_stage2_np_bgr is not None)

    stage1_fused_path = os.path.join(output_dir, f'{base_name}_stage1_fused.png')
    stage1_mask_path = os.path.join(output_dir, f'{base_name}_stage1_mask.png')
    stage1_textfree_fused_path = os.path.join(output_dir, f'{base_name}_stage1_textfree_fused.png')
    stage2_fused_path = os.path.join(output_dir, f'{base_name}_stage2_fused.png')
    cv2.imwrite(stage1_fused_path, fused_stage1_np_bgr)
    cv2.imwrite(stage1_mask_path, (mask_stage1_np * 255).astype(np.uint8))
    cv2.imwrite(stage1_textfree_fused_path, fused_stage1_textfree_np_bgr)
    if stage2_available:
        cv2.imwrite(stage2_fused_path, fused_stage2_np_bgr)

    print("Individual outputs saved:")
    print(f"  - {os.path.basename(stage1_fused_path)}")
    print(f"  - {os.path.basename(stage1_mask_path)}")
    print(f"  - {os.path.basename(stage1_textfree_fused_path)}")
    if stage2_available:
        print(f"  - {os.path.basename(stage2_fused_path)}")
    else:
        print("  - Stage2 outputs skipped (no Stage2 checkpoint or stage1_only mode)")

    fused_stage2_np = fused_stage2_np_bgr if stage2_available else None
    return mask_stage1_np, mask_stage2_np, fused_stage1_np, fused_stage1_textfree_np, fused_stage2_np


if __name__ == "__main__":
    # Demo:
    #   python inference_single.py --ir <ir.png> --vis <vis.png> --text "Please enhance the infrared signature of the person on the far left"
    #   python inference_single.py --ir <ir.png> --vis <vis.png> --text "Please restore the visible details of the person on the far left"
    
    parser = argparse.ArgumentParser(description='CRIF-Net single image inference')
    parser.add_argument('--ir', type=str, required=True, default='/data/ImageFusion/FMB/ir/00043.png', help='Infrared image path')
    parser.add_argument('--vis', type=str, required=True, default='/data/ImageFusion/FMB/vi/00043.png', help='Visible image path')
    parser.add_argument('--text', type=str, required=True, help='Text query, e.g. "the person on the far left"')
    parser.add_argument('--checkpoint_stage1', default='./pretrained_weights/stage1/stage1_best_model_best.pth.tar', type=str, help='Stage1 checkpoint path')
    parser.add_argument('--checkpoint_stage2_ir', type=str, default='./pretrained_weights/stage2_ir/stage2_ir_best_loss_model_best.pth.tar', help='Stage2 IR checkpoint path (required)')
    parser.add_argument('--checkpoint_stage2_vis', type=str, default='./pretrained_weights/stage2_vis/stage2_vis_best_loss_model_best.pth.tar', help='Stage2 VIS checkpoint path (required)')
    parser.add_argument('--text_mode', default='auto', type=str, choices=['auto', 'ir', 'vis'],
                        help='Which Stage2 model to use: auto (infer ir/vis from the query text), ir, or vis')
    parser.add_argument('--output', type=str, default='./output_demo/inference_result.png')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--imsize', type=int, default=480)
    parser.add_argument('--clip_model', type=str, default='RN50')
    parser.add_argument('--seg_thresh', type=float, default=0.35)
    parser.add_argument('--tunelang', action='store_true', default=False)
    parser.add_argument('--use_original_size', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--stage1_only', action='store_true', default=False, help='Only run Stage1 model during inference (skip Stage2)')
    args = parser.parse_args()

    selected_mode = args.text_mode
    if selected_mode == 'auto':
        selected_mode = _infer_text_bias_mode(args.text)
    checkpoint_stage2_selected = args.checkpoint_stage2_ir if selected_mode == 'ir' else args.checkpoint_stage2_vis

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    inference(
        ir_path=args.ir,
        vis_path=args.vis,
        text_query=args.text,
        checkpoint_stage1=args.checkpoint_stage1,
        checkpoint_stage2=checkpoint_stage2_selected,
        output_path=args.output,
        imsize=args.imsize,
        gpu=args.gpu,
        clip_model=args.clip_model,
        seg_thresh=args.seg_thresh,
        tunelang=args.tunelang,
        use_original_size=args.use_original_size,
        stage1_only=args.stage1_only,
    )
