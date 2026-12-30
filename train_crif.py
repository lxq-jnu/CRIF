import os
import sys
import copy
import argparse
import random
import datetime
import math
import matplotlib as mpl
mpl.use('Agg')

import numpy as np
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import cv2
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.transforms import Compose, ToTensor, Normalize

from torch.cuda.amp import autocast, GradScaler

from model.crif_model import CRIF_Net
from engine.engine import train_epoch, evaluate_epoch

from dataset.data_loader import MMRIS_Dataset
from utils.fusion_losses import GlobalFusionLoss, RegionalWeightedFusionLoss, RegionalVISFusionLoss
from utils.checkpoint import save_checkpoint, load_pretrain, load_resume
from utils.logger import setup_logger

def simple_collate_fn(batch):
    """
    简化的collate函数 - 使用zip和torch.stack
    
    - 训练模式 (7个值): (img_ir, img_vis, word_id, word_mask, bbox, seg_map, phrase)
    - 验证/测试模式 (13个值): (img_ir, img_vis, word_id, word_mask, bbox, seg_map, ratio, dw, dh,
       im_id, phrase, draw_img_ir, draw_img_vis)
    """
    if len(batch) == 0:
        raise ValueError("Empty batch received")
    
    sample_len = len(batch[0])
    
    if sample_len == 7:  # 训练数据
        imgs_ir, imgs_vis, word_ids, word_masks, bboxes, seg_maps, phrases = zip(*batch)
        return (torch.stack(imgs_ir), torch.stack(imgs_vis), 
                torch.stack(word_ids), torch.stack(word_masks),
                torch.stack(bboxes), torch.stack(seg_maps), list(phrases))
    
    elif sample_len == 13:  # 验证数据
        batch_data = list(zip(*batch))
        # Tensor字段索引: [0-8] = imgs_ir, imgs_vis, word_id, word_mask, bbox, seg_map, ratio, dw, dh
        # 这些字段都是固定尺寸，可以stack
        tensor_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        for i in tensor_indices:
            batch_data[i] = torch.stack(batch_data[i])
        # 非tensor字段: [9,10,11,12] = im_id, phrase, draw_img_ir, draw_img_vis 保持为list
        # draw_img_ir/vis 是原始尺寸，各样本不同，不能stack
        return tuple(batch_data)
    
    else:
        raise ValueError(f"Unexpected sample length {sample_len}")


class WarmupCosineScheduler:
    """
    Epoch-based scheduler with optional warmup and cosine annealing.
    Warmup: linear ramp from start_factor * base_lr to base_lr over warmup_epochs.
    Cosine: standard cosine decay from base_lr to eta_min over the remaining epochs.
    """
    def __init__(self, optimizer, total_epochs, warmup_epochs=0, start_factor=0.1, eta_min=1e-6):
        self.optimizer = optimizer
        self.total_epochs = max(1, total_epochs)
        self.warmup_epochs = max(0, warmup_epochs)
        self.start_factor = max(0.0, min(1.0, start_factor))
        self.eta_min = eta_min
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.epoch = 0
        self._set_lrs(self.epoch)

    def _lr_for_epoch(self, base_lr, epoch):
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            start_lr = base_lr * self.start_factor
            progress = epoch / max(1, self.warmup_epochs)
            return start_lr + (base_lr - start_lr) * progress
        cosine_total = max(1, self.total_epochs - self.warmup_epochs)
        cosine_epoch = min(epoch - self.warmup_epochs, cosine_total)
        if cosine_total == 0:
            return self.eta_min + 0.5 * (base_lr - self.eta_min)
        cosine_progress = cosine_epoch / cosine_total
        return self.eta_min + 0.5 * (base_lr - self.eta_min) * (1 + math.cos(math.pi * cosine_progress))

    def _set_lrs(self, epoch):
        for base_lr, param_group in zip(self.base_lrs, self.optimizer.param_groups):
            param_group['lr'] = self._lr_for_epoch(base_lr, epoch)

    def step(self):
        self.epoch += 1
        self._set_lrs(self.epoch)

    def step_to(self, epoch):
        self.epoch = epoch
        self._set_lrs(self.epoch)

    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {}
        self.backup = None
        self._init_shadow(model)

    def _init_shadow(self, model):
        state = model.state_dict()
        for k, v in state.items():
            self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model):
        state = model.state_dict()
        for k, v in state.items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
                continue
            if torch.is_floating_point(v):
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=(1.0 - self.decay))
            else:
                self.shadow[k].copy_(v.detach())

    def store(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=False)

    def restore(self, model):
        if self.backup is not None:
            model.load_state_dict(self.backup, strict=False)
        self.backup = None


class StratifiedSizeBatchSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, batch_size, small_thr=0.02, large_thr=0.15, drop_last=True, seed=0):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.small_thr = float(small_thr)
        self.large_thr = float(large_thr)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self._buckets = self._build_buckets()

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _build_buckets(self):
        anns = getattr(self.dataset, 'annotations', None)
        data_root = getattr(self.dataset, 'data_root', None)
        if anns is None or data_root is None:
            raise ValueError("Dataset must expose 'annotations' and 'data_root' for stratified sampling")

        buckets = {'small': [], 'medium': [], 'large': []}
        for idx, ann in enumerate(anns):
            mask_rel = ann.get('mask_path', None)
            if mask_rel is None:
                buckets['medium'].append(idx)
                continue
            mask_path = os.path.join(data_root, mask_rel)
            m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if m is None:
                buckets['medium'].append(idx)
                continue
            h, w = m.shape[:2]
            if h <= 0 or w <= 0:
                buckets['medium'].append(idx)
                continue
            area = float((m > 0).sum()) / float(h * w)
            if area < self.small_thr:
                buckets['small'].append(idx)
            elif area >= self.large_thr:
                buckets['large'].append(idx)
            else:
                buckets['medium'].append(idx)
        return buckets

    def __len__(self):
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        small = list(self._buckets['small'])
        medium = list(self._buckets['medium'])
        large = list(self._buckets['large'])
        rng.shuffle(small)
        rng.shuffle(medium)
        rng.shuffle(large)

        avail = [(name, lst) for name, lst in [('small', small), ('medium', medium), ('large', large)] if len(lst) > 0]
        if len(avail) == 0:
            return iter([])

        per_bucket = self.batch_size // len(avail)
        counts = {name: per_bucket for name, _ in avail}
        remainder = self.batch_size - per_bucket * len(avail)
        for i in range(remainder):
            counts[avail[i % len(avail)][0]] += 1

        ptr = {name: 0 for name, _ in avail}
        total_batches = len(self)
        for _ in range(total_batches):
            batch = []
            for name, lst in avail:
                need = counts[name]
                for _k in range(need):
                    if ptr[name] >= len(lst):
                        rng.shuffle(lst)
                        ptr[name] = 0
                    batch.append(lst[ptr[name]])
                    ptr[name] += 1
            rng.shuffle(batch)
            yield batch

def get_args():
    parser = argparse.ArgumentParser(description='CRIF-Net Training')
    parser.add_argument('--gpu', default='0', help='gpu id')
    parser.add_argument('--ngpu', default=1, type=int, help='gpu num')
    parser.add_argument('--workers', default=4, type=int, help='num workers for data loading')
    parser.add_argument('--seed', default=0, type=int, help='random seed')

    parser.add_argument('--clip_model', default='RN50', type=str, help='clip model backbone name (e.g., RN50, RN101)')
    parser.add_argument('--do', default=512, type=int, help='feature dimension (visual/text dim, default: 512)')
    parser.add_argument('--dropout', default=0.15, type=float, help='dropout rate used in CRIF-Net modules')
    parser.add_argument('--nb_epoch', default=3, type=int, help='training epoch')
    parser.add_argument('--lr', default=2e-4, type=float, help='learning rate for head parameters')
    parser.add_argument('--lr_fusion', default=None, type=float,
                        help='learning rate for fusion head parameters (default: same as --lr)')
    parser.add_argument('--lr_seg', default=None, type=float,
                        help='learning rate for segmentation head parameters (default: same as --lr)')
    parser.add_argument('--vis_backbone_lr', default=1e-5, type=float,
                        help='learning rate for visual backbones (IR/VIS encoders)')
    parser.add_argument('--text_backbone_lr', default=1e-6, type=float,
                        help='learning rate for text encoder backbone (CLIP text encoder)')
    parser.add_argument('--warmup_epochs', default=0, type=int,
                        help='number of warmup epochs (linear increase to base LR)')
    parser.add_argument('--warmup_start_factor', default=0.1, type=float,
                        help='start factor for warmup (base_lr * factor)')
    parser.add_argument('--eta_min', default=1e-5, type=float,
                        help='minimum learning rate for cosine annealing (applied per param group)')
    parser.add_argument('--warmup_iters', default=1000, type=int, help='(deprecated) kept for backward compatibility')
    parser.add_argument('--power', default=0.5, type=float, help='lr poly power (降低以减缓后期衰减)')
    parser.add_argument('--batch_size', default=16, type=int, help='batch size')
    parser.add_argument('--size', default=416, type=int, help='image size')
    
    # Data paths
    parser.add_argument('--data_root', type=str, default=os.environ.get('MM_RIS_ROOT', './data'),
                        help='path to MM-RIS dataset root (default: ./data; can also be set with MM_RIS_ROOT)')
    parser.add_argument('--train_json', type=str, default=None,
                        help='path to train index json (default: <data_root>/train_index.json, '
                             'generated by utils/convert_parquet_to_png.py)')
    parser.add_argument('--val_json', type=str, default=None,
                        help='path to val index json (default: <data_root>/val_index.json, '
                             'generated by utils/convert_parquet_to_png.py)')
    
    parser.add_argument('--w_seg', default=10.0, type=float, help='weight of segmentation loss')
    parser.add_argument('--w_fusion', default=1.0, type=float, help='weight of fusion loss')
    parser.add_argument('--w_fusion_ir', default=None, type=float,
                        help='mixture weight of RegionalWeightedFusionLoss (IR ROI objective) inside Stage2 fusion loss. '
                             'If not set, defaults to 1.0')
    parser.add_argument('--w_fusion_vis', default=None, type=float,
                        help='mixture weight of RegionalVISFusionLoss (VIS ROI objective) inside Stage2 fusion loss. '
                             'If not set, defaults to 0.0')
    parser.add_argument('--grad_scaler_init_scale', default=8192.0, type=float,
                        help='initial scale for GradScaler to prevent early NaN/Inf gradients')
    
    parser.add_argument('--tunelang', dest='tunelang', action='store_true', default=False,
                        help='finetune language encoder (default: frozen)')
    parser.add_argument('--time', default=20, type=int,
                        help='maximum time steps (lang length) per batch')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='path to log directory')

    parser.add_argument('--resume', default='', type=str, metavar='PATH',
                        help='path to latest checkpoint (default: none)')
    parser.add_argument('--pretrain', default='', type=str, metavar='PATH',
                        help='pretrain support load state_dict that are not identical')
    parser.add_argument('--print_freq', '-p', default=100, type=int,
                        metavar='N', help='print frequency (default: 100)')
    parser.add_argument('--savename', default='default', type=str, help='Name head for saved model')
    parser.add_argument('--save_dir', default='', type=str, help='directory to save checkpoints (default: stage-specific)')

    parser.add_argument('--stratified_size_sampler', action='store_true', default=False,
                        help='use stratified batch sampler by mask area (small/medium/large)')
    parser.add_argument('--size_bucket_small', default=0.02, type=float,
                        help='mask area ratio threshold for small bucket')
    parser.add_argument('--size_bucket_large', default=0.15, type=float,
                        help='mask area ratio threshold for large bucket')

    parser.add_argument('--grad_clip_max_norm', default=0.0, type=float,
                        help='if >0, apply global gradient clipping (norm) after AMP unscale')

    parser.add_argument('--ema_decay', default=0.0, type=float,
                        help='EMA decay for model weights (0 disables EMA)')
    parser.add_argument('--ema_eval', action='store_true', default=False,
                        help='evaluate using EMA weights when ema_decay > 0')
    
    parser.add_argument('--seg_thresh', default=0.35, type=float, help='seg score above this value means foreground')
    parser.add_argument('--seg_thresh_sweep', default='', type=str,
                        help='comma-separated thresholds for IoU sweep in validation, e.g. "0.3,0.35,0.4,0.45,0.5"')
    parser.add_argument('--best_loss', default=float('Inf'), type=float, help='the best loss')
    
    # Gradient monitoring
    parser.add_argument('--grad_vanish_ratio', default=0.8, type=float,
                        help='Warn when the near-zero gradient ratio reaches this threshold')
    parser.add_argument('--grad_vanish_patience', default=3, type=int,
                        help='Consecutive checks over threshold before logging an error')
    
    # Two-stage training strategy
    parser.add_argument('--training_stage', default=1, type=int, choices=[1, 2], 
                        help='Training stage: 1=joint fusion+segmentation, 2=controllable fusion training')
    parser.add_argument('--stage1_checkpoint', default='', type=str, help='stage 1 checkpoint path for stage 2')
    parser.add_argument('--stage2_checkpoint', default='', type=str, help='stage 2 checkpoint path for stage 3')

    parser.add_argument('--stage2_train_ctrl', action='store_true', default=True)
    parser.add_argument('--no_stage2_train_ctrl', dest='stage2_train_ctrl', action='store_false')
    parser.add_argument('--stage2_train_fusion', action='store_true', default=False)
    parser.add_argument('--stage2_train_backbone', action='store_true', default=False)
    parser.add_argument('--stage2_train_text', action='store_true', default=False)
    parser.add_argument('--stage2_freeze_seg', action='store_true', default=True)
    parser.add_argument('--no_stage2_freeze_seg', dest='stage2_freeze_seg', action='store_false')

    global args, writer, logger
    defaults = parser.parse_args([])
    args = parser.parse_args()
    
    # 仅打印用户显式设置的参数（与默认值不同）
    default_dict = vars(defaults)
    args_dict = vars(args)
    user_overrides = {k: v for k, v in args_dict.items() if default_dict.get(k) != v}
    args.user_overrides = user_overrides  # 保存供后续使用

    # Backward-compatible fusion weights.
    # - w_fusion remains the global scaling for fusion losses.
    # - w_fusion_ir/w_fusion_vis are mixture weights used inside Stage2 fusion objective.
    if getattr(args, 'w_fusion_ir', None) is None:
        args.w_fusion_ir = 1.0
    if getattr(args, 'w_fusion_vis', None) is None:
        args.w_fusion_vis = 0.0

    # Backward-compatible head learning rates
    if getattr(args, 'lr_fusion', None) is None:
        args.lr_fusion = float(args.lr)
    if getattr(args, 'lr_seg', None) is None:
        args.lr_seg = float(args.lr)

    args.date = datetime.datetime.now().strftime('%Y%m%d')
    if args.savename=='default':
        args.savename = 'batch%d_%s'%(args.batch_size, args.date)
    os.makedirs(args.log_dir, exist_ok=True)
    #args.lr = round(args.lr * (args.batch_size * args.ngpu / 16), 6)
    print('----------------------------------------------------------------------')
    print(sys.argv[0])
    if user_overrides:
        print("User-specified arguments:", user_overrides)
    else:
        print("User-specified arguments: <none> (using defaults)")
    print('----------------------------------------------------------------------')

    return args

def main(args):
    if torch.cuda.is_available():
        print(f"Running training on single GPU: {args.gpu}")
        run(args)
    else:
        print("Please use GPU for training")

def run(args):
    # Set GPU device
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    torch.cuda.set_device(0)

    if not getattr(args, 'save_dir', ''):
        if getattr(args, 'training_stage', 1) == 2:
            args.save_dir = './saved_models_stage2'
        else:
            args.save_dir = './saved_models'
    os.makedirs(args.save_dir, exist_ok=True)

    ## fix seed
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed+1)
    torch.manual_seed(args.seed+2)
    torch.cuda.manual_seed_all(args.seed+3)

    ## save logs
    logger = setup_logger(output=os.path.join(args.log_dir, args.savename), 
                          distributed_rank=0, color=False, name="crif-net")
    
    logger.info(str(sys.argv))
    overrides = getattr(args, 'user_overrides', {})
    logger.info(f"User overrides: {overrides if overrides else '<none>'}")
    
    # Resolve index JSON paths: accept an explicit path, otherwise fall back to
    # <data_root>/{split}_index.json as written by utils/convert_parquet_to_png.py.
    if not args.train_json:
        args.train_json = os.path.join(args.data_root, 'train_index.json')
    if not args.val_json:
        args.val_json = os.path.join(args.data_root, 'val_index.json')

    # Create datasets
    train_dataset = MMRIS_Dataset(
        json_path=args.train_json,
        data_root=args.data_root,
        imsize=args.size,
        transform=None,  # 不使用transform，直接在dataset内部归一化
        augment=True,  # 启用数据增强以缓解过拟合
        max_query_len=args.time,
        test_mode=False  # 训练模式：返回6个值
    )
    
    # Validation with fixed size input (like training) but resize to original for evaluation
    val_batch_size = args.batch_size  # Use same batch size as training for efficiency
    val_dataset = MMRIS_Dataset(
        json_path=args.val_json,
        data_root=args.data_root,
        imsize=args.size,
        transform=None,  # 不使用transform，直接在dataset内部归一化
        augment=False,  # 不使用数据增强
        max_query_len=args.time,
        test_mode=True,   # 验证阶段使用测试模式，返回13个值（含ratio/dw/dh用于恢复原始尺寸）
        use_original_size=False  # 使用固定尺寸输入，后续恢复到原始尺寸评估
    )
    
    # Report filtered samples due to invalid masks
    def log_filter_stats(name, dataset_obj):
        stats = getattr(dataset_obj, 'filter_stats', None)
        if stats:
            print(f"[{name}] Mask filtering -> total: {stats['total']}, kept: {stats['kept']}, "
                  f"missing: {stats['missing_mask']}, empty: {stats['empty_mask']}")
            logger.info(f"[{name}] Mask filtering -> total: {stats['total']}, kept: {stats['kept']}, "
                        f"missing: {stats['missing_mask']}, empty: {stats['empty_mask']}")
    
    log_filter_stats("Train", train_dataset)
    log_filter_stats("Val", val_dataset)
    
    print(f"Train dataset size: {len(train_dataset)}, Val dataset size: {len(val_dataset)}")
    
    # DataLoader with multi-process workers and simplified collate function
    if args.stratified_size_sampler:
        batch_sampler = StratifiedSizeBatchSampler(
            train_dataset,
            batch_size=args.batch_size,
            small_thr=args.size_bucket_small,
            large_thr=args.size_bucket_large,
            drop_last=True,
            seed=args.seed
        )
        train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler,
                                  pin_memory=True, num_workers=args.workers,
                                  collate_fn=simple_collate_fn)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                  pin_memory=True, drop_last=True, num_workers=args.workers,
                                  collate_fn=simple_collate_fn)
    
    val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False,
                            pin_memory=True, drop_last=False, num_workers=args.workers,
                            collate_fn=simple_collate_fn) if len(val_dataset) > 0 else None

    ## Model - CRIF-Net
    model = CRIF_Net(
        clip_model=args.clip_model, 
        tunelang=args.tunelang, 
        do=args.do, 
        leaky=True, 
        length=args.time, 
        dropout=args.dropout,
        input_size=args.size
    )
    model = model.cuda()
    
    # No DDP wrapper for single GPU
    model_without_ddp = model

    # Initialize LazyLinear layers with dummy forward pass
    print("Initializing model parameters...")
    model_without_ddp.eval()
    with torch.no_grad():
        # Create dummy inputs matching the expected dimensions
        dummy_ir = torch.randn(1, 1, args.size, args.size).cuda()
        dummy_vis = torch.randn(1, 3, args.size, args.size).cuda()
        dummy_word_id = torch.randint(0, 1000, (1, args.time)).cuda()
        dummy_word_mask = torch.ones(1, args.time).cuda()
        dummy_phrase_texts = ["a person in the image"]  # 添加虚拟文本避免警告
        
        # Forward pass to initialize LazyLinear
        _ = model_without_ddp(dummy_ir, dummy_vis, dummy_word_id, dummy_word_mask, dummy_phrase_texts)
    model_without_ddp.train()
    print("✓ Model initialized successfully")

    args.start_epoch = 0
    
    # ========== Two-Stage Training Strategy ==========
    print("\n" + "="*80)
    print(f"TWO-STAGE TRAINING: Stage {args.training_stage}")
    print("="*80)
    
    # 将training_stage写入模型，供forward判定融合策略
    model_without_ddp.training_stage = args.training_stage
    model_without_ddp.ctrl_mask_thresh = float(getattr(args, 'seg_thresh', 0.35))
    logger.info(f"Checkpoint save_dir: {args.save_dir}")
    
    # Load checkpoint based on stage
    if args.training_stage == 1:
        # Stage 1: Joint training of fusion + segmentation
        if args.pretrain and os.path.isfile(args.pretrain):
            model = load_pretrain(model, args, logger, 0)
            model = model.cuda()
        print("[Stage 1] Joint Training: Fusion + Segmentation")
        print(f"  - Epochs: {args.nb_epoch}")
        print("  - Objective: Learn global fusion + accurate segmentation")
        print("  - Loss: GlobalFusionLoss + SegmentationLoss")
        print("  - Training: ALL modules (encoders, fusion branch, segmentation branch)")
        print("  - Text encoder policy:", "TRAINABLE (finetuning enabled)" if args.tunelang else "FROZEN (pretrained)")
        
    elif args.training_stage == 2:
        # Stage 2: Controllable fusion training - load stage1 checkpoint
        if args.resume and os.path.isfile(args.resume):
            print(f"[Stage 2] Loading Stage 1 checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location='cpu')
            state_dict = checkpoint['state_dict']
            drop_prefixes = (
                'fpn_ir.text_modulators.',
                'fpn_vis.text_modulators.',
            )
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith(drop_prefixes)}
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            if missing_keys:
                logger.info(f"[Stage 2] Missing keys when loading Stage 1 checkpoint (expected with new modules): {len(missing_keys)}")
            if unexpected_keys:
                logger.info(f"[Stage 2] Unexpected keys when loading Stage 1 checkpoint: {len(unexpected_keys)}")
            model = model.cuda()
            if hasattr(model_without_ddp, 'sync_ctrl_from_global'):
                model_without_ddp.sync_ctrl_from_global()
            logger.info(f"Loaded Stage 1 checkpoint from {args.resume}")
        else:
            raise ValueError(f"Stage 2 requires --resume with Stage 1 checkpoint, but got: {args.resume}")
        print("[Stage 2] Controllable Fusion Training")
        print(f"  - Epochs: {args.nb_epoch}")
        print("  - Objective: Text-guided regional differentiated fusion")
        print("  - Loss: RegionalWeightedFusionLoss + SegmentationLoss (reduced weight)")
        print("  - Text encoder policy:", "TRAINABLE (finetuning enabled)" if args.tunelang else "FROZEN (pretrained)")
    
    # Apply freezing strategy based on tunelang flag
    for param in model_without_ddp.parameters():
        param.requires_grad = True
    # Text encoder trainability is fully controlled by --tunelang.
    # - tunelang=False: freeze ALL text encoder params (including projection heads)
    # - tunelang=True: unfreeze ALL text encoder params
    for name, param in model_without_ddp.named_parameters():
        if 'text_encoder' in name:
            param.requires_grad = bool(args.tunelang)

    if getattr(args, 'training_stage', 1) == 2:
        fusion_modules = ['fusion_high_ir', 'fusion_high_vis', 'fpn_ir', 'fpn_vis',
                          'lang_gated_fusion', 'simple_decoder', 'fusion_decoder',
                          'fusion_decoder_ctrl', 'fusion_adapter', 'fusion_adapter_ctrl',
                          'ctrl_', 'controllable_gate', 'mask_feature_extractor',
                          'global_fusion', 'global_gate']
        seg_modules = ['fc_2', 'norm1', 'norm2', 'pos_embedding',
                       'mask_decoder', 'lang_tf_enc', 'proj1', 'proj2', 'proj3', 'projout',
                       'crif_decoder', 'crif_proj']
        for _, param in model_without_ddp.named_parameters():
            param.requires_grad = False

        for name, param in model_without_ddp.named_parameters():
            if args.stage2_train_backbone and ('image_encoder_ir' in name or 'image_encoder_vis' in name):
                param.requires_grad = True
            # Keep consistent with --tunelang: only allow stage2 to train text when tunelang=True.
            if bool(args.tunelang) and args.stage2_train_text and ('text_encoder' in name):
                param.requires_grad = True
            if args.stage2_train_fusion and any(mod in name for mod in fusion_modules):
                param.requires_grad = True
            if args.stage2_train_ctrl and (
                name.startswith('ctrl_') or name.startswith('fusion_decoder_ctrl.') or name.startswith('fusion_adapter_ctrl.')
            ):
                param.requires_grad = True
            if (not args.stage2_freeze_seg) and (
                any(mod in name for mod in seg_modules) or name.startswith('encoder.')
            ):
                param.requires_grad = True

        if not bool(args.tunelang) or not args.stage2_train_text:
            for name, param in model_without_ddp.named_parameters():
                if 'text_encoder' in name:
                    param.requires_grad = False

    # Stage-specific logging of parameter settings
    text_trainable_desc = "TRAINABLE (CLIP finetuning enabled)" if args.tunelang else "FROZEN (pretrained)"
    if args.training_stage == 1:
        print("✓ Stage 1 parameter settings:")
        print("  - IR/VIS encoders: TRAINABLE")
        print(f"  - Text encoder: {text_trainable_desc}")
        print("  - Fusion modules (fusion_high, fpn, fusion_branch_processor): TRAINABLE")
        print("  - RIS fusion decoder: TRAINABLE")
        print("  - Segmentation branch (encoder, mask_decoder, lang_tf_enc): TRAINABLE")
        print("  - Fusion uses: fine_attended_tokens → fusion_branch_processor → global fusion")
        
    elif args.training_stage == 2:
        print("✓ Stage 2 parameter settings:")
        print(f"  - Backbones (IR/VIS encoders): {'TRAINABLE' if args.stage2_train_backbone else 'FROZEN'}")
        print(f"  - Text encoder: {'TRAINABLE' if (args.tunelang and args.stage2_train_text) else text_trainable_desc}")
        print(f"  - Fusion branch (stage1 fusion modules): {'TRAINABLE' if args.stage2_train_fusion else 'FROZEN'}")
        print(f"  - Controllable modules (ctrl_* + *_ctrl): {'TRAINABLE' if args.stage2_train_ctrl else 'FROZEN'}")
        print(f"  - Segmentation branch: {'FROZEN' if args.stage2_freeze_seg else 'TRAINABLE'}")

    print("="*80 + "\n")
    
    # Count parameters
    # 使用排他性分组，确保每个参数只属于一个组
    visu_param_ir = []
    visu_param_vis = []
    text_param = []
    fusion_param = []
    seg_param = []
    seg_param_names = set()
    
    # 融合分支模块名（使用更精确的匹配）
    fusion_modules = ['fusion_high_ir', 'fusion_high_vis', 'fpn_ir', 'fpn_vis', 
                      'lang_gated_fusion', 'simple_decoder', 'fusion_decoder',
                      'fusion_decoder_ctrl', 'fusion_adapter', 'fusion_adapter_ctrl',
                      'ctrl_', 'controllable_gate', 'mask_feature_extractor',
                      'global_fusion', 'global_gate']
    
    # 分割分支模块名（注意：使用更精确的名称避免与image_encoder中的encoder混淆）
    seg_modules = ['fc_2', 'norm1', 'norm2', 'pos_embedding', 
                   'mask_decoder', 'lang_tf_enc', 'proj1', 'proj2', 'proj3', 'projout',
                   'crif_neck_ir', 'crif_neck_vis', 'seg_semantic_gate',
                   'crif_decoder', 'crif_proj']
    
    for name, param in model_without_ddp.named_parameters():
        # 优先级：image_encoder > text_encoder > fusion > seg > 其他
        if 'image_encoder_ir' in name:
            visu_param_ir.append(param)
        elif 'image_encoder_vis' in name:
            visu_param_vis.append(param)
        elif 'text_encoder' in name:
            text_param.append(param)
        elif any(mod in name for mod in fusion_modules):
            fusion_param.append(param)
        elif any(mod in name for mod in seg_modules):
            seg_param.append(param)
            seg_param_names.add(name)
        elif name.startswith('encoder.'):
            # 顶层encoder属于分割分支
            seg_param.append(param)
            seg_param_names.add(name)
        else:
            # 其他未分类的参数加入融合分支
            fusion_param.append(param)

    sum_visu = sum([param.nelement() for param in visu_param_ir]) + sum([param.nelement() for param in visu_param_vis])
    sum_text = sum([param.nelement() for param in text_param])
    sum_fusion_branch = sum([param.nelement() for param in fusion_param])
    sum_seg_branch = sum([param.nelement() for param in seg_param])
    
    print('Num of parameters:', sum([param.nelement() for param in model_without_ddp.parameters()]))
    logger.info('Num of parameters:%d'%int(sum([param.nelement() for param in model_without_ddp.parameters()])))
    print('visu (IR+VIS), text, fusion, seg module parameters:', sum_visu, sum_text, sum_fusion_branch, sum_seg_branch)

    ## Joint training: 参数冻结策略已在上方统一设置
    joint_text_msg = "[Joint Training] Training with trainable text encoder" if args.tunelang else "[Joint Training] Training with FROZEN text encoder"
    print(joint_text_msg)
    logger.info(joint_text_msg)
    
    ## Optimizer - different learning rates for fusion and segmentation branches
    # Log trainable parameter counts (in millions)
    trainable_params = [p for p in model_without_ddp.parameters() if p.requires_grad]
    total_trainable_m = sum(p.nelement() for p in trainable_params) / 1e6
    visu_ir_trainable_m = sum(p.nelement() for p in visu_param_ir if p.requires_grad) / 1e6
    visu_vis_trainable_m = sum(p.nelement() for p in visu_param_vis if p.requires_grad) / 1e6
    text_trainable_m = sum(p.nelement() for p in text_param if p.requires_grad) / 1e6
    fusion_trainable_m = sum(p.nelement() for p in fusion_param if p.requires_grad) / 1e6
    seg_trainable_m = sum(p.nelement() for p in seg_param if p.requires_grad) / 1e6

    msg_trainable = (
        f"[Joint Training] Trainable params: "
        f"Total={total_trainable_m:.2f}M | "
        f"IR={visu_ir_trainable_m:.2f}M, VIS={visu_vis_trainable_m:.2f}M, "
        f"TEXT={text_trainable_m:.2f}M, FUSION={fusion_trainable_m:.2f}M, SEG={seg_trainable_m:.2f}M"
    )
    print(msg_trainable)
    logger.info(msg_trainable)

    # 记录分割分支参数名称，供engine执行差异化梯度裁剪
    # 保存分割分支参数名称，确保为纯字符串以便 engine 侧安全匹配
    args.seg_param_names = [str(name) for name in seg_param_names]

    # Joint training optimizer - 差异化学习率
    # Backbone (Visual/Text) 使用较小LR防止灾难性遗忘，Heads (Fusion/Seg) 使用正常LR
    vis_backbone_lr = float(getattr(args, 'vis_backbone_lr', 1e-5))
    text_backbone_lr = float(getattr(args, 'text_backbone_lr', 1e-6))
    lr_fusion = float(getattr(args, 'lr_fusion', args.lr))
    lr_seg = float(getattr(args, 'lr_seg', args.lr))
    print(
        f"[Optimizer] Strategy: FusionHead LR={lr_fusion:.2e}, SegHead LR={lr_seg:.2e}, "
        f"VisualBackbone LR={vis_backbone_lr:.2e}, TextBackbone LR={text_backbone_lr:.2e}"
    )
    logger.info(
        f"[Optimizer] Strategy: FusionHead LR={lr_fusion:.2e}, SegHead LR={lr_seg:.2e}, "
        f"VisualBackbone LR={vis_backbone_lr:.2e}, TextBackbone LR={text_backbone_lr:.2e}"
    )

    # AdamW + no_decay parameter grouping
    weight_decay = 1e-4
    no_decay_keywords = (
        'bias',
        'bn', 'batchnorm',
        'ln', 'layernorm',
        'norm',
        'pos_embedding', 'positional_embedding',
        'token_embedding', 'embedding'
    )

    def _is_no_decay(name: str, param: torch.nn.Parameter) -> bool:
        lname = name.lower()
        if lname.endswith('bias'):
            return True
        if param.ndim == 1:
            # Common for norm weights and some embedding vectors
            if any(k in lname for k in ('bn', 'batchnorm', 'ln', 'layernorm', 'norm')):
                return True
        if any(k in lname for k in no_decay_keywords):
            # Embeddings / positional embeddings should not be decayed
            if 'embedding' in lname or 'pos' in lname:
                return True
            # Norm handled above; keep this as a safety net
            if any(k in lname for k in ('bn', 'batchnorm', 'ln', 'layernorm', 'norm')):
                return True
        return False

    fusion_ids = {id(p) for p in fusion_param}
    seg_ids = {id(p) for p in seg_param}
    visu_ir_ids = {id(p) for p in visu_param_ir}
    visu_vis_ids = {id(p) for p in visu_param_vis}
    text_ids = {id(p) for p in text_param}

    fusion_decay, fusion_no_decay = [], []
    seg_decay, seg_no_decay = [], []
    visu_ir_decay, visu_ir_no_decay = [], []
    visu_vis_decay, visu_vis_no_decay = [], []
    text_decay, text_no_decay = [], []

    for name, p in model_without_ddp.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in fusion_ids:
            (fusion_no_decay if _is_no_decay(name, p) else fusion_decay).append(p)
        elif pid in seg_ids:
            (seg_no_decay if _is_no_decay(name, p) else seg_decay).append(p)
        elif pid in visu_ir_ids:
            (visu_ir_no_decay if _is_no_decay(name, p) else visu_ir_decay).append(p)
        elif pid in visu_vis_ids:
            (visu_vis_no_decay if _is_no_decay(name, p) else visu_vis_decay).append(p)
        elif pid in text_ids:
            (text_no_decay if _is_no_decay(name, p) else text_decay).append(p)

    optimizer = torch.optim.AdamW(
        [
            # Heads: Fusion & Segmentation -> Base LR
            {'params': fusion_decay, 'lr': lr_fusion, 'weight_decay': weight_decay},
            {'params': fusion_no_decay, 'lr': lr_fusion, 'weight_decay': 0.0},
            {'params': seg_decay, 'lr': lr_seg, 'weight_decay': weight_decay},
            {'params': seg_no_decay, 'lr': lr_seg, 'weight_decay': 0.0},

            # Backbones: IR/VIS Encoders -> visual backbone LR
            {'params': visu_ir_decay, 'lr': vis_backbone_lr, 'weight_decay': weight_decay},
            {'params': visu_ir_no_decay, 'lr': vis_backbone_lr, 'weight_decay': 0.0},
            {'params': visu_vis_decay, 'lr': vis_backbone_lr, 'weight_decay': weight_decay},
            {'params': visu_vis_no_decay, 'lr': vis_backbone_lr, 'weight_decay': 0.0},

            # Backbone: Text Encoder -> text backbone LR
            {'params': text_decay, 'lr': text_backbone_lr, 'weight_decay': weight_decay},
            {'params': text_no_decay, 'lr': text_backbone_lr, 'weight_decay': 0.0},
        ],
        betas=(0.9, 0.999)
    )
    print(f"[Optimizer] AdamW initialized (betas=(0.9,0.999), weight_decay={weight_decay}) with no_decay groups")
    logger.info(f"[Optimizer] AdamW initialized (betas=(0.9,0.999), weight_decay={weight_decay}) with no_decay groups")

    # Scheduler: Warmup + CosineAnnealing (epoch-based)
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        total_epochs=args.nb_epoch,
        warmup_epochs=args.warmup_epochs,
        start_factor=args.warmup_start_factor,
        eta_min=args.eta_min
    )
    if args.warmup_epochs > 0:
        print(f"[Scheduler] WarmupCosine: warmup={args.warmup_epochs} epochs "
              f"(start_factor={args.warmup_start_factor}), then cosine to {args.eta_min:.2e}")
        logger.info(f"[Scheduler] WarmupCosine: warmup={args.warmup_epochs} epochs "
                    f"(start_factor={args.warmup_start_factor}), then cosine to {args.eta_min:.2e}")
    else:
        print(f"[Scheduler] WarmupCosine: no warmup, cosine to {args.eta_min:.2e} over {args.nb_epoch} epochs")
        logger.info(f"[Scheduler] WarmupCosine: no warmup, cosine to {args.eta_min:.2e} over {args.nb_epoch} epochs")
    
    # Disable the iteration-based scheduler.
    args.scheduler = None
    
    # ========== Define losses ==========
    # Initialize fusion losses - Two-stage joint training strategy
    # Stage 1: GlobalFusionLoss + SegmentationLoss (joint training, global fusion)
    # Stage 2: RegionalWeightedFusionLoss + SegmentationLoss (joint training, controllable fusion)
    global_fusion_criterion = GlobalFusionLoss().cuda()
    regional_fusion_criterion = RegionalWeightedFusionLoss().cuda()
    regional_vis_fusion_criterion = RegionalVISFusionLoss().cuda()
    print(f"[Two-Stage Joint Training] Loss strategy:")
    print(f"  - Stage 1: GlobalFusionLoss + SegmentationLoss (global fusion + accurate segmentation)")
    print(f"  - Stage 2: RegionalWeightedFusionLoss + SegmentationLoss (controllable fusion + maintain segmentation)")
    logger.info("[Two-Stage Joint Training] Loss strategy:")
    logger.info("  - Stage 1: GlobalFusionLoss + SegmentationLoss (global fusion + accurate segmentation)")
    logger.info("  - Stage 2: RegionalWeightedFusionLoss + SegmentationLoss (controllable fusion + maintain segmentation)")
    
    # Initialization
    scaler = GradScaler(init_scale=args.grad_scaler_init_scale, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000)  # 降低初始scale避免早期NaN/Inf

    best_loss = args.best_loss
    if args.resume:
        model = load_resume(model, optimizer, args, logger, 0)
        model = model.cuda()
        best_loss = args.best_loss
        print(f"Resumed from checkpoint, best_loss: {best_loss}")

    ema = None
    if getattr(args, 'ema_decay', 0.0) and float(args.ema_decay) > 0.0:
        ema = ModelEMA(model_without_ddp, decay=float(args.ema_decay))
        resume_ema = getattr(args, 'resume_ema_state_dict', None)
        if resume_ema:
            device = next(model_without_ddp.parameters()).device
            skipped = []
            for k, v in resume_ema.items():
                if k in ema.shadow:
                    if hasattr(ema.shadow[k], 'shape') and hasattr(v, 'shape') and ema.shadow[k].shape != v.shape:
                        skipped.append((k, tuple(v.shape), tuple(ema.shadow[k].shape)))
                        continue
                    ema.shadow[k] = v.to(device=device)
            if skipped:
                msg = f"[EMA] Skipped {len(skipped)} mismatched EMA params (showing up to 10): " + \
                      ", ".join([f"{k}: ckpt{cs}->cur{ms}" for k, cs, ms in skipped[:10]])
                print(msg)
                logger.info(msg)
            print("[EMA] Restored EMA state from checkpoint")
            logger.info("[EMA] Restored EMA state from checkpoint")

    # 当从中断点恢复时，推进scheduler到对应的epoch
    if args.start_epoch > 0:
        scheduler.step_to(args.start_epoch)
        current_lrs = [group['lr'] for group in optimizer.param_groups]
        print(f"[Scheduler] Resumed at epoch {args.start_epoch}, lr={current_lrs[0]:.2e}")
        logger.info(f"[Scheduler] Resumed at epoch {args.start_epoch}, lr={current_lrs[0]:.2e}")
    
    best_iou = getattr(args, 'best_iou', 0.0)
    best_iou_epoch = args.start_epoch
    best_iou_state = None
    
    for epoch in range(args.start_epoch, args.nb_epoch):
        bs = getattr(train_loader, 'batch_sampler', None)
        if bs is not None and hasattr(bs, 'set_epoch'):
            bs.set_epoch(epoch)

        # Train for one epoch
        loss, epoch_iou = train_epoch(
            model, optimizer, train_loader, epoch, args,
            global_fusion_criterion, regional_fusion_criterion, regional_vis_fusion_criterion,
            None, logger, scaler, ema=ema,
        )
        
        # Step scheduler at end of epoch
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Epoch {epoch+1}: LR updated to {current_lr:.2e}")

        # Run validation
        if val_loader is not None:
            use_ema_eval = (ema is not None) and bool(getattr(args, 'ema_eval', False))
            if use_ema_eval:
                ema.store(model_without_ddp)
                ema.copy_to(model_without_ddp)

            val_loss, val_iou, val_fusion_loss = evaluate_epoch(
                model, val_loader, epoch, args,
                global_fusion_criterion, regional_fusion_criterion, regional_vis_fusion_criterion,
                logger
            )

            if use_ema_eval:
                ema.restore(model_without_ddp)
        else:
            val_loss, val_iou, val_fusion_loss = 0.0, 0.0, 0.0
        
        # Prepare checkpoint state
        checkpoint_state = {
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_loss': best_loss,
            'best_iou': best_iou,
            'optimizer': optimizer.state_dict(),
            'stage': getattr(args, 'training_stage', None),
            'val_loss': val_loss,
            'val_iou': val_iou,
            'val_fusion_loss': val_fusion_loss,
        }

        if ema is not None:
            checkpoint_state['ema_state_dict'] = {k: v.detach().cpu() for k, v in ema.shadow.items()}
        
        # 1. 每10轮保存一次带epoch编号的权重
        if (epoch + 1) % 10 == 0:
            periodic_filename = f"{args.savename}_epoch{epoch+1:03d}"
            save_checkpoint(checkpoint_state, is_best=False, args=args, filename=periodic_filename)
            print(f"[Periodic Save] Saved checkpoint at epoch {epoch+1}")
            logger.info(f"[Periodic Save] Saved checkpoint at epoch {epoch+1}")
        
        # 2. 保存最优损失权重（以验证集 fusion loss 为准）
        is_best_loss = val_fusion_loss < best_loss
        if is_best_loss:
            best_loss = val_fusion_loss
            checkpoint_state['best_loss'] = best_loss
            save_checkpoint(checkpoint_state, is_best=True, args=args, filename=f"{args.savename}_best_loss")
            print(f"[Best Loss] New best loss {best_loss:.4f} at epoch {epoch+1}")
            logger.info(f"[Best Loss] New best loss {best_loss:.4f} at epoch {epoch+1}")
        else:
            best_loss = min(val_fusion_loss, best_loss)
        
        # 3. 保存最优IoU权重
        is_best_iou = val_iou > best_iou
        if is_best_iou:
            best_iou = val_iou
            best_iou_epoch = epoch
            checkpoint_state['best_iou'] = best_iou
            save_checkpoint(checkpoint_state, is_best=True, args=args, filename=f"{args.savename}_best_iou")
            print(f"[Best IoU] New best IoU {float(best_iou):.4f} at epoch {epoch+1}")
            logger.info(f"[Best IoU] New best IoU {float(best_iou):.4f} at epoch {epoch+1}")
        
        logger.info(
            f'Epoch {epoch+1}: train_loss={loss:.4f}, val_loss={val_loss:.4f}, val_fusion_loss={val_fusion_loss:.4f}, '
            f'train_iou={epoch_iou:.4f}, val_iou={float(val_iou):.4f}, best_iou={float(best_iou):.4f}'
        )
    
    print(f'\n{"="*60}')
    print(f'Training Completed!')
    print(f'Best Loss (val_fusion): {best_loss:.4f}')
    print(f'Best IoU (val): {float(best_iou):.4f} (at epoch {best_iou_epoch+1})')
    print(f'{"="*60}\n')
    logger.info(f'\n{"="*60}')
    logger.info(f'Training Completed!')
    logger.info(f'Best Loss (val_fusion): {best_loss:.4f}')
    logger.info(f'Best IoU (val): {float(best_iou):.4f} (at epoch {best_iou_epoch+1})')
    logger.info(f'{"="*60}\n')

if __name__ == "__main__":
    args = get_args()
    main(args)
