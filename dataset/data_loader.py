# -*- coding: utf-8 -*-

import cv2
import torch
import random
import numpy as np
import os.path as osp
import torch.utils.data as data
import copy

import clip
import torchvision.transforms as transforms
from PIL import Image

cv2.setNumThreads(0)

class MMRIS_Dataset(data.Dataset):
    """
    MM-RIS Dataset for CRIF-Net: Dual-stream IR+VIS image loading
    Loads IR and VIS images from JSON annotations with referring expressions and masks
    """
    def __init__(self, json_path, data_root, imsize=416,
                 transform=None, augment=False, max_query_len=128, test_mode=False, use_original_size=False):
        """
        Args:
            json_path: Path to JSON annotation file (train_index.json or val_index.json)
            data_root: Root directory containing train/val/test folders with ir/vis/mask subfolders
            imsize: Target image size (ignored if use_original_size=True)
            transform: Image transformation pipeline
            augment: Whether to apply data augmentation
            max_query_len: Maximum query length for tokenization
            test_mode: Return 13 items for evaluation or 7 for training.
            use_original_size: If True, use original image size without resizing (test mode only)
        """
        self.data_root = data_root
        self.imsize = imsize
        self.transform = transform
        self.augment = augment
        self.test_mode = test_mode
        self.use_original_size = use_original_size
        self.query_len = max_query_len
        
        # Initialize PyTorch transforms for resizing
        self.resize_transform = transforms.Resize((imsize, imsize))
        self.resize_transform_nearest = transforms.Resize((imsize, imsize), interpolation=transforms.InterpolationMode.NEAREST)
        
        # Load JSON annotations
        import json
        with open(json_path, 'r') as f:
            self.annotations = json.load(f)
        
        print(f'Loaded {len(self.annotations)} annotations from {json_path}')
        self.filter_stats = self._filter_invalid_masks(self.annotations)
        
    def __len__(self):
        return len(self.annotations)
    
    def _filter_invalid_masks(self, annotations):
        """Remove samples whose masks are missing or completely empty"""
        valid_annotations = []
        missing_mask = 0
        empty_mask = 0
        for ann in annotations:
            mask_path = osp.join(self.data_root, ann['mask_path'])
            seg_map = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if seg_map is None:
                missing_mask += 1
                continue
            if not np.any(seg_map > 0):
                empty_mask += 1
                continue
            valid_annotations.append(ann)
        
        removed = missing_mask + empty_mask
        total = len(annotations)
        if removed > 0:
            print(f'[MMRIS_Dataset] Filtered {removed} samples '
                  f'(missing masks: {missing_mask}, empty masks: {empty_mask}) '
                  f'from {total} annotations. Remaining: {len(valid_annotations)}')
        else:
            print(f'[MMRIS_Dataset] All {total} annotations have valid masks.')
        
        self.annotations = valid_annotations
        return {
            'total': total,
            'kept': len(valid_annotations),
            'missing_mask': missing_mask,
            'empty_mask': empty_mask
        }
    
    def pull_item(self, idx):
        """Load IR image, VIS image, mask, and referring expression"""
        ann = self.annotations[idx]
        
        # Construct paths based on JSON structure
        ir_path = osp.join(self.data_root, ann['ir_path'])
        vis_path = osp.join(self.data_root, ann['vis_path'])
        mask_path = osp.join(self.data_root, ann['mask_path'])
        
        # Load IR image (grayscale)
        img_ir = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        if img_ir is None:
            raise FileNotFoundError(f"IR image not found: {ir_path}")
        # Convert to 3-channel for CLIP compatibility
        img_ir = np.stack([img_ir] * 3, axis=-1)
        
        # Load VIS image (RGB)
        img_vis = cv2.imread(vis_path)
        if img_vis is None:
            raise FileNotFoundError(f"VIS image not found: {vis_path}")
        img_vis = cv2.cvtColor(img_vis, cv2.COLOR_BGR2RGB)
        
        # Load mask
        seg_map = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if seg_map is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        
        # Resize mask to match image dimensions if they don't match
        if seg_map.shape[:2] != img_vis.shape[:2]:
            seg_map_pil = Image.fromarray(seg_map)
            resize_transform_match = transforms.Resize((img_vis.shape[0], img_vis.shape[1]), interpolation=transforms.InterpolationMode.NEAREST)
            seg_map = np.array(resize_transform_match(seg_map_pil))
        
        seg_map = seg_map.astype(np.float32) / 255.0  # Normalize to [0, 1]
        
        # Get referring expression
        phrase = ann['question']
        
        # Get bounding box from mask
        mask_binary = (seg_map > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            # Get bounding box from largest contour
            max_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(max_contour)
            bbox = np.array([x, y, x+w, y+h], dtype=int)
        else:
            # Default bbox if mask is empty
            bbox = np.array([0, 0, img_vis.shape[1], img_vis.shape[0]], dtype=int)
        
        return img_ir, img_vis, phrase, bbox, seg_map
    
    def __getitem__(self, idx):
        img_ir, img_vis, phrase, bbox, seg_map = self.pull_item(idx)
        ann = self.annotations[idx]
        phrase = phrase.lower()
        
        # Get original image dimensions
        h, w = img_vis.shape[0], img_vis.shape[1]
        
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                img_ir = cv2.flip(img_ir, 1)
                img_vis = cv2.flip(img_vis, 1)
                seg_map = cv2.flip(seg_map, 1)
                bbox[0], bbox[2] = w - bbox[2] - 1, w - bbox[0] - 1
                phrase = phrase.replace('right', '*&^special^&*').replace('left', 'right').replace('*&^special^&*', 'left')
            
            # 直接resize到目标尺寸（使用PyTorch transforms）
            h_orig, w_orig = img_ir.shape[:2]
            
            # Convert numpy arrays to PIL Images for PyTorch transforms
            img_ir_pil = Image.fromarray(img_ir)
            img_vis_pil = Image.fromarray(img_vis)
            seg_map_pil = Image.fromarray(seg_map)
            
            # Apply PyTorch transforms
            img_ir = np.array(self.resize_transform(img_ir_pil))
            img_vis = np.array(self.resize_transform(img_vis_pil))
            seg_map = np.array(self.resize_transform_nearest(seg_map_pil))
            
            # 计算缩放比例并转换bbox坐标
            ratio_w = self.imsize / w_orig
            ratio_h = self.imsize / h_orig
            bbox[0], bbox[2] = bbox[0] * ratio_w, bbox[2] * ratio_w
            bbox[1], bbox[3] = bbox[1] * ratio_h, bbox[3] * ratio_h
        else:
            # Inference mode
            draw_img_ir = copy.deepcopy(img_ir)
            draw_img_vis = copy.deepcopy(img_vis)
            h_orig, w_orig = img_ir.shape[:2]
            
            if self.use_original_size:
                # Use original image size without resizing
                pass  # img_ir and img_vis remain at original size
            else:
                # Convert numpy arrays to PIL Images for PyTorch transforms
                img_ir_pil = Image.fromarray(img_ir)
                img_vis_pil = Image.fromarray(img_vis)
                
                # Apply PyTorch transforms
                img_ir = np.array(self.resize_transform(img_ir_pil))
                img_vis = np.array(self.resize_transform(img_vis_pil))
                
                # 计算缩放比例并转换bbox坐标
                ratio_w = self.imsize / w_orig
                ratio_h = self.imsize / h_orig
                bbox[0], bbox[2] = bbox[0] * ratio_w, bbox[2] * ratio_w
                bbox[1], bbox[3] = bbox[1] * ratio_h, bbox[3] * ratio_h
        
        # Normalize images to [0, 1].
        img_ir = img_ir.astype(np.float32) / 255.0
        img_vis = img_vis.astype(np.float32) / 255.0
        
        # 转换为tensor: (H,W,C) -> (C,H,W)
        img_ir = torch.from_numpy(img_ir.transpose(2, 0, 1)).float()
        img_vis = torch.from_numpy(img_vis.transpose(2, 0, 1)).float()
        
        # Encode phrase using CLIP tokenizer
        word_id = clip.tokenize(phrase, self.query_len, truncate=True)
        word_mask = ~(word_id == 0)
        
        # Squeeze to remove batch dimension - collate will handle batching
        word_id = word_id.squeeze(0)
        word_mask = word_mask.squeeze(0)
        
        # Resize seg_map for training/testing
        if not self.test_mode:
            # Training mode: resize seg_map to match input size (not half size anymore)
            if not self.use_original_size:
                seg_map_pil = Image.fromarray(seg_map)
                resize_transform_full = transforms.Resize((self.imsize, self.imsize), interpolation=transforms.InterpolationMode.NEAREST)
                seg_map = np.array(resize_transform_full(seg_map_pil))
            # else: keep seg_map at original size (already matches input)
        else:
            # Validation/Test mode: also ensure seg_map matches network input when using fixed size
            if not self.use_original_size:
                seg_map_pil = Image.fromarray(seg_map)
                seg_map = np.array(self.resize_transform_nearest(seg_map_pil))
        
        seg_map = np.reshape(seg_map, [1, np.shape(seg_map)[0], np.shape(seg_map)[1]])
        
        if self.test_mode:
            # Identity values preserve the evaluation interface without letterboxing.
            im_id = ann.get('image_name',
                            ann.get('original_name',
                                    ann.get('id', idx)))  # Prefer explicit image_name for downstream naming
            ratio = 1.0
            dw = 0.0
            dh = 0.0
            return img_ir, img_vis, word_id, word_mask, \
                   torch.from_numpy(bbox.copy().astype(np.float32)), \
                   torch.from_numpy(seg_map.copy().astype(np.float32)), \
                   torch.tensor(ratio, dtype=torch.float32), \
                   torch.tensor(dw, dtype=torch.float32), \
                   torch.tensor(dh, dtype=torch.float32), \
                   im_id, phrase, \
                   torch.from_numpy(draw_img_ir.copy().astype(np.uint8)), \
                   torch.from_numpy(draw_img_vis.copy().astype(np.uint8))
        else:
            # Training mode: return 7 items (添加原始文本phrase_text)
            return img_ir, img_vis, word_id, word_mask, \
                   torch.from_numpy(bbox.copy().astype(np.float32)), \
                   torch.from_numpy(seg_map.copy().astype(np.float32)), \
                   phrase  # 添加原始文本用于新的text_encoder
