import os
import torch

def save_checkpoint(state, is_best, args, filename):
    save_dir = getattr(args, 'save_dir', './saved_models')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 根据is_best决定保存哪个文件，避免冗余
    if is_best:
        # 只保存 _model_best.pth.tar
        best_name = os.path.join(save_dir, '%s_model_best.pth.tar'%(filename))
        print("=> saving best model '{}'".format(best_name))
        torch.save(state, best_name)
    else:
        # 保存 _checkpoint.pth.tar（用于定期保存）
        checkpoint_name = os.path.join(save_dir, '%s_checkpoint.pth.tar'%(filename))
        print("=> saving checkpoint '{}'".format(checkpoint_name))
        torch.save(state, checkpoint_name)

def load_pretrain(model, args, logging, rank):
    if os.path.isfile(args.pretrain):
        checkpoint = torch.load(args.pretrain)
        pretrained_dict = checkpoint['state_dict']
        if hasattr(model, 'module'):
            model_dict = model.module.state_dict()
        else:
            model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        assert (len([k for k, v in pretrained_dict.items()])!=0)
        model_dict.update(pretrained_dict)
        if hasattr(model, 'module'):
            model.module.load_state_dict(model_dict)
        else:
            model.load_state_dict(model_dict)
        
        # 重置 epoch 为 0（pretrain 模式下从头开始训练）
        args.start_epoch = 0
        # 重置 best_loss（新的训练从头开始）
        args.best_loss = float('Inf')
        
        print("=> loaded pretrain model at {}"
              .format(args.pretrain))
        print("=> epoch reset to 0, best_loss reset to Inf (pretrain mode)")
        if rank == 0:
            logging.info("=> loaded pretrain model at {}"
                .format(args.pretrain))
            logging.info("=> epoch reset to 0, best_loss reset to Inf (pretrain mode)")
        del checkpoint  # dereference seems crucial
        torch.cuda.empty_cache()
    else:
        print(("=> no pretrained file found at '{}'".format(args.pretrain)))
        if rank == 0:
            logging.info("=> no pretrained file found at '{}'".format(args.pretrain))
    return model

def load_resume(model, optimizer, args, logging, rank):
    if os.path.isfile(args.resume):
        print(("=> loading checkpoint '{}'".format(args.resume)))
        if rank == 0:
            logging.info("=> loading checkpoint '{}'".format(args.resume))
        checkpoint = torch.load(args.resume, map_location='cpu')

        # Optional EMA state (for eval smoothing / stability)
        if 'ema_state_dict' in checkpoint:
            args.resume_ema_state_dict = checkpoint['ema_state_dict']
        else:
            args.resume_ema_state_dict = None
        
        # 检查是否是跨 Stage 加载
        checkpoint_stage = checkpoint.get('stage', None)
        current_stage = getattr(args, 'training_stage', None)
        
        if checkpoint_stage == current_stage:
            # 同 Stage 恢复：继续之前的 epoch
            args.start_epoch = checkpoint['epoch']
            print(f"Same-stage resume: continuing from epoch {args.start_epoch}")
        else:
            # 跨 Stage 加载：重置 epoch（新的训练阶段）
            args.start_epoch = 0
            print(f"Cross-stage loading (Stage {checkpoint_stage} -> Stage {current_stage}): resetting start_epoch to 0")
        
        # 兼容 Stage 1 (best_loss) 和 Stage 2 (best_iou) checkpoint
        if 'best_iou' in checkpoint:
            args.best_iou = checkpoint['best_iou']
            print("best iou: ", args.best_iou)
        elif 'best_loss' in checkpoint:
            args.best_iou = 0.0  # Stage 1 checkpoint 没有 IoU，初始化为 0
            print("best loss (from stage1): ", checkpoint['best_loss'])
        else:
            args.best_iou = 0.0
            print("No best_iou or best_loss found, initializing best_iou to 0")
        state_dict = checkpoint['state_dict']

        if hasattr(model, 'module'):
            model_dict = model.module.state_dict()
        else:
            model_dict = model.state_dict()
        # Only load parameters that both exist AND have matching shapes.
        # This allows resuming when the architecture has changed (e.g., channel dims adjusted).
        new_state_dict = {}
        skipped = []
        for k, v in state_dict.items():
            if k not in model_dict:
                continue
            if hasattr(model_dict[k], 'shape') and hasattr(v, 'shape') and model_dict[k].shape != v.shape:
                skipped.append((k, tuple(v.shape), tuple(model_dict[k].shape)))
                continue
            new_state_dict[k] = v
        if skipped:
            msg = f"[Resume] Skipping {len(skipped)} mismatched params (showing up to 10): " + \
                  ", ".join([f"{k}: ckpt{cs}->cur{ms}" for k, cs, ms in skipped[:10]])
            print(msg)
            if rank == 0:
                logging.info(msg)

        model_dict.update(new_state_dict)

        
        if hasattr(model, 'module'):
            model.module.load_state_dict(model_dict)
        else:
            model.load_state_dict(model_dict)
        
        # 只有在相同 stage 时才加载 optimizer state（避免参数组数量不匹配）
        checkpoint_stage = checkpoint.get('stage', None)
        current_stage = getattr(args, 'training_stage', None)
        
        if checkpoint_stage == current_stage and 'optimizer' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
                print(f"Loaded optimizer state from Stage {checkpoint_stage}")
            except ValueError as e:
                print(f"Warning: Could not load optimizer state ({e}). Starting with fresh optimizer.")
                if rank == 0:
                    logging.info(f"Warning: Could not load optimizer state. Starting with fresh optimizer.")
        else:
            if checkpoint_stage != current_stage:
                print(f"Cross-stage loading detected (checkpoint: Stage {checkpoint_stage} -> current: Stage {current_stage}). Skipping optimizer state.")
                if rank == 0:
                    logging.info(f"Cross-stage loading: Stage {checkpoint_stage} -> Stage {current_stage}. Only model weights loaded.")
            else:
                print("No optimizer state found in checkpoint.")
        
        del checkpoint  # dereference seems crucial
        torch.cuda.empty_cache()
        print("Model loaded successfully!")
    else:
        print(("=> no checkpoint found at '{}'".format(args.resume)))
        if rank == 0:
            logging.info(("=> no checkpoint found at '{}'".format(args.resume)))
    return model
