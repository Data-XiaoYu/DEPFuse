import os
import sys
import cv2
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from datetime import datetime

from modules.dep_fuse_model import (
    DEPEvidenceEncoder, DEPReconstructionDecoder, DiscrepantEvidenceFusion
)
from utils.train_utils import Fusionloss, set_seed


# ============================================================
# 工具：中文安全的图像读取
# ============================================================
def cv2_imread_chinese(path, flags=cv2.IMREAD_GRAYSCALE):
    """替代 cv2.imread，支持中文路径"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flags)


# ============================================================
# 数据集
# ============================================================
class IRVisibleDataset(Dataset):
    """配对的红外 / 可见光图像数据集"""

    def __init__(self, vi_dir, ir_dir, img_size=256, is_train=True):
        self.vi_dir = vi_dir
        self.ir_dir = ir_dir
        self.img_size = img_size
        self.is_train = is_train

        # 取两目录交集（文件名相同才算一对）
        vi_names = set(os.listdir(vi_dir))
        ir_names = set(os.listdir(ir_dir))
        common = sorted(vi_names & ir_names)
        self.pairs = [
            (os.path.join(vi_dir, n), os.path.join(ir_dir, n))
            for n in common
        ]

        if len(self.pairs) == 0:
            raise RuntimeError(f'未找到配对数据: vi={vi_dir}, ir={ir_dir}')
        print(f'[Dataset] 加载到 {len(self.pairs)} 对图像')

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        vi_path, ir_path = self.pairs[idx]
        vi = cv2_imread_chinese(vi_path).astype('float32') / 255.0
        ir = cv2_imread_chinese(ir_path).astype('float32') / 255.0

        # 确保尺寸为 img_size 的整数倍，再随机 crop
        h, w = vi.shape
        if self.is_train:
            # 随机 crop
            if h < self.img_size or w < self.img_size:
                # 太小则 resize
                vi = cv2.resize(vi, (self.img_size, self.img_size))
                ir = cv2.resize(ir, (self.img_size, self.img_size))
                h, w = vi.shape

            top = np.random.randint(0, h - self.img_size + 1)
            left = np.random.randint(0, w - self.img_size + 1)
            vi = vi[top:top + self.img_size, left:left + self.img_size]
            ir = ir[top:top + self.img_size, left:left + self.img_size]

            # 数据增强：随机水平 / 垂直翻转
            if np.random.rand() > 0.5:
                vi = np.fliplr(vi).copy()
                ir = np.fliplr(ir).copy()
            if np.random.rand() > 0.5:
                vi = np.flipud(vi).copy()
                ir = np.flipud(ir).copy()
        else:
            # 测试时中心裁剪或 resize
            if h != self.img_size or w != self.img_size:
                vi = cv2.resize(vi, (self.img_size, self.img_size))
                ir = cv2.resize(ir, (self.img_size, self.img_size))

        vi = torch.from_numpy(vi).unsqueeze(0)  # [1, H, W]
        ir = torch.from_numpy(ir).unsqueeze(0)
        return vi, ir


# ============================================================
# 训练
# ============================================================
def build_models(args, device):
    """构建三个子模块，可选地加载预训练权重"""
    encoder = nn.DataParallel(DEPEvidenceEncoder()).to(device)
    decoder = nn.DataParallel(DEPReconstructionDecoder()).to(device)
    fuser = nn.DataParallel(DiscrepantEvidenceFusion(
        share_attn_mode=args.share_attn_mode,
        private_attn_mode=args.private_attn_mode,
        de_alpha=args.de_alpha,
        acr_beta=args.acr_beta,
        hybrid_lambda=args.hybrid_lambda,
    )).to(device)

    # 加载预训练权重
    if args.ckpt_path and os.path.isfile(args.ckpt_path):
        print(f'[Checkpoint] 加载预训练权重: {args.ckpt_path}')
        ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)

        # 处理 state_dict 可能带或不带 'module.' 前缀
        def _strip_module(state_dict):
            new_sd = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    new_sd[k] = v
                else:
                    new_sd['module.' + k] = v
            return new_sd

        if 'encoder' in ckpt:
            encoder.load_state_dict(_strip_module(ckpt['encoder']), strict=True)
        if 'decoder' in ckpt:
            decoder.load_state_dict(_strip_module(ckpt['decoder']), strict=True)
        if 'fuse' in ckpt:
            fuser.load_state_dict(_strip_module(ckpt['fuse']), strict=True)

    return encoder, decoder, fuser


def set_trainable(models, train_scope):
    """根据 train_scope 设置哪些模块参与训练"""
    encoder, decoder, fuser = models
    scope = [s.strip().lower() for s in train_scope.split(',')]
    all_scopes = {'encoder', 'decoder', 'fuse'}
    if not set(scope).issubset(all_scopes):
        raise ValueError(f'train_scope 必须是 encoder/decoder/fuse 的逗号分隔组合，收到: {train_scope}')

    def _set(m, trainable):
        for p in m.parameters():
            p.requires_grad = trainable

    _set(encoder, 'encoder' in scope)
    _set(decoder, 'decoder' in scope)
    _set(fuser, 'fuse' in scope)

    total_p = sum(p.numel() for m in models for p in m.parameters())
    train_p = sum(p.numel() for m in models for p in m.parameters() if p.requires_grad)
    print(f'[Scope] train_scope={train_scope}, 总参数={total_p:,}, 可训练参数={train_p:,}')


def train(args):
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[Device] {device}')

    # ---- 数据 ----
    train_dataset = IRVisibleDataset(
        vi_dir=args.train_vi_dir, ir_dir=args.train_ir_dir,
        img_size=args.img_size, is_train=True,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, drop_last=True,
        pin_memory=True,
    )

    # ---- 模型 ----
    encoder, decoder, fuser = build_models(args, device)
    set_trainable((encoder, decoder, fuser), args.train_scope)

    # ---- 损失 & 优化器 ----
    criterion = Fusionloss().to(device)

    trainable_params = []
    for m in (encoder, decoder, fuser):
        trainable_params += [p for p in m.parameters() if p.requires_grad]

    optimizer = torch.optim.Adam(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    # 论文: lr 每 step_size 个 epoch 衰减 gamma 倍，下限 lr_min
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma
    )

    # ---- 日志 & 输出 ----
    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, 'train.log')
    log_file = open(log_path, 'a', encoding='utf-8')

    def log(msg):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{ts}] {msg}'
        print(line)
        log_file.write(line + '\n')
        log_file.flush()

    # ---- 训练循环 ----
    global_step = 0
    log(f'开始训练 epochs={args.epochs}, batch_size={args.batch_size}')

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        decoder.train()
        fuser.train()

        epoch_loss = 0.0
        epoch_loss_pix = 0.0
        epoch_loss_grad = 0.0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}')
        for vi_batch, ir_batch in pbar:
            vi_batch = vi_batch.to(device)
            ir_batch = ir_batch.to(device)

            optimizer.zero_grad()

            vi_share, vi_private, ir_share, ir_private = encoder(vi_batch, ir_batch)
            feats_share, feats_private = fuser(vi_share, vi_private, ir_share, ir_private)
            fused = decoder(feats_share, feats_private)

            loss, loss_pix, loss_grad = criterion(vi_batch, ir_batch, fused)
            loss.backward()

            # 梯度裁剪，防止爆炸
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=10.0)

            optimizer.step()
            global_step += 1

            epoch_loss += loss.item()
            epoch_loss_pix += loss_pix.item()
            epoch_loss_grad += loss_grad.item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'pix': f'{loss_pix.item():.4f}',
                'grad': f'{loss_grad.item():.4f}',
            })

        scheduler.step()
        # 学习率下限（论文: lower bound 1e-6）
        for pg in optimizer.param_groups:
            pg['lr'] = max(pg['lr'], args.lr_min)

        n = len(train_loader)
        log(
            f'Epoch {epoch}: total={epoch_loss / n:.4f}, '
            f'pix={epoch_loss_pix / n:.4f}, grad={epoch_loss_grad / n:.4f}, '
            f'lr={scheduler.get_last_lr()[0]:.6f}'
        )

        # ---- 保存 ----
        if epoch % args.save_interval == 0 or epoch == args.epochs:
            save_path = os.path.join(
                args.save_dir,
                f'checkpoint_epoch_{epoch:03d}.pth'
            )
            ckpt = {
                'encoder': encoder.module.state_dict(),
                'decoder': decoder.module.state_dict(),
                'fuse': fuser.module.state_dict(),
                'meta': {
                    'source_ckpt': args.ckpt_path or 'none',
                    'train_vi_dir': args.train_vi_dir,
                    'train_ir_dir': args.train_ir_dir,
                    'share_attn_mode': args.share_attn_mode,
                    'private_attn_mode': args.private_attn_mode,
                    'de_alpha': args.de_alpha,
                    'acr_beta': args.acr_beta,
                    'hybrid_lambda': args.hybrid_lambda,
                    'train_scope': args.train_scope,
                    'epoch': epoch,
                    'global_step': global_step,
                    'last_loss': epoch_loss / n,
                },
            }
            torch.save(ckpt, save_path)
            log(f'[Save] {save_path}')

    log_file.close()
    log('训练完成 ✓')


# ============================================================
# 参数
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description='DEP-Fuse Training')

    # ---- 数据路径 ----
    parser.add_argument('--train_vi_dir', type=str,
                        default='./data/train/vi',
                        help='可见光训练集目录')
    parser.add_argument('--train_ir_dir', type=str,
                        default='./data/train/ir',
                        help='红外训练集目录')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='checkpoint 保存目录')

    # ---- 预训练权重 ----
    parser.add_argument('--ckpt_path', type=str, default='./depfuse.pth',
                        help='预训练权重路径，置空则从头训练')

    # ---- 模型配置（与 depfuse.pth 保持一致） ----
    parser.add_argument('--share_attn_mode', type=str, default='origin',
                        choices=['origin', 'reverse', 'hybrid', 'adaptive', 'acr', 'none', 'drop_private'])
    parser.add_argument('--private_attn_mode', type=str, default='adaptive',
                        choices=['origin', 'reverse', 'hybrid', 'adaptive', 'acr', 'none', 'drop_private'])
    parser.add_argument('--de_alpha', type=float, default=1.0,
                        help='互补选择强度 α')
    parser.add_argument('--acr_beta', type=float, default=1.0,
                        help='自适应互补重平衡敏感度 β')
    parser.add_argument('--hybrid_lambda', type=float, default=0.5,
                        help='hybrid 模式固定权重 λ')

    # ---- 训练配置 ----
    parser.add_argument('--train_scope', type=str, default='encoder,decoder,fuse',
                        help='训练范围: encoder/decoder/fuse，逗号分隔')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数 (论文: 100)')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='批大小 (论文: 4)')
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='初始学习率 (论文: 1e-4)')
    parser.add_argument('--lr_step_size', type=int, default=20,
                        help='每多少 epoch 衰减一次 lr (论文: 20)')
    parser.add_argument('--lr_gamma', type=float, default=0.5,
                        help='衰减倍率 (论文: 0.5)')
    parser.add_argument('--lr_min', type=float, default=1e-6,
                        help='学习率下限 (论文: 1e-6)')
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--save_interval', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2024)

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
