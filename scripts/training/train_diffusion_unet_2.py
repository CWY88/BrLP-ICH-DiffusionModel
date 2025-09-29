import os
import argparse
import atexit
import threading

import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from monai import transforms
from monai.utils import set_determinism
from monai.data.image_reader import NumpyReader
from generative.networks.schedulers import DDPMScheduler
from generative.inferers import DiffusionInferer
from tqdm import tqdm

from brlp import const
from brlp import utils
from brlp import networks
from brlp import (
    get_dataset_from_pd,
    sample_using_diffusion
)

# 设置matplotlib后端为非GUI模式，避免tkinter相关问题
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

set_determinism(0)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 全局变量来跟踪资源
_cleanup_registered = False
_writer = None

def cleanup_resources():
    """清理资源的函数"""
    global _writer
    if _writer is not None:
        try:
            _writer.close()
        except:
            pass
        _writer = None

def concat_covariates(_dict):
    """
    Provide context for cross-attention layers and concatenate the
    covariates in the channel dimension.
    """
    _dict['context'] = torch.tensor([ _dict[c] for c in const.CONDITIONING_VARIABLES ]).unsqueeze(0)
    return _dict

def images_to_tensorboard(
    writer,
    epoch, 
    mode, 
    autoencoder, 
    diffusion, 
    scale_factor
):
    """
    Visualize the generation on tensorboard
    添加错误处理和线程安全检查
    """
    try:
        # 检查是否在主线程中
        if threading.current_thread() != threading.main_thread():
            print(f"Warning: images_to_tensorboard called from non-main thread")
            return
            
        for i in range(3):
            context = torch.tensor([[
                (torch.randint(18, 100, (1,)) - const.AGE_MIN) / const.AGE_DELTA,  # age
                (torch.randint(0, 1,   (1,)) - const.SEX_MIN) / const.SEX_DELTA,  # sex
                (torch.randint(0, 1,   (1,)) - const.DIA_MIN) / const.DIA_DELTA,  # diagnosis
                0.060866574
            ]])

            # 在torch.no_grad()上下文中生成图像，减少内存使用
            with torch.no_grad():
                image = sample_using_diffusion(
                    autoencoder=autoencoder,
                    diffusion=diffusion, 
                    context=context,
                    device=DEVICE, 
                    scale_factor=scale_factor
                )

                # 安全地写入tensorboard
                utils.tb_display_generation(
                    writer=writer, 
                    step=epoch, 
                    tag=f'{mode}/epoch_{epoch}_sample_{i}',
                    image=image
                )
                
                # 显式删除引用，促进垃圾回收
                del image
                
    except Exception as e:
        print(f"Error in images_to_tensorboard: {e}")
        # 不让可视化错误中断训练
        pass

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv',  required=True, type=str)
    parser.add_argument('--cache_dir',  required=False, default=None, type=str)
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--aekl_ckpt',  required=True, type=str)
    parser.add_argument('--diff_ckpt',   default=None, type=str)
    parser.add_argument('--start_epoch', default=0, type=int, help='Starting epoch number for resuming training')
    parser.add_argument('--num_workers', default=8,     type=int)
    parser.add_argument('--n_epochs',    default=1000,     type=int)
    parser.add_argument('--batch_size',  default=16,    type=int)
    parser.add_argument('--lr',          default=2.5e-5,  type=float)
    parser.add_argument('--disable_viz', action='store_true', help='Disable tensorboard visualization')
    args = parser.parse_args()
    
    # 注册清理函数
    if not _cleanup_registered:
        atexit.register(cleanup_resources)
        _cleanup_registered = True
    
    npz_reader = NumpyReader(npz_keys=['data'])
    transforms_fn = transforms.Compose([
        transforms.CopyItemsD(keys=['latent_path'], names=['latent']),
        transforms.LoadImageD(keys=['latent'], reader=npz_reader),
        transforms.EnsureChannelFirstD(keys=['latent'], channel_dim=0), 
        transforms.DivisiblePadD(keys=['latent'], k=4, mode='constant'),
        transforms.Lambda(func=concat_covariates)
    ])

    dataset_df = pd.read_csv(args.dataset_csv)
    train_df = dataset_df[ dataset_df.split == 'train' ]
    valid_df = dataset_df[ dataset_df.split == 'valid' ]
    trainset = get_dataset_from_pd(train_df, transforms_fn, args.cache_dir)
    validset = get_dataset_from_pd(valid_df, transforms_fn, args.cache_dir)

    train_loader = DataLoader(dataset=trainset, 
                              num_workers=args.num_workers, 
                              batch_size=args.batch_size, 
                              shuffle=True, 
                              persistent_workers=True,
                              pin_memory=True)
    
    valid_loader = DataLoader(dataset=validset, 
                              num_workers=args.num_workers, 
                              batch_size=args.batch_size, 
                              shuffle=False, 
                              persistent_workers=True, 
                              pin_memory=True)
    
    autoencoder = networks.init_autoencoder(args.aekl_ckpt).to(DEVICE)
    diffusion = networks.init_latent_diffusion(args.diff_ckpt).to(DEVICE)
    
    scheduler = DDPMScheduler(
        num_train_timesteps=1000, 
        schedule='scaled_linear_beta', 
        beta_start=0.0015, 
        beta_end=0.0205
    )

    inferer = DiffusionInferer(scheduler=scheduler)
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=args.lr)
    scaler = GradScaler()
    
    with torch.no_grad():
        with autocast(enabled=True):
            z = trainset[0]['latent']
            
    scale_factor = 1 / torch.std(z)
    print(f"Scaling factor set to {scale_factor}")

    # 创建writer并设置为全局变量以便清理
    _writer = SummaryWriter()
    writer = _writer

    global_counter  = { 'train': 0, 'valid': 0 }
    loaders         = { 'train': train_loader, 'valid': valid_loader }
    datasets        = { 'train': trainset, 'valid': validset }

    try:
        for epoch in range(args.start_epoch, args.n_epochs):
            
            for mode in loaders.keys():
                print('mode:', mode)
                loader = loaders[mode]
                diffusion.train() if mode == 'train' else diffusion.eval()
                epoch_loss = 0
                progress_bar = tqdm(enumerate(loader), total=len(loader))
                progress_bar.set_description(f"Epoch {epoch}")
                
                for step, batch in progress_bar:
                                
                    with autocast(enabled=True):    
                            
                        if mode == 'train': optimizer.zero_grad(set_to_none=True)
                        latents = batch['latent'].to(DEVICE) * scale_factor
                        context = batch['context'].to(DEVICE)
                        n = latents.shape[0]

                        with torch.set_grad_enabled(mode == 'train'):
                            
                            noise = torch.randn_like(latents).to(DEVICE)
                            timesteps = torch.randint(0, scheduler.num_train_timesteps, (n,), device=DEVICE).long()

                            noise_pred = inferer(
                                inputs=latents, 
                                diffusion_model=diffusion, 
                                noise=noise, 
                                timesteps=timesteps,
                                condition=context,
                                mode='crossattn'
                            )

                            loss = F.mse_loss( noise.float(), noise_pred.float() )

                    if mode == 'train':
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                        
                    writer.add_scalar(f'{mode}/batch-mse', loss.item(), global_counter[mode])
                    epoch_loss += loss.item()
                    progress_bar.set_postfix({"loss": epoch_loss / (step + 1)})
                    global_counter[mode] += 1
            
                # end of epoch
                epoch_loss = epoch_loss / len(loader)
                writer.add_scalar(f'{mode}/epoch-mse', epoch_loss, epoch)

                # 可选的可视化结果 - 添加错误保护
                if not args.disable_viz:
                    try:
                        images_to_tensorboard(
                            writer=writer, 
                            epoch=epoch, 
                            mode=mode, 
                            autoencoder=autoencoder, 
                            diffusion=diffusion, 
                            scale_factor=scale_factor
                        )
                    except Exception as e:
                        print(f"Visualization failed for epoch {epoch}, mode {mode}: {e}")
                        print("Continuing without visualization...")

            # save the model                
            savepath = os.path.join(args.output_dir, f'unet-ep-{epoch}.pth')
            torch.save(diffusion.state_dict(), savepath)
            
            # 定期清理GPU缓存
            if epoch % 10 == 0:
                torch.cuda.empty_cache()
                
    except KeyboardInterrupt:
        print("Training interrupted by user")
    except Exception as e:
        print(f"Training failed with error: {e}")
        raise
    finally:
        # 确保资源被正确清理
        cleanup_resources()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Training completed/terminated, resources cleaned up")