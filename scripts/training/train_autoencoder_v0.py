#-----------------------------------------------------------------------
# 原基础上添加重建图像保存
#-----------------------------------------------------------------------
import os
import argparse
import warnings

import pandas as pd
import torch
from tqdm import tqdm
from monai import transforms
from monai.utils import set_determinism

from torch.nn import L1Loss
from torch.utils.data import DataLoader
from generative.losses import PerceptualLoss, PatchAdversarialLoss
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler

from brlp import const
from brlp import utils
from brlp import (
    KLDivergenceLoss, GradientAccumulation,
    init_autoencoder, init_patch_discriminator,
    get_dataset_from_pd
)

from monai.transforms import SaveImage

set_determinism(0)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv', required=True, type=str)
    parser.add_argument('--cache_dir', default=None, type=str)
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--aekl_ckpt', default=None, type=str)
    parser.add_argument('--disc_ckpt', default=None, type=str)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--n_epochs', default=5, type=int)
    parser.add_argument('--max_batch_size', default=2, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--aug_p', default=0.8, type=float)
    args = parser.parse_args()

    transforms_fn = transforms.Compose([
        transforms.CopyItemsD(keys={'image_path'}, names=['image']),
        transforms.LoadImageD(image_only=False, keys=['image'], reader="NibabelReader"),
        # MODIFIED: ensure reader is specified for metadata
        transforms.EnsureChannelFirstD(keys=['image']),
        transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
        transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
        transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
    ])

    dataset_df = pd.read_csv(args.dataset_csv)
    train_df = dataset_df[dataset_df.split == 'train']
    trainset = get_dataset_from_pd(train_df, transforms_fn, args.cache_dir)

    train_loader = DataLoader(dataset=trainset,
                              num_workers=args.num_workers,
                              batch_size=args.max_batch_size,
                              shuffle=True,
                              persistent_workers=True,
                              pin_memory=True)

    # ---- ADDED: Define a fixed set of samples to save ----
    num_samples_to_save = 5
    train_sample_ids = list(range(min(num_samples_to_save, len(trainset))))
    # ----------------------------------------------------

    autoencoder = init_autoencoder(args.aekl_ckpt).to(DEVICE)
    discriminator = init_patch_discriminator(args.disc_ckpt).to(DEVICE)

    adv_weight = 0.025
    perceptual_weight = 0.001
    kl_weight = 1e-7

    l1_loss_fn = L1Loss()
    kl_loss_fn = KLDivergenceLoss()
    adv_loss_fn = PatchAdversarialLoss(criterion="least_squares")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perc_loss_fn = PerceptualLoss(spatial_dims=3,
                                      network_type="squeeze",
                                      is_fake_3d=True,
                                      fake_3d_ratio=0.2).to(DEVICE)

    optimizer_g = torch.optim.Adam(autoencoder.parameters(), lr=args.lr)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr)

    gradacc_g = GradientAccumulation(actual_batch_size=args.max_batch_size,
                                     expect_batch_size=args.batch_size,
                                     loader_len=len(train_loader),
                                     optimizer=optimizer_g,
                                     grad_scaler=GradScaler('cuda'))

    gradacc_d = GradientAccumulation(actual_batch_size=args.max_batch_size,
                                     expect_batch_size=args.batch_size,
                                     loader_len=len(train_loader),
                                     optimizer=optimizer_d,
                                     grad_scaler=GradScaler('cuda'))

    avgloss = utils.AverageLoss()
    writer = SummaryWriter()
    total_counter = 0

    for epoch in range(args.n_epochs):

        autoencoder.train()
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader))
        progress_bar.set_description(f'Epoch {epoch}')

        for step, batch in progress_bar:

            with autocast(device_type='cuda', enabled=True):

                images = batch["image"].to(DEVICE)
                reconstruction, z_mu, z_sigma = autoencoder(images)
                logits_fake = discriminator(reconstruction.contiguous().float())[-1]

                rec_loss = l1_loss_fn(reconstruction.float(), images.float())
                kld_loss = kl_weight * kl_loss_fn(z_mu, z_sigma)
                per_loss = perceptual_weight * perc_loss_fn(reconstruction.float(), images.float())
                gen_loss = adv_weight * adv_loss_fn(logits_fake, target_is_real=True, for_discriminator=False)

                loss_g = rec_loss + kld_loss + per_loss + gen_loss

            gradacc_g.step(loss_g, step)

            with autocast(device_type='cuda', enabled=True):
                logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
                d_loss_fake = adv_loss_fn(logits_fake, target_is_real=False, for_discriminator=True)
                logits_real = discriminator(images.contiguous().detach())[-1]
                d_loss_real = adv_loss_fn(logits_real, target_is_real=True, for_discriminator=True)
                discriminator_loss = (d_loss_fake + d_loss_real) * 0.5
                loss_d = adv_weight * discriminator_loss

            gradacc_d.step(loss_d, step)

            avgloss.put('Generator/reconstruction_loss', rec_loss.item())
            avgloss.put('Generator/perceptual_loss', per_loss.item())
            avgloss.put('Generator/adversarial_loss', gen_loss.item())
            avgloss.put('Generator/kl_regularization', kld_loss.item())
            avgloss.put('Discriminator/adversarial_loss', loss_d.item())

            if total_counter % 10 == 0:
                step = total_counter // 10
                avgloss.to_tensorboard(writer, step)
                utils.tb_display_reconstruction(writer, step, images[0].detach().cpu(),
                                                reconstruction[0].detach().cpu())

            total_counter += 1

        torch.save(discriminator.state_dict(), os.path.join(args.output_dir, f'discriminator-ep-{epoch}.pth'))
        torch.save(autoencoder.state_dict(), os.path.join(args.output_dir, f'autoencoder-ep-{epoch}.pth'))

        # ---- MODIFIED: Save specific reconstructed samples with metadata and new folder structure ----
        autoencoder.eval()
        with torch.no_grad():
                split = 'train'
                ids = train_sample_ids
                dataset = trainset
                # Create directory for the current epoch and split
                epoch_split_dir = os.path.join(args.output_dir, f"epoch_{epoch}", split)
                os.makedirs(epoch_split_dir, exist_ok=True)

                # MODIFIED: Initialize SaveImage with minimal settings
                save_image_orig = SaveImage(
                    output_dir=epoch_split_dir,
                    output_ext=".nii.gz",
                    output_postfix="orig",
                    separate_folder=False,  # We will handle folders manually
                    print_log=True
                )

                save_image_recon = SaveImage(
                    output_dir=epoch_split_dir,
                    output_ext=".nii.gz",
                    output_postfix="recon",
                    separate_folder=False,  # We will handle folders manually
                    print_log=True
                )
                for sample_idx in ids:
                    sample = dataset[sample_idx]
                    image = sample["image"].unsqueeze(0).to(DEVICE)
                    reconstruction, _, _ = autoencoder(image)

                    # Get basename from file path
                    basename = os.path.basename(sample['image_meta_dict']['filename_or_obj'])
                    name_without_ext = basename.split('.')[0]

                    # Save original image
                    meta_dict_orig = sample['image_meta_dict'].copy()
                    meta_dict_orig['filename_or_obj'] = os.path.join(epoch_split_dir, f"{name_without_ext}_orig.nii.gz")
                    save_image_orig(image[0].detach().cpu(), meta_data=meta_dict_orig)

                    # Save reconstructed image
                    meta_dict_recon = sample['image_meta_dict'].copy()
                    meta_dict_recon['filename_or_obj'] = os.path.join(epoch_split_dir, f"{name_without_ext}_recon.nii.gz")
                    save_image_recon(reconstruction[0].detach().cpu(), meta_data=meta_dict_recon)
        # ---------------------------------------------------------------------------------
