import os
import argparse
import warnings
import atexit
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import nibabel as nib
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from monai import transforms
from monai.data.image_reader import NumpyReader
from generative.networks.schedulers import DDPMScheduler
from tqdm import tqdm

from brlp import const
from brlp import utils
from brlp import networks
from brlp import (
    get_dataset_from_pd, 
    sample_using_controlnet_and_z
)

# 设置matplotlib后端为非GUI模式，避免tkinter相关问题
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

warnings.filterwarnings("ignore")
DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'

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
    conditions = [
        _dict['followup_age'], 
        _dict['sex'], 
        _dict['followup_diagnosis'],
        _dict['followup_hematoma'],
        _dict['followup_intraventricular'],
        _dict['followup_hematoma_expansion'],
        _dict['followup_midline_shift'],
        _dict['followup_he_location'],
        # --- Modified: add new conditions ---
        _dict['followup_headache'],
        _dict['followup_vomiting'],
        _dict['followup_coma'],
        _dict['followup_history_ich'],
        _dict['followup_history_stroke'],
        _dict['followup_history_hypertension'],
        _dict['followup_history_diabetes'],
        _dict['followup_history_hyperlipidemia'],
        _dict['followup_history_chd'],
        _dict['followup_history_heart_failure'],
        _dict['followup_history_arrhythmia'],
        _dict['followup_anticoagulant'],
        _dict['followup_antiplatelet']  
        # ------------------------------------
    ]
    _dict['context'] = torch.tensor(conditions).unsqueeze(0)
    return _dict


def images_to_tensorboard(
    writer,
    epoch, 
    mode, 
    autoencoder, 
    diffusion, 
    controlnet, 
    dataset,
    scale_factor
):
    """
    Visualize the generation on tensorboard
    添加错误处理
    """
    try:
        resample_fn = transforms.Spacing(pixdim=1.5)
        random_indices = np.random.choice(range(len(dataset)), 3) 

        for tag_i, i in enumerate(random_indices):

            starting_z = dataset[i]['starting_latent'] * scale_factor
            context    = dataset[i]['context']
            starting_a = dataset[i]['starting_age']

            starting_image = torch.from_numpy(nib.load(dataset[i]['starting_image']).get_fdata()).unsqueeze(0)
            followup_image = torch.from_numpy(nib.load(dataset[i]['followup_image']).get_fdata()).unsqueeze(0)
            starting_image = resample_fn(starting_image).squeeze(0)
            followup_image = resample_fn(followup_image).squeeze(0)

            with torch.no_grad():
                predicted_image = sample_using_controlnet_and_z(
                    autoencoder=autoencoder, 
                    diffusion=diffusion, 
                    controlnet=controlnet, 
                    starting_z=starting_z, 
                    starting_a=starting_a, 
                    context=context, 
                    device=DEVICE,
                    scale_factor=scale_factor
                )

            utils.tb_display_cond_generation(
                writer=writer, 
                step=epoch, 
                tag=f'{mode}/comparison_{tag_i}',
                starting_image=starting_image, 
                followup_image=followup_image, 
                predicted_image=predicted_image
            )
            
            # 清理内存
            del starting_image, followup_image, predicted_image
            
    except Exception as e:
        print(f"Error in images_to_tensorboard: {e}")
        pass


# ========================================================================
# ✅ 新增功能1: 选择固定上下文（用于生成图像）
# ========================================================================
def select_fixed_contexts_from_dataset(dataset, num_samples=40):
    """
    从数据集中选择真实患者的条件作为固定上下文
    用于ControlNet训练中保存生成图像
    """
    fixed_contexts = []
    seen_patients = set()
    
    print(f"Scanning dataset to select {num_samples} unique patients...")
    
    for i in range(len(dataset)):
        if len(fixed_contexts) >= num_samples:
            break
        
        try:
            sample = dataset[i]
            
            # 提取患者ID
            patient_id = None
            if 'starting_latent_path' in sample:
                path = sample['starting_latent_path']
                filename = os.path.basename(path)
                patient_id = filename.split('-')[0]
            
            # 去重检查
            if patient_id is None or patient_id not in seen_patients:
                
                # 提取必要信息
                starting_z = sample['starting_latent']
                context = sample['context']
                starting_a = sample['starting_age']
                
                # 获取原始值（用于文件命名）
                if isinstance(context, torch.Tensor):
                    followup_age_norm = context[0, 0].item()
                    sex_norm = context[0, 1].item()
                    followup_dia_norm = context[0, 2].item()
                    followup_hem_norm = context[0, 3].item()
                    followup_iv_norm = context[0, 4].item()
                    followup_he_norm = context[0, 5].item()
                    followup_mls_norm = context[0, 6].item()
                    followup_hel_norm = context[0, 7].item()
                    # --- Modified: add new conditions ---
                    headache_norm = context[0, 8].item()
                    vomiting_norm = context[0, 9].item()
                    coma_norm = context[0, 10].item()
                    history_ich_norm = context[0, 11].item()
                    history_stroke_norm = context[0, 12].item()
                    history_hypertension_norm = context[0, 13].item()
                    history_diabetes_norm = context[0, 14].item()
                    history_hyperlipidemia_norm = context[0, 15].item()
                    history_chd_norm = context[0, 16].item()
                    history_heart_failure_norm = context[0, 17].item()
                    history_arrhythmia_norm = context[0, 18].item()
                    anticoagulant_norm = context[0, 19].item()
                    antiplatelet_norm = context[0, 20].item()
                    # ------------------------------------
                else:
                    followup_age_norm = context[0]
                    sex_norm = context[1]
                    followup_dia_norm = context[2]
                    followup_hem_norm = context[3]
                    followup_iv_norm = context[4]
                    followup_he_norm = context[5]
                    followup_mls_norm = context[6]
                    followup_hel_norm = context[7]
                    # --- Modified: add new conditions ---
                    headache_norm = context[8]
                    vomiting_norm = context[9]
                    coma_norm = context[10]
                    history_ich_norm = context[11]
                    history_stroke_norm = context[12]
                    history_hypertension_norm = context[13]
                    history_diabetes_norm = context[14]
                    history_hyperlipidemia_norm = context[15]
                    history_chd_norm = context[16]
                    history_heart_failure_norm = context[17]
                    history_arrhythmia_norm = context[18]
                    anticoagulant_norm = context[19]
                    antiplatelet_norm = context[20]
                    # ------------------------------------
                
                # 反标准化
                followup_age = int(followup_age_norm * const.AGE_DELTA + const.AGE_MIN)
                sex = int(sex_norm * const.SEX_DELTA + const.SEX_MIN)
                followup_diagnosis = int(followup_dia_norm * const.DIA_DELTA + const.DIA_MIN)
                followup_hematoma = followup_hem_norm
                followup_intraventricular = int(followup_iv_norm * const.IV_DELTA + const.IV_MIN)
                followup_hematoma_expansion = int(followup_he_norm * const.HE_DELTA + const.HE_MIN)
                followup_midline_shift = followup_mls_norm * const.MLS_DELTA + const.MLS_MIN
                followup_he_location = int(followup_hel_norm * const.HEL_DELTA + const.HEL_MIN)
                # --- Modified: add new conditions ---
                headache = int(headache_norm * const.HEADACHE_DELTA + const.HEADACHE_MIN)
                vomiting = int(vomiting_norm * const.VOMITING_DELTA + const.VOMITING_MIN)
                coma = int(coma_norm * const.COMA_DELTA + const.COMA_MIN)
                history_ich = int(history_ich_norm * const.HISTORY_ICH_DELTA + const.HISTORY_ICH_MIN)
                history_stroke = int(history_stroke_norm * const.HISTORY_STROKE_DELTA + const.HISTORY_STROKE_MIN)
                history_hypertension = int(history_hypertension_norm * const.HISTORY_HYPERTENSION_DELTA + const.HISTORY_HYPERTENSION_MIN)
                history_diabetes = int(history_diabetes_norm * const.HISTORY_DIABETES_DELTA + const.HISTORY_DIABETES_MIN)
                history_hyperlipidemia = int(history_hyperlipidemia_norm * const.HISTORY_HYPERLIPIDEMIA_DELTA + const.HISTORY_HYPERLIPIDEMIA_MIN)
                history_chd = int(history_chd_norm * const.HISTORY_CHD_DELTA + const.HISTORY_CHD_MIN)
                history_heart_failure = int(history_heart_failure_norm * const.HISTORY_HEART_FAILURE_DELTA + const.HISTORY_HEART_FAILURE_MIN)
                history_arrhythmia = int(history_arrhythmia_norm * const.HISTORY_ARRHYTHMIA_DELTA + const.HISTORY_ARRHYTHMIA_MIN)
                anticoagulant = int(anticoagulant_norm * const.ANTICOAGULANT_DELTA + const.ANTICOAGULANT_MIN)
                antiplatelet = int(antiplatelet_norm * const.ANTIPLATELET_DELTA + const.ANTIPLATELET_MIN)
                # ------------------------------------

                if isinstance(starting_a, torch.Tensor):
                    starting_age = int(starting_a.item() * const.AGE_DELTA + const.AGE_MIN)
                else:
                    starting_age = int(starting_a * const.AGE_DELTA + const.AGE_MIN)
                
                # 保存上下文信息
                fixed_contexts.append({
                    'index': len(fixed_contexts),
                    'dataset_index': i,
                    'patient_id': patient_id if patient_id else f'sample_{i}',
                    'starting_z': starting_z.clone() if isinstance(starting_z, torch.Tensor) else torch.tensor(starting_z),
                    'context': context.clone() if isinstance(context, torch.Tensor) else torch.tensor(context).unsqueeze(0),
                    'starting_a': starting_a if isinstance(starting_a, torch.Tensor) else torch.tensor(starting_a),
                    'starting_age': starting_age,
                    'followup_age': followup_age,
                    'sex': sex,
                    'followup_diagnosis': followup_diagnosis,
                    'followup_hematoma': followup_hematoma,
                    "followup_intraventricular": followup_intraventricular,
                    "followup_hematoma_expansion": followup_hematoma_expansion,
                    "followup_midline_shift": followup_midline_shift,
                    "followup_he_location": followup_he_location,
                    # --- Modified: add new conditions ---
                    "headache": headache,
                    "vomiting": vomiting,
                    "coma": coma,                                               
                    "history_ich": history_ich,
                    "history_stroke": history_stroke,
                    "history_hypertension": history_hypertension,
                    "history_diabetes": history_diabetes,
                    "history_hyperlipidemia": history_hyperlipidemia,
                    "history_chd": history_chd,
                    "history_heart_failure": history_heart_failure,
                    "history_arrhythmia": history_arrhythmia,
                    "anticoagulant": anticoagulant,
                    "antiplatelet": antiplatelet,
                    # ------------------------------------
                    'starting_image_path': sample.get('starting_image', None),
                    'followup_image_path': sample.get('followup_image', None)
                })
                
                if patient_id:
                    seen_patients.add(patient_id)
                
                print(f"Selected {patient_id if patient_id else f'sample_{i}'}: "
                      f"starting_age={starting_age}, followup_age={followup_age}, "
                      f"sex={sex}, followup_diagnosis={followup_diagnosis}, followup_hematoma={followup_hematoma}, \
                      followup_intraventricular={followup_intraventricular}, \
                      followup_hematoma_expansion={followup_hematoma_expansion}, \
                      followup_midline_shift={followup_midline_shift}, followup_he_location={followup_he_location}")
        
        except Exception as e:
            print(f"Warning: Failed to process sample {i}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n✓ Total selected: {len(fixed_contexts)} fixed contexts from real patients\n")
    return fixed_contexts


# ========================================================================
# ✅ 新增功能2: 保存生成的NIfTI文件
# ========================================================================
def save_nifti_generation(volume, save_path):
    """
    将生成的3D图像保存为NIfTI格式
    
    Args:
        volume: torch.Tensor, shape (C, H, W, D) 或 (H, W, D)
        save_path: str, 保存路径
    """
    # 转换为numpy数组
    if isinstance(volume, torch.Tensor):
        volume = volume.detach().cpu().float().numpy()
    else:
        volume = np.asarray(volume, dtype=np.float32)
    
    # 移除通道维度（如果有）
    if len(volume.shape) == 4:  # (C, H, W, D)
        volume = volume[0]       # -> (H, W, D)
    
    # 创建仿射矩阵（单位矩阵）
    affine = np.eye(4)
    
    # 创建并保存NIfTI图像
    nii_img = nib.Nifti1Image(volume, affine)
    nib.save(nii_img, save_path)


# ========================================================================
# ✅ 新增功能3: 分批生成并保存样本（ControlNet版本）
# ========================================================================
def save_generation_samples_in_batches(autoencoder, diffusion, controlnet, 
                                       fixed_contexts, epoch, output_dir, 
                                       device, scale_factor, mini_batch_size=4):
    """
    使用固定的患者条件，分批生成图像并保存（ControlNet版本）
    扩展到21个条件变量，使用JSON保存完整metadata
    """
    autoencoder.eval()
    diffusion.eval()
    controlnet.eval()
    
    # 创建保存目录
    save_dir = os.path.join(output_dir, 'generations', f'epoch_{epoch:04d}')
    os.makedirs(save_dir, exist_ok=True)
    
    total_saved = 0
    
    with torch.no_grad():
        # 分批处理
        for i in range(0, len(fixed_contexts), mini_batch_size):
            batch_contexts = fixed_contexts[i:i + mini_batch_size]
            
            for ctx_info in batch_contexts:
                try:
                    # 准备输入
                    starting_z = ctx_info['starting_z'].to(device) * scale_factor
                    context = ctx_info['context'].to(device)
                    starting_a = ctx_info['starting_a'].to(device)
                    
                    # 生成图像
                    generated_image = sample_using_controlnet_and_z(
                        autoencoder=autoencoder,
                        diffusion=diffusion,
                        controlnet=controlnet,
                        starting_z=starting_z,
                        starting_a=starting_a,
                        context=context,
                        device=device,
                        scale_factor=scale_factor
                    )
                    
                    # 移到CPU
                    generated_image = generated_image.cpu().float()
                    
                    # 构建简化的文件名（避免过长）
                    patient_id = ctx_info['patient_id']
                    sample_name = (f'{patient_id}_'
                                   f's{ctx_info["starting_age"]}_'
                                   f'f{ctx_info["followup_age"]}_'
                                   f'sex{ctx_info["sex"]}_'
                                   f'dia{ctx_info["followup_diagnosis"]}')
                    
                    # 保存为NIfTI
                    nifti_path = os.path.join(save_dir, f'{sample_name}_generated.nii.gz')
                    save_nifti_generation(generated_image, nifti_path)
                    
                    # 保存完整的metadata到JSON
                    metadata = {
                        'patient_id': patient_id,
                        'epoch': epoch,
                        # 原有8个
                        'starting_age': ctx_info['starting_age'],
                        'followup_age': ctx_info['followup_age'],
                        'sex': ctx_info['sex'],
                        'followup_diagnosis': ctx_info['followup_diagnosis'],
                        'followup_hematoma': float(ctx_info['followup_hematoma']),
                        'followup_intraventricular': ctx_info['followup_intraventricular'],
                        'followup_hematoma_expansion': ctx_info['followup_hematoma_expansion'],
                        'followup_midline_shift': float(ctx_info['followup_midline_shift']),
                        'followup_he_location': ctx_info['followup_he_location'],
                        # 新增13个
                        'headache': ctx_info['headache'],
                        'vomiting': ctx_info['vomiting'],
                        'coma': ctx_info['coma'],
                        'history_ich': ctx_info['history_ich'],
                        'history_stroke': ctx_info['history_stroke'],
                        'history_hypertension': ctx_info['history_hypertension'],
                        'history_diabetes': ctx_info['history_diabetes'],
                        'history_hyperlipidemia': ctx_info['history_hyperlipidemia'],
                        'history_chd': ctx_info['history_chd'],
                        'history_heart_failure': ctx_info['history_heart_failure'],
                        'history_arrhythmia': ctx_info['history_arrhythmia'],
                        'anticoagulant': ctx_info['anticoagulant'],
                        'antiplatelet': ctx_info['antiplatelet'],
                        # 图像路径
                        'starting_image_path': ctx_info.get('starting_image_path'),
                        'followup_image_path': ctx_info.get('followup_image_path'),
                        'generated_image_path': nifti_path
                    }
                    
                    json_path = os.path.join(save_dir, f'{sample_name}_metadata.json')
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(metadata, f, indent=2, ensure_ascii=False)
                    
                    print(f"Saved {sample_name}: shape {tuple(generated_image.shape)}")
                    total_saved += 1
                    
                    # 清理内存
                    del generated_image, starting_z, context, starting_a
                    
                except Exception as e:
                    print(f"Error generating sample {ctx_info['index']}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            # 每批后清理GPU缓存
            torch.cuda.empty_cache()
    
    # 恢复模型状态
    controlnet.train()
    
    print(f"\n✓ Saved {total_saved} generated samples for epoch {epoch}\n")
# def save_generation_samples_in_batches(autoencoder, diffusion, controlnet, 
#                                        fixed_contexts, epoch, output_dir, 
#                                        device, scale_factor, mini_batch_size=4):
#     """
#     使用固定的患者条件，分批生成图像并保存（ControlNet版本）
    
#     关键点：
#     1. 使用starting_z和context进行条件生成
#     2. 分批处理避免OOM
#     3. 每批后清理GPU内存
#     """
#     autoencoder.eval()
#     diffusion.eval()
#     controlnet.eval()
    
#     # 创建保存目录
#     save_dir = os.path.join(output_dir, 'generations', f'epoch_{epoch:04d}')
#     os.makedirs(save_dir, exist_ok=True)
    
#     total_saved = 0
    
#     with torch.no_grad():
#         # 分批处理
#         for i in range(0, len(fixed_contexts), mini_batch_size):
#             batch_contexts = fixed_contexts[i:i + mini_batch_size]
            
#             for ctx_info in batch_contexts:
#                 try:
#                     # 准备输入
#                     starting_z = ctx_info['starting_z'].to(device) * scale_factor
#                     context = ctx_info['context'].to(device)
#                     starting_a = ctx_info['starting_a'].to(device)
                    
#                     # 生成图像
#                     generated_image = sample_using_controlnet_and_z(
#                         autoencoder=autoencoder,
#                         diffusion=diffusion,
#                         controlnet=controlnet,
#                         starting_z=starting_z,
#                         starting_a=starting_a,
#                         context=context,
#                         device=device,
#                         scale_factor=scale_factor
#                     )
                    
#                     # 移到CPU
#                     generated_image = generated_image.cpu().float()
                    
#                     # 构建文件名
#                     patient_id = ctx_info['patient_id']
#                     sample_name = (f'{patient_id}_'
#                                    f'start{ctx_info["starting_age"]}_'
#                                    f'follow{ctx_info["followup_age"]}_'
#                                    f'sex{ctx_info["sex"]}_'
#                                    f'diagnosis{ctx_info["followup_diagnosis"]}_'
#                                    f'hematoma{ctx_info["followup_hematoma"]}_'
#                                    f'intraventricular{ctx_info["followup_intraventricular"]}_'
#                                    f'hematoma_expansion{ctx_info["followup_hematoma_expansion"]}_'
#                                    f'midline_shift{ctx_info["followup_midline_shift"]}_'
#                                    f'he_location{ctx_info["followup_he_location"]}')
                    
#                     # 保存为NIfTI
#                     save_nifti_generation(
#                         generated_image,
#                         os.path.join(save_dir, f'{sample_name}_generated.nii.gz')
#                     )
                    
#                     print(f"Saved {sample_name}_generated: shape {tuple(generated_image.shape)}")
#                     total_saved += 1
                    
#                     # 清理内存
#                     del generated_image, starting_z, context, starting_a
                    
#                 except Exception as e:
#                     print(f"Error generating sample {ctx_info['index']}: {e}")
#                     import traceback
#                     traceback.print_exc()
#                     continue
            
#             # 每批后清理GPU缓存
#             torch.cuda.empty_cache()
    
#     # 恢复模型状态
#     controlnet.train()
    
#     print(f"\n✓ Saved {total_saved} generated samples for epoch {epoch}\n")


# ========================================================================
# 主程序
# ========================================================================
if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv', required=True,   type=str)
    parser.add_argument('--cache_dir',   required=False, default=None, type=str)
    parser.add_argument('--output_dir',  required=True,   type=str)
    parser.add_argument('--aekl_ckpt',   required=True,   type=str)
    parser.add_argument('--diff_ckpt',   required=True,   type=str)
    parser.add_argument('--cnet_ckpt',   default=None,    type=str)
    parser.add_argument('--start_epoch', default=0, type=int, help='Starting epoch number for resuming training')
    parser.add_argument('--num_workers', default=8,       type=int)
    parser.add_argument('--n_epochs',    default=1000,       type=int)
    parser.add_argument('--batch_size',  default=16,      type=int)
    parser.add_argument('--lr',          default=2.5e-5,  type=float)
    parser.add_argument('--disable_viz', action='store_true', help='Disable tensorboard visualization')
    
    # ✅ 新增参数：控制图像生成和保存
    parser.add_argument('--save_interval',  default=10,     type=int, 
                        help='Save generated samples every N epochs')
    parser.add_argument('--num_samples',    default=40,     type=int, 
                        help='Number of fixed samples to generate')
    parser.add_argument('--gen_batch_size', default=4,      type=int, 
                        help='Batch size for generation to avoid OOM')
    
    args = parser.parse_args()
    
    # 注册清理函数
    if not _cleanup_registered:
        atexit.register(cleanup_resources)
        _cleanup_registered = True
    
    # ✅ 创建generations文件夹
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'generations'), exist_ok=True)

    # 数据预处理
    npz_reader = NumpyReader(npz_keys=['data'])
    transforms_fn = transforms.Compose([
        transforms.CopyItemsD(keys=['starting_latent_path'], names=['starting_latent']),
        transforms.CopyItemsD(keys=['followup_latent_path'], names=['followup_latent']),
        transforms.CopyItemsD(keys={'starting_image_path'}, names=['starting_image']),
        transforms.CopyItemsD(keys={'followup_image_path'}, names=['followup_image']),
        transforms.LoadImageD(keys=['starting_latent', 'followup_latent'], reader=npz_reader), 
        transforms.EnsureChannelFirstD(keys=['starting_latent', 'followup_latent'], channel_dim=0), 
        transforms.DivisiblePadD(keys=['starting_latent', 'followup_latent'], k=4, mode='constant'), 
        transforms.Lambda(func=concat_covariates),
    ])

    # 加载数据集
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
                              shuffle=False,  # ✅ 改为False以保持验证集顺序
                              persistent_workers=True, 
                              pin_memory=True)

    # 初始化模型
    autoencoder = networks.init_autoencoder(args.aekl_ckpt)
    diffusion   = networks.init_latent_diffusion(args.diff_ckpt)
    controlnet  = networks.init_controlnet()

    # ✅ 改进的checkpoint加载逻辑
    if args.cnet_ckpt is not None:
        print(f'Resuming training from checkpoint: {args.cnet_ckpt}')
        controlnet.load_state_dict(torch.load(args.cnet_ckpt))
    else:
        print('Copying weights from diffusion model')
        controlnet.load_state_dict(diffusion.state_dict(), strict=False)

    # freeze the unet weights
    for p in diffusion.parameters():
        p.requires_grad = False

    # Move everything to DEVICE
    autoencoder.to(DEVICE)
    diffusion.to(DEVICE)
    controlnet.to(DEVICE)

    scaler = GradScaler()
    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=args.lr)

    # 计算scale_factor
    with torch.no_grad():
        with autocast(enabled=True):
            z = trainset[0]['followup_latent']

    scale_factor = 1 / torch.std(z)
    print(f"Scaling factor set to {scale_factor}")

    scheduler = DDPMScheduler(num_train_timesteps=1000, 
                              schedule='scaled_linear_beta', 
                              beta_start=0.0015, 
                              beta_end=0.0205)
    
    # 创建TensorBoard writer
    _writer = SummaryWriter()
    writer = _writer

    # ========================================================================
    # ✅ 新增：选择固定上下文用于生成图像
    # ========================================================================
    print("\n" + "=" * 60)
    print("Selecting fixed contexts from real dataset...")
    print("=" * 60)
    fixed_contexts = select_fixed_contexts_from_dataset(trainset, args.num_samples)
    print(f"Selected {len(fixed_contexts)} fixed contexts from real patients\n")

    # ========================================================================
    # ✅ 新增：保存训练前的初始生成（epoch=-1）
    # ========================================================================
    print("\n" + "=" * 60)
    print("Saving initial generations (before training)...")
    print("=" * 60)
    save_generation_samples_in_batches(
        autoencoder=autoencoder,
        diffusion=diffusion,
        controlnet=controlnet,
        fixed_contexts=fixed_contexts,
        epoch=-1,
        output_dir=args.output_dir,
        device=DEVICE,
        scale_factor=scale_factor,
        mini_batch_size=args.gen_batch_size
    )

    # 训练循环
    global_counter  = { 'train': 0, 'valid': 0 }
    loaders         = { 'train': train_loader, 'valid': valid_loader }
    datasets        = { 'train': trainset, 'valid': validset }

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    try:
        for epoch in range(args.start_epoch, args.n_epochs):
            
            for mode in loaders.keys():
                print('mode:', mode)
                loader = loaders[mode]
                controlnet.train() if mode == 'train' else controlnet.eval()
                epoch_loss = 0.
                progress_bar = tqdm(enumerate(loader), total=len(loader))
                progress_bar.set_description(f"Epoch {epoch}")

                for step, batch in progress_bar:
                    
                    if mode == 'train':
                        optimizer.zero_grad(set_to_none=True)

                    with torch.set_grad_enabled(mode == 'train'):

                        starting_z = batch['starting_latent'].to(DEVICE)  * scale_factor
                        followup_z = batch['followup_latent'].to(DEVICE)  * scale_factor
                        context    = batch['context'].to(DEVICE)
                        starting_a = batch['starting_age'].to(DEVICE)

                        n = starting_z.shape[0] 

                        with autocast(enabled=True):

                            concatenating_age      = starting_a.view(n, 1, 1, 1, 1).expand(n, 1, *starting_z.shape[-3:])
                            controlnet_condition   = torch.cat([ starting_z, concatenating_age ], dim=1)

                            noise = torch.randn_like(followup_z).to(DEVICE)
                            timesteps = torch.randint(0, scheduler.num_train_timesteps, (n,), device=DEVICE).long()
                            images_noised = scheduler.add_noise(followup_z, noise=noise, timesteps=timesteps)

                            down_h, mid_h = controlnet(
                                x=images_noised.float(), 
                                timesteps=timesteps, 
                                context=context.float(),
                                controlnet_cond=controlnet_condition.float()
                            )

                            noise_pred = diffusion(
                                x=images_noised.float(), 
                                timesteps=timesteps, 
                                context=context.float(), 
                                down_block_additional_residuals=down_h,
                                mid_block_additional_residual=mid_h
                            )

                            loss = F.mse_loss(noise_pred.float(), noise.float())

                    if mode == 'train':
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    
                    #-------------------------------
                    # Iteration end
                    writer.add_scalar(f'{mode}/batch-mse', loss.item(), global_counter[mode])
                    epoch_loss += loss.item()
                    progress_bar.set_postfix({"loss": epoch_loss / (step + 1)})
                    global_counter[mode] += 1

                # Epoch loss
                epoch_loss = epoch_loss / len(loader)
                writer.add_scalar(f'{mode}/epoch-mse', epoch_loss, epoch)
                
                # ✅ 改进的可视化逻辑（添加错误处理）
                if not args.disable_viz:
                    try:
                        images_to_tensorboard(
                            writer=writer,
                            epoch=epoch,
                            mode=mode, 
                            autoencoder=autoencoder, 
                            diffusion=diffusion, 
                            controlnet=controlnet,
                            dataset=datasets[mode], 
                            scale_factor=scale_factor
                        )
                    except Exception as e:
                        print(f"Visualization failed for epoch {epoch}, mode {mode}: {e}")
                        print("Continuing without visualization...")

            # ========================================================================
            # ✅ 新增：定期保存生成的图像
            # ========================================================================
            if epoch % args.save_interval == 0 or epoch == args.n_epochs - 1:
                print(f"\n{'=' * 60}")
                print(f"Epoch {epoch}: Saving generated samples...")
                print(f"{'=' * 60}")
                
                try:
                    save_generation_samples_in_batches(
                        autoencoder=autoencoder,
                        diffusion=diffusion,
                        controlnet=controlnet,
                        fixed_contexts=fixed_contexts,
                        epoch=epoch,
                        output_dir=args.output_dir,
                        device=DEVICE,
                        scale_factor=scale_factor,
                        mini_batch_size=args.gen_batch_size
                    )
                except Exception as e:
                    print(f"✗ Failed to save generated samples: {e}")
                    import traceback
                    traceback.print_exc()

            # ✅ 改进的模型保存逻辑
            if epoch > 2:  # 保持原有的逻辑，从epoch 3开始保存
                savepath = os.path.join(args.output_dir, f'cnet-ep-{epoch}.pth')
                torch.save(controlnet.state_dict(), savepath)
                print(f"✓ Model checkpoint saved for epoch {epoch}\n")
            
            # 定期清理GPU缓存
            if epoch % 10 == 0:
                torch.cuda.empty_cache()
                
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # 清理资源
        cleanup_resources()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Training completed/terminated, resources cleaned up")
        
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    print(f"Generated samples saved to: {os.path.join(args.output_dir, 'generations')}")
    print(f"Model checkpoints saved to: {args.output_dir}")