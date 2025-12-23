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
import nibabel as nib
import numpy as np
# --- Modified: added fo quantitative analysis ---
from scipy.stats import pearsonr
from scipy import ndimage
# ------------------------------------------------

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
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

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

# ---- Modified: change csv str type into float type
def concat_covariates(_dict):
    """
    Provide context for cross-attention layers and concatenate the
    covariates in the channel dimension.
    """
    # 将所有值转换为float，处理可能的字符串或其他类型
    values = []
    for c in const.CONDITIONING_VARIABLES:
        val = _dict[c]
        # 如果是字符串，尝试转换为float
        if isinstance(val, str):
            try:
                val = float(val)
            except ValueError:
                print(f"Warning: Cannot convert '{c}' value '{val}' to float, using 0.0")
                val = 0.0
        values.append(float(val))
    
    _dict['context'] = torch.tensor(values, dtype=torch.float32).unsqueeze(0)
    return _dict
# def concat_covariates(_dict):
#     """
#     Provide context for cross-attention layers and concatenate the
#     covariates in the channel dimension.
#     """
#     _dict['context'] = torch.tensor([ _dict[c] for c in const.CONDITIONING_VARIABLES ]).unsqueeze(0)
#     return _dict
# ---- End of modified concat_covariates ----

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
            # ---- Modified: add new contexts ----
            # context = torch.tensor([[
            #     (torch.randint(18, 100, (1,)) - const.AGE_MIN) / const.AGE_DELTA,  # age
            #     (torch.randint(0, 2,   (1,)) - const.SEX_MIN) / const.SEX_DELTA,  # sex
            #     (torch.randint(0, 2,   (1,)) - const.DIA_MIN) / const.DIA_DELTA,  # diagnosis
            #     torch.rand(1),  # hematoma
            #     (torch.randint(0, 2, (1,)) - const.IV_MIN) / const.IV_DELTA,  # intraventricular
            #     (torch.randint(0, 2, (1,)) - const.HE_MIN) / const.HE_DELTA,  # hematoma_expansion
            #     (torch.rand(1) * (const.MLS_MAX - const.MLS_MIN) - const.MLS_MIN) / const.MLS_DELTA,  # midline_shift
            #     (torch.randint(1, 4, (1,)) - const.HEL_MIN) / const.HEL_DELTA,  # he_location
            # ]])

            context = torch.tensor([[
                # ===== 原有 8 个变量 =====
                (torch.randint(18, 100, (1,)) - const.AGE_MIN) / const.AGE_DELTA,  # age (索引 0)
                (torch.randint(0, 2,   (1,)) - const.SEX_MIN) / const.SEX_DELTA,  # sex (索引 1)
                (torch.randint(0, 2,   (1,)) - const.DIA_MIN) / const.DIA_DELTA,  # diagnosis (索引 2)
                torch.rand(1),  # hematoma (索引 3)
                (torch.randint(0, 2, (1,)) - const.IV_MIN) / const.IV_DELTA,  # intraventricular (索引 4)
                (torch.randint(0, 2, (1,)) - const.HE_MIN) / const.HE_DELTA,  # hematoma_expansion (索引 5)
                (torch.rand(1) * (const.MLS_MAX - const.MLS_MIN) - const.MLS_MIN) / const.MLS_DELTA,  # midline_shift (索引 6)
                (torch.randint(1, 4, (1,)) - const.HEL_MIN) / const.HEL_DELTA,  # he_location (索引 7)
                
                # ===== 新增 3 个时间类变量 =====
                (torch.rand(1) * const.HEADACHE_MAX) / const.HEADACHE_DELTA,  # headache hours (索引 8, 0-8760)
                (torch.rand(1) * const.VOMITING_MAX) / const.VOMITING_DELTA,  # vomiting hours (索引 9, 0-2160)
                (torch.rand(1) * const.COMA_MAX) / const.COMA_DELTA,  # coma hours (索引 10, 0-2160)
                
                # ===== 新增 10 个病史类变量（均为二分类 0/1）=====
                (torch.randint(0, 2, (1,)) - const.HISTORY_ICH_MIN) / const.HISTORY_ICH_DELTA,  # history_ich (索引 11)
                (torch.randint(0, 2, (1,)) - const.HISTORY_STROKE_MIN) / const.HISTORY_STROKE_DELTA,  # history_stroke (索引 12)
                (torch.randint(0, 2, (1,)) - const.HISTORY_HYPERTENSION_MIN) / const.HISTORY_HYPERTENSION_DELTA,  # history_hypertension (索引 13)
                (torch.randint(0, 2, (1,)) - const.HISTORY_DIABETES_MIN) / const.HISTORY_DIABETES_DELTA,  # history_diabetes (索引 14)
                (torch.randint(0, 2, (1,)) - const.HISTORY_HYPERLIPIDEMIA_MIN) / const.HISTORY_HYPERLIPIDEMIA_DELTA,  # history_hyperlipidemia (索引 15)
                (torch.randint(0, 2, (1,)) - const.HISTORY_CHD_MIN) / const.HISTORY_CHD_DELTA,  # history_chd (索引 16)
                (torch.randint(0, 2, (1,)) - const.HISTORY_HEART_FAILURE_MIN) / const.HISTORY_HEART_FAILURE_DELTA,  # history_heart_failure (索引 17)
                (torch.randint(0, 2, (1,)) - const.HISTORY_ARRHYTHMIA_MIN) / const.HISTORY_ARRHYTHMIA_DELTA,  # history_arrhythmia (索引 18)
                (torch.randint(0, 2, (1,)) - const.ANTICOAGULANT_MIN) / const.ANTICOAGULANT_DELTA,  # anticoagulant (索引 19)
                (torch.randint(0, 2, (1,)) - const.ANTIPLATELET_MIN) / const.ANTIPLATELET_DELTA,  # antiplatelet (索引 20)
            ]])
            # ---- End of modified context ----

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


# ========================================================================
# ✅ 新增功能1: 选择固定上下文（修复后的版本）
# ========================================================================
def select_fixed_contexts_from_dataset(dataset, num_samples=40):
    """
    从数据集中选择真实患者的条件作为固定上下文
    
    关键修复：正确处理 context 的 [1, 4] 形状
    """
    fixed_contexts = []
    seen_patients = set()
    
    print(f"Scanning dataset to select {num_samples} unique patients...")
    
    for i in range(len(dataset)):
        if len(fixed_contexts) >= num_samples:
            break
        
        try:
            sample = dataset[i]
            
            if 'context' in sample:
                context = sample['context']  # shape: [1, 4]
                
                # 提取患者ID
                patient_id = None
                if 'latent_path' in sample:
                    path = sample['latent_path']
                    filename = os.path.basename(path)
                    patient_id = filename.split('-')[0]
                
                # 去重检查
                if patient_id is None or patient_id not in seen_patients:
                    
                # ---- Modified: add new contexts ----
                    # # ✅ 关键修复：正确处理2D context张量
                    # if isinstance(context, torch.Tensor):
                    #     # context 形状是 [1, 4]，需要正确索引
                    #     # 方法1：使用2D索引
                    #     age_norm = context[0, 0].item()  # [行0, 列0]
                    #     sex_norm = context[0, 1].item()  # [行0, 列1]
                    #     dia_norm = context[0, 2].item()  # [行0, 列2]
                    #     hem_norm = context[0, 3].item()
                    #     iv_norm = context[0, 4].item()
                    #     he_norm = context[0, 5].item()
                    #     mls_norm = context[0, 6].item()
                    #     hel_norm = context[0, 7].item()
                    # else:
                    #     # 如果不是张量（理论上不会到这里）
                    #     age_norm = context[0]
                    #     sex_norm = context[1]
                    #     dia_norm = context[2]
                    #     hem_norm = context[3]
                    #     iv_norm = context[4]
                    #     he_norm = context[5]
                    #     mls_norm = context[6]
                    #     hel_norm = context[7]
                    if isinstance(context, torch.Tensor):
                        # ===== 原有 8 个变量 =====
                        age_norm = context[0, 0].item()
                        sex_norm = context[0, 1].item()
                        dia_norm = context[0, 2].item()
                        hem_norm = context[0, 3].item()
                        iv_norm = context[0, 4].item()
                        he_norm = context[0, 5].item()
                        mls_norm = context[0, 6].item()
                        hel_norm = context[0, 7].item()
                        
                        # ===== 新增 3 个时间类变量 =====
                        headache_norm = context[0, 8].item()
                        vomiting_norm = context[0, 9].item()
                        coma_norm = context[0, 10].item()
                        
                        # ===== 新增 10 个病史类变量 =====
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
                    else:
                        # 如果不是张量（理论上不会到这里）
                        age_norm = context[0]
                        sex_norm = context[1]
                        dia_norm = context[2]
                        hem_norm = context[3]
                        iv_norm = context[4]
                        he_norm = context[5]
                        mls_norm = context[6]
                        hel_norm = context[7]
                        
                        # 新增变量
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


                    # # 反标准化得到原始值
                    # age = int(age_norm * const.AGE_DELTA + const.AGE_MIN)
                    # sex = int(sex_norm * const.SEX_DELTA + const.SEX_MIN)
                    # diagnosis = int(dia_norm * const.DIA_DELTA + const.DIA_MIN)
                    # hematoma = hem_norm
                    # intraventricular = int(iv_norm * const.IV_DELTA + const.IV_MIN)
                    # hematoma_expansion = int(he_norm * const.HE_DELTA + const.HE_MIN)
                    # midline_shift = mls_norm * const.MLS_DELTA + const.MLS_MIN
                    # he_location = int(hel_norm * const.HEL_DELTA + const.HEL_MIN)

                    # ===== 反标准化得到原始值 =====
                    # 原有变量
                    age = int(age_norm * const.AGE_DELTA + const.AGE_MIN)
                    sex = int(sex_norm * const.SEX_DELTA + const.SEX_MIN)
                    diagnosis = int(dia_norm * const.DIA_DELTA + const.DIA_MIN)
                    hematoma = hem_norm  # 保持浮点数
                    intraventricular = int(iv_norm * const.IV_DELTA + const.IV_MIN)
                    hematoma_expansion = int(he_norm * const.HE_DELTA + const.HE_MIN)
                    midline_shift = mls_norm * const.MLS_DELTA + const.MLS_MIN  # 保持浮点数
                    he_location = int(hel_norm * const.HEL_DELTA + const.HEL_MIN)

                    # 新增时间类变量（保留 1 位小数）
                    headache = round(headache_norm * const.HEADACHE_DELTA + const.HEADACHE_MIN, 1)
                    vomiting = round(vomiting_norm * const.VOMITING_DELTA + const.VOMITING_MIN, 1)
                    coma = round(coma_norm * const.COMA_DELTA + const.COMA_MIN, 1)

                    # 新增病史类变量（二分类转为整数）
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


                    # 保存上下文信息
                    # ✅ 重要：保持context的原始形状 [1, 4]，因为生成时需要这个形状
                    # fixed_contexts.append({
                    #     'index': len(fixed_contexts),
                    #     'dataset_index': i,
                    #     'patient_id': patient_id if patient_id else f'sample_{i}',
                    #     'context': context.clone() if isinstance(context, torch.Tensor) else torch.tensor(context).unsqueeze(0),
                    #     'age': age,
                    #     'sex': sex,
                    #     'diagnosis': diagnosis,
                    #     'hematoma': hematoma,
                    #     "intraventricular": intraventricular,
                    #     "hematoma_expansion": hematoma_expansion,
                    #     "midline_shift": midline_shift,
                    #     "he_location": he_location,
                    # })
                    fixed_contexts.append({
                        'index': len(fixed_contexts),
                        'dataset_index': i,
                        'patient_id': patient_id if patient_id else f'sample_{i}',
                        'context': context.clone() if isinstance(context, torch.Tensor) else torch.tensor(context).unsqueeze(0),
                        
                        # ===== 原有变量 =====
                        'age': age,
                        'sex': sex,
                        'diagnosis': diagnosis,
                        'hematoma': hematoma,
                        'intraventricular': intraventricular,
                        'hematoma_expansion': hematoma_expansion,
                        'midline_shift': midline_shift,
                        'he_location': he_location,
                        
                        # ===== 新增时间类变量 =====
                        'headache': headache,
                        'vomiting': vomiting,
                        'coma': coma,
                        
                        # ===== 新增病史类变量 =====
                        'history_ich': history_ich,
                        'history_stroke': history_stroke,
                        'history_hypertension': history_hypertension,
                        'history_diabetes': history_diabetes,
                        'history_hyperlipidemia': history_hyperlipidemia,
                        'history_chd': history_chd,
                        'history_heart_failure': history_heart_failure,
                        'history_arrhythmia': history_arrhythmia,
                        'anticoagulant': anticoagulant,
                        'antiplatelet': antiplatelet,
                    })
                # ---- End of modified saving ----
                    
                    if patient_id:
                        seen_patients.add(patient_id)
                    
                # ---- Modified: print all context info ----
                    # print(f"Selected {patient_id if patient_id else f'sample_{i}'}: "
                    #       f"age={age}, sex={sex}, diagnosis={diagnosis}, hematoma={hematoma}, intraventricular={intraventricular},\
                    #       hematoma_expansion={hematoma_expansion}, midline_shift={midline_shift}, he_location={he_location}")
                    print(f"Selected {patient_id if patient_id else f'sample_{i}'}: "
                        f"age={age}, sex={sex}, diagnosis={diagnosis}, hematoma={hematoma:.2f}, "
                        f"iv={intraventricular}, he={hematoma_expansion}, mls={midline_shift:.2f}, hel={he_location}, "
                        f"headache={headache:.1f}h, vomiting={vomiting:.1f}h, coma={coma:.1f}h, "
                        f"ich_hist={history_ich}, stroke_hist={history_stroke}, htn={history_hypertension}, "
                        f"dm={history_diabetes}, lipid={history_hyperlipidemia}, chd={history_chd}, "
                        f"hf={history_heart_failure}, arrhythmia={history_arrhythmia}, "
                        f"anticoag={anticoagulant}, antiplate={antiplatelet}")
                # ---- End of modified print ----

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
# ✅ 新增功能3: 分批生成并保存样本
# ========================================================================
def save_generation_samples_in_batches(autoencoder, diffusion, fixed_contexts, 
                                       epoch, output_dir, device, scale_factor,
                                       mini_batch_size=4):
    """
    使用固定的患者条件，分批生成图像并保存
    
    关键点：
    1. context 的形状已经是 [1, 4]，不需要再 unsqueeze
    2. 分批处理避免OOM
    3. 每批后清理GPU内存
    """
    autoencoder.eval()
    diffusion.eval()
    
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
                    # ✅ 关键：context已经是[1, 4]，直接使用，不需要unsqueeze
                    context = ctx_info['context'].to(device)
                    
                    # 生成图像
                    generated_image = sample_using_diffusion(
                        autoencoder=autoencoder,
                        diffusion=diffusion,
                        context=context,
                        device=device,
                        scale_factor=scale_factor
                    )
                    
                    # 移到CPU
                    generated_image = generated_image.cpu().float()
                    
                    # 构建文件名
                # --- Modified: add new context info ---
                    # patient_id = ctx_info['patient_id']
                    # sample_name = (f'{patient_id}_'
                    #                f'age{ctx_info["age"]}_'
                    #                f'sex{ctx_info["sex"]}_'
                    #                f'diagnosis{ctx_info["diagnosis"]}_'
                    #                f'hematoma{ctx_info["hematoma"]}_'
                    #                f'intraventricular{ctx_info["intraventricular"]}_'
                    #                f'hematoma_expansion{ctx_info["hematoma_expansion"]}_'
                    #                f'midline_shift{ctx_info["midline_shift"]}_'
                    #                f'he_location{ctx_info["he_location"]}')
                    # 构建文件名
                    patient_id = ctx_info['patient_id']
                    sample_name = (f'{patient_id}_'
                                f'age{ctx_info["age"]}_'
                                f'hem{ctx_info["hematoma"]:.2f}_'
                                f'coma{ctx_info["coma"]:.1f}h_'
                                f'ich{ctx_info["history_ich"]}_'
                                f'stroke{ctx_info["history_stroke"]}')

                    # 保存为NIfTI
                    save_nifti_generation(
                        generated_image,
                        os.path.join(save_dir, f'{sample_name}_generated.nii.gz')
                    )

                    # 保存完整元数据到 JSON
                    import json
                    metadata = {k: (float(v) if isinstance(v, (torch.Tensor, np.ndarray)) else v) 
                                for k, v in ctx_info.items() if k != 'context'}
                    with open(os.path.join(save_dir, f'{sample_name}_metadata.json'), 'w') as f:
                        json.dump(metadata, f, indent=2)

                    print(f"Saved {sample_name}_generated: shape {tuple(generated_image.shape)}")


                    # # 保存为NIfTI
                    # save_nifti_generation(
                    #     generated_image,
                    #     os.path.join(save_dir, f'{sample_name}_generated.nii.gz')
                    # )
                    
                    # print(f"Saved {sample_name}_generated: shape {tuple(generated_image.shape)}")
                    total_saved += 1
                # --- End of modified saving ---
                    # 清理内存
                    del generated_image, context
                    
                except Exception as e:
                    print(f"Error generating sample {ctx_info['index']}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            # 每批后清理GPU缓存
            torch.cuda.empty_cache()
    
    # 恢复模型状态
    diffusion.train()
    autoencoder.eval()
    
    print(f"\n✓ Saved {total_saved} generated samples for epoch {epoch}\n")




# ========================================================================
# 主程序
# ========================================================================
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
    
    # 数据预处理（与原版完全相同）
    npz_reader = NumpyReader(npz_keys=['data'])
    transforms_fn = transforms.Compose([
        transforms.CopyItemsD(keys=['latent_path'], names=['latent']),
        transforms.LoadImageD(keys=['latent'], reader=npz_reader),
        transforms.EnsureChannelFirstD(keys=['latent'], channel_dim=0), 
        transforms.DivisiblePadD(keys=['latent'], k=4, mode='constant'),
        transforms.Lambda(func=concat_covariates)
    ])

    # 加载数据集（与原版完全相同）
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
    
    # 初始化模型（与原版完全相同）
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
    
    # 计算scale_factor（与原版完全相同）
    with torch.no_grad():
        with autocast(enabled=True):
            z = trainset[0]['latent']

    scale_factor = 1 / torch.std(z)
    print(f"Scaling factor set to {scale_factor}")

    # --- Modified: initialize conditioning weights for different conditions ---
    condition_weights = torch.tensor(const.CONDITION_WEIGHTS, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    print(f"Condition weights: {const.CONDITION_WEIGHTS}")
    # -----------------------------------------------------------------------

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
        fixed_contexts=fixed_contexts,
        epoch=-1,
        output_dir=args.output_dir,
        device=DEVICE,
        scale_factor=scale_factor,
        mini_batch_size=args.gen_batch_size
    )

    # 训练循环（与原版相同）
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
                diffusion.train() if mode == 'train' else diffusion.eval()
                epoch_loss = 0
                progress_bar = tqdm(enumerate(loader), total=len(loader))
                progress_bar.set_description(f"Epoch {epoch}")
                
                for step, batch in progress_bar:
                                
                    with autocast(enabled=True):    
                            
                        if mode == 'train': optimizer.zero_grad(set_to_none=True)
                        latents = batch['latent'].to(DEVICE) * scale_factor
                        context = batch['context'].to(DEVICE)

                        # ---- Modified: added conditioning weights ----
                        context = context * condition_weights
                        # ----------------------------------------------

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

                # 可视化（与原版相同）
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

            # 保存模型（与原版相同）
            savepath = os.path.join(args.output_dir, f'unet-ep-{epoch}.pth')
            torch.save(diffusion.state_dict(), savepath)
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