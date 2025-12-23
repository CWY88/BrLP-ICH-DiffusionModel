import os
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import sys

def extract_loss_from_tensorboard(log_dir='.'):
    """
    从 TensorBoard 日志文件中提取损失数据
    支持当前目录中的事件文件（优化版本）
    """
    print(f"Reading TensorBoard logs from: {log_dir}")
    
    if not os.path.exists(log_dir):
        print(f"✗ Error: Directory not found: {log_dir}")
        return None
    
    # 列出目录中的事件文件
    event_files = [f for f in os.listdir(log_dir) if f.startswith('events.out')]
    if not event_files:
        print(f"✗ No event files found in {log_dir}")
        return None
    
    print(f"Found {len(event_files)} event file(s):")
    for f in event_files:
        print(f"  - {f}")
    
    # 创建 EventAccumulator 对象
    # 使用最小的size_guidance来加快加载速度
    print("\n⏳ Loading event files... (this may take a minute)")
    print("  ", end="", flush=True)
    
    size_guidance = {
        'compressedHistograms': 0,
        'images': 0,
        'audio': 0,
        'scalars': 0,  # 0 表示不限制
        'histograms': 0,
    }
    
    try:
        ea = EventAccumulator(log_dir, size_guidance=size_guidance)
        print("Reloading... ", end="", flush=True)
        ea.Reload()
        print("Done!")
    except Exception as e:
        print(f"\n✗ Error loading events: {e}")
        return None
    
    # 获取所有可用的标量标签
    try:
        tags = ea.Tags()
        print(f"\nAvailable data types: {list(tags.keys())}")
        
        scalars = tags.get('scalars', [])
        if not scalars:
            print(f"✗ No scalar data found!")
            return None
        
        print(f"\nFound {len(scalars)} scalar metrics:")
        for scalar in scalars:
            print(f"  - {scalar}")
    except Exception as e:
        print(f"✗ Error reading tags: {e}")
        return None
    
    # 提取所有标量数据
    loss_data = {}
    print(f"\n⏳ Extracting {len(scalars)} metrics...")
    
    for idx, scalar in enumerate(scalars):
        sys.stdout.write(f"\r  [{idx+1}/{len(scalars)}] {scalar:<50}")
        sys.stdout.flush()
        
        try:
            events = ea.Scalars(scalar)
            steps = np.array([event.step for event in events])
            values = np.array([event.value for event in events])
            loss_data[scalar] = {'steps': steps, 'values': values}
        except Exception as e:
            print(f"\n  ✗ Error reading {scalar}: {e}")
            continue
    
    print(f"\n✓ Successfully extracted {len(loss_data)} metrics\n")
    
    return loss_data

def plot_losses(loss_data, output_dir='.'):
    """
    绘制损失曲线 - 详细模式（4个子图）
    """
    print("Generating detailed plot (4 subplots)...")
    
    # 分类损失
    generator_losses = {}
    discriminator_losses = {}
    
    for key, data in loss_data.items():
        if 'Generator' in key:
            generator_losses[key] = data
        elif 'Discriminator' in key:
            discriminator_losses[key] = data
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Losses Over Time', fontsize=16, fontweight='bold')
    
    # 1. 所有生成器损失
    ax = axes[0, 0]
    if generator_losses:
        for key, data in sorted(generator_losses.items()):
            ax.plot(data['steps'], data['values'], label=key.replace('Generator/', ''), marker='o', markersize=2, alpha=0.8)
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.set_title('Generator Losses')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No Generator losses', ha='center', va='center', fontsize=12)
    
    # 2. 判别器损失
    ax = axes[0, 1]
    if discriminator_losses:
        for key, data in sorted(discriminator_losses.items()):
            ax.plot(data['steps'], data['values'], label=key.replace('Discriminator/', ''), marker='o', markersize=2, alpha=0.8)
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.set_title('Discriminator Losses')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No Discriminator losses', ha='center', va='center', fontsize=12)
    
    # 3. 重建损失和感知损失对比
    ax = axes[1, 0]
    has_loss = False
    if 'Generator/reconstruction_loss' in loss_data:
        data = loss_data['Generator/reconstruction_loss']
        ax.plot(data['steps'], data['values'], label='Reconstruction Loss', marker='o', markersize=2, alpha=0.8)
        has_loss = True
    if 'Generator/perceptual_loss' in loss_data:
        data = loss_data['Generator/perceptual_loss']
        ax.plot(data['steps'], data['values'], label='Perceptual Loss', marker='o', markersize=2, alpha=0.8)
        has_loss = True
    if has_loss:
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.set_title('Reconstruction vs Perceptual Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No Reconstruction/Perceptual losses', ha='center', va='center', fontsize=12)
    
    # 4. KL正则化和对抗损失
    ax = axes[1, 1]
    has_loss = False
    if 'Generator/kl_regularization' in loss_data:
        data = loss_data['Generator/kl_regularization']
        ax.plot(data['steps'], data['values'], label='KL Regularization', marker='o', markersize=2, alpha=0.8)
        has_loss = True
    if 'Generator/adverarial_loss' in loss_data:
        data = loss_data['Generator/adverarial_loss']
        ax.plot(data['steps'], data['values'], label='Adversarial Loss', marker='o', markersize=2, alpha=0.8)
        has_loss = True
    if has_loss:
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.set_title('KL Regularization vs Adversarial Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No KL/Adversarial losses', ha='center', va='center', fontsize=12)
    
    plt.tight_layout()
    
    # 保存图表
    output_path = os.path.join(output_dir, 'losses_detailed.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Detailed plot saved to: {output_path}")
    plt.close()

def plot_all_losses_combined(loss_data, output_dir='.'):
    """
    绘制所有损失在一个图表中的对比
    """
    print("Generating combined plot (all losses in one figure)...")
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for key, data in sorted(loss_data.items()):
        ax.plot(data['steps'], data['values'], label=key, marker='o', markersize=2, alpha=0.7)
    
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('All Training Losses', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'all_losses_combined.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Combined plot saved to: {output_path}")
    plt.close()

def main():
    # 直接使用当前目录
    log_dir = '.'
    output_dir = '.'
    
    print("="*60)
    print("TensorBoard Loss Plotting Tool (Optimized)")
    print("="*60)
    print()
    
    # 提取损失数据
    loss_data = extract_loss_from_tensorboard(log_dir)
    
    if not loss_data:
        print("✗ No loss data found!")
        return
    
    print("\n" + "="*60)
    print("Generating plots...")
    print("="*60)
    
    # 绘制详细图表
    plot_losses(loss_data, output_dir)
    
    # 绘制组合图表
    plot_all_losses_combined(loss_data, output_dir)
    
    print("\n" + "="*60)
    print("✓ All plots generated successfully!")
    print("="*60)
    print(f"  - losses_detailed.png")
    print(f"  - all_losses_combined.png")
    print()

if __name__ == '__main__':
    main()