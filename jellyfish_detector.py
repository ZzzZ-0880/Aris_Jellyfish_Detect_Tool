"""
声呐水母目标检测、统计与可视化工具
Sonar Jellyfish Detection, Statistics and Visualization Tool

功能说明：
1. 从声呐原始数据中检测水母目标（斜线轨迹）
2. 背景减除 + 局部归一化 + 方向滤波
3. 自适应阈值 + 形态学处理
4. 自动检测水底线
5. 目标统计（数量、面积、深度分布等）
6. 输出二值化图像和原图叠加图

作者：Claude AI
日期：2025-07
用途：水母声呐探测数据处理
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter
from skimage.morphology import remove_small_objects
from skimage.measure import label, regionprops, find_contours
import os
import argparse
from datetime import datetime


# ============================================================================
#                              参数配置类
# ============================================================================
class DetectionParams:
    """检测参数配置类 - 所有可调参数集中在此"""
    
    # ---------- 背景估计参数 ----------
    BACKGROUND_WINDOW = 151       # 背景估计窗口大小（帧数方向），越大越平滑
    
    # ---------- 水体范围参数 ----------
    WATER_START = 60              # 水体开始位置（排除水面反射）
    WATER_END = 1200              # 水体结束位置（排除水底）
    VALID_REGION_TOP = 0          # 上有效区域边界（默认0，数据质量差时可手动设置）
    
    # ---------- 平滑参数 ----------
    SMOOTH_SIGMA = (0.6, 1.2)     # 高斯平滑参数 (帧方向, 采样方向)
    
    # ---------- 局部归一化参数 ----------
    LOCAL_BLOCK_SIZE = (51, 25)   # 局部归一化块大小 (帧方向, 采样方向)
    
    # ---------- 线条检测参数 ----------
    LINE_KERNEL_LENGTH = 13       # 线条检测核半径
    LINE_ANGLES = [30, 40, 50, 60, 120, 130, 140, 150]  # 检测角度列表
    
    # ---------- 阈值参数 ----------
    THRESHOLD_PERCENTILE = 98     # 阈值百分位数（越高越严格，范围0-100）
    
    # ---------- 形态学参数 ----------
    MIN_OBJECT_SIZE = 70          # 最小目标像素数
    MIN_ASPECT_RATIO = 1.5        # 最小长宽比（越高要求越细长）
    
    # ---------- 水底检测参数 ----------
    BOTTOM_MIN_DEPTH = 200        # 水底最小深度（排除水面噪声）
    BOTTOM_INTENSITY_PERCENTILE = 85  # 水底亮度百分位阈值
    BOTTOM_SMOOTH_WINDOW = 31     # 水底线平滑窗口（减小以保留起伏）
    BOTTOM_SAFETY_MARGIN = 40     # 水底安全边距（往上偏移，确保完全排除水底）
    
    # ---------- 可视化参数 ----------
    CONTOUR_COLOR = 'red'         # 轮廓颜色
    CONTOUR_LINEWIDTH = 1.5       # 轮廓线宽
    CENTROID_COLOR = 'yellow'     # 质心标记颜色
    CENTROID_SIZE = 4             # 质心标记大小
    BOTTOM_LINE_COLOR = 'cyan'    # 水底线颜色
    BOTTOM_LINE_WIDTH = 2         # 水底线宽度


# ============================================================================
#                              核心检测函数
# ============================================================================
def create_oriented_kernel(length, angle_deg):
    """
    创建方向滤波核
    
    Args:
        length: 核半径
        angle_deg: 角度（度）
        
    Returns:
        归一化的方向滤波核
    """
    angle_rad = np.deg2rad(angle_deg)
    size = length * 2 + 1
    kernel = np.zeros((size, size))
    center = length
    
    for i in range(-length, length + 1):
        x = int(center + i * np.cos(angle_rad))
        y = int(center + i * np.sin(angle_rad))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1
    
    if kernel.sum() > 0:
        kernel = kernel / kernel.sum()
    return kernel


def estimate_background(data, window_size):
    """
    估计时变背景
    
    Args:
        data: 原始数据矩阵
        window_size: 滑动窗口大小
        
    Returns:
        背景估计矩阵
    """
    background = np.zeros_like(data)
    for col in range(data.shape[1]):
        background[:, col] = median_filter(data[:, col], size=window_size)
    return background


def local_normalize(data, block_size):
    """
    局部自适应归一化（Z-score）
    
    Args:
        data: 输入数据
        block_size: 局部块大小
        
    Returns:
        归一化后的数据
    """
    local_mean = uniform_filter(data, size=block_size)
    local_sq_mean = uniform_filter(data ** 2, size=block_size)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean ** 2, 0.5))
    z_score = (data - local_mean) / local_std
    return z_score


def direction_filter(data, kernel_length, angles):
    """
    多方向滤波检测斜线
    
    Args:
        data: 输入数据
        kernel_length: 核半径
        angles: 检测角度列表
        
    Returns:
        最大方向响应
    """
    line_responses = []
    for angle in angles:
        kernel = create_oriented_kernel(kernel_length, angle)
        response = ndimage.convolve(data, kernel, mode='constant')
        line_responses.append(response)
    
    max_response = np.max(np.array(line_responses), axis=0)
    return max_response


def morphological_processing(binary, min_size, min_aspect_ratio):
    """
    形态学后处理
    
    Args:
        binary: 二值图像
        min_size: 最小目标大小
        min_aspect_ratio: 最小长宽比
        
    Returns:
        处理后的二值图像
    """
    # 腐蚀去噪
    binary_clean = ndimage.binary_erosion(binary, iterations=1)
    
    # 沿对角方向膨胀连接
    struct_diag1 = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=bool)
    struct_diag2 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
    
    binary_clean = ndimage.binary_dilation(binary_clean, structure=struct_diag1, iterations=2)
    binary_clean = ndimage.binary_dilation(binary_clean, structure=struct_diag2, iterations=2)
    
    # 去除小目标
    binary_clean = remove_small_objects(binary_clean, min_size=min_size)
    
    # 形状过滤
    labeled = label(binary_clean)
    props = regionprops(labeled)
    
    binary_filtered = np.zeros_like(binary_clean)
    for prop in props:
        aspect_ratio = prop.major_axis_length / (prop.minor_axis_length + 1e-6)
        if aspect_ratio > min_aspect_ratio and prop.area > 20:
            binary_filtered[labeled == prop.label] = True
        elif prop.area > 100:  # 较大目标放宽条件
            binary_filtered[labeled == prop.label] = True
    
    # 闭运算填充
    binary_final = ndimage.binary_closing(binary_filtered, iterations=1)
    
    return binary_final


def detect_bottom_line(data, min_depth, intensity_percentile, smooth_window):
    """
    自动检测水底线 - 找到水底高亮区域的【上边界】
    
    改进策略：
    1. 先找到每帧中最下方的高亮连续区域（真正的水底）
    2. 从该区域往上找边界
    3. 跳过水面区域（min_depth以上）
    
    Args:
        data: 原始数据 (帧数 x 采样点数)
        min_depth: 最小深度（排除水面噪声）
        intensity_percentile: 水底亮度百分位阈值
        smooth_window: 平滑窗口
        
    Returns:
        平滑后的水底线位置数组
    """
    num_frames, num_samples = data.shape
    bottom_positions = []
    
    # 计算水底区域的亮度阈值
    # 使用最后 20% 的数据来估计水底亮度
    bottom_region_start = int(num_samples * 0.8)
    bottom_region_data = data[:, bottom_region_start:]
    
    # 水底通常是最亮的区域，使用高百分位作为阈值
    bottom_threshold = np.percentile(bottom_region_data, intensity_percentile)
    
    # 计算"正常水体"的亮度范围（排除顶部和底部）
    water_start = min(min_depth, int(num_samples * 0.1))
    water_end = int(num_samples * 0.7)  # 只取到 70% 位置，排除水底区域
    water_region = data[:, water_start:water_end]
    water_mean = np.mean(water_region)
    water_std = np.std(water_region)
    
    # 水底边界阈值：比正常水体显著亮
    edge_threshold = max(bottom_threshold * 0.7, water_mean + 2.0 * water_std)
    
    print(f"  水底检测: 采样点数={num_samples}, 水底亮度阈值={bottom_threshold:.1f}, 边界阈值={edge_threshold:.1f}")
    
    for frame_idx in range(num_frames):
        frame_data = data[frame_idx, :]
        
        # 平滑处理
        smoothed = gaussian_filter(frame_data.astype(float), sigma=5)
        
        # 方法：从底部往上找，找到水底高亮区域的上边界
        # 先确认底部确实有高亮区域
        bottom_check_region = smoothed[bottom_region_start:]
        if np.max(bottom_check_region) > edge_threshold:
            # 从最底部往上扫描，找到亮度下降到阈值以下的位置
            # 这就是水底的上边界
            for idx in range(num_samples - 1, min_depth, -1):
                if smoothed[idx] > edge_threshold:
                    # 找到水底高亮区域，继续往上找边界
                    for upper_idx in range(idx, min_depth, -1):
                        if smoothed[upper_idx] < edge_threshold:
                            bottom_pos = upper_idx
                            break
                    else:
                        bottom_pos = min_depth
                    break
            else:
                # 没找到，使用默认值
                bottom_pos = int(num_samples * 0.9)
        else:
            # 底部没有明显高亮，使用梯度方法
            gradient = np.gradient(smoothed)
            # 只在下半部分找
            lower_half = int(num_samples * 0.5)
            gradient_lower = gradient[lower_half:]
            # 找最大正梯度（亮度增加最快的位置）
            max_grad_idx = np.argmax(gradient_lower)
            bottom_pos = lower_half + max_grad_idx
        
        # 确保在有效范围内
        bottom_pos = max(min_depth, min(bottom_pos, num_samples - 1))
        bottom_positions.append(bottom_pos)
    
    bottom_positions = np.array(bottom_positions)
    
    # 异常值处理
    median_pos = np.median(bottom_positions)
    std_pos = np.std(bottom_positions)
    
    if std_pos < 10:
        std_pos = 50
    
    # 将偏离中位数太远的值替换为中位数
    outlier_mask = np.abs(bottom_positions - median_pos) > 3 * std_pos
    bottom_positions[outlier_mask] = median_pos
    
    # 平滑处理（保留起伏，只去除噪声）
    bottom_smooth = median_filter(bottom_positions, size=smooth_window)
    bottom_smooth = gaussian_filter(bottom_smooth.astype(float), sigma=8).astype(int)
    
    return bottom_smooth


def detect_jellyfish(data, params=None):
    """
    水母目标检测主函数
    
    Args:
        data: 声呐数据矩阵 (帧数 x 采样点数)
        params: DetectionParams实例，若为None则使用默认参数
        
    Returns:
        binary_result: 二值化结果
        bottom_line: 水底线位置数组
        threshold: 使用的阈值
    """
    if params is None:
        params = DetectionParams()
    
    print("=" * 60)
    print("开始水母目标检测")
    print("=" * 60)
    print(f"数据形状: {data.shape} (帧数 x 采样点数)")
    
    # 步骤1: 背景估计
    print("\n[1/7] 背景估计...")
    background = estimate_background(data, params.BACKGROUND_WINDOW)
    foreground = data - background
    
    # 步骤2: 提取水体区域
    print("[2/7] 提取水体区域...")
    water_region = foreground[:, params.WATER_START:params.WATER_END]
    
    # 步骤3: 平滑处理
    print("[3/7] 平滑处理...")
    water_smooth = gaussian_filter(water_region, sigma=params.SMOOTH_SIGMA)
    
    # 步骤4: 局部归一化
    print("[4/7] 局部归一化...")
    z_score = local_normalize(water_smooth, params.LOCAL_BLOCK_SIZE)
    
    # 步骤5: 方向滤波
    print("[5/7] 方向滤波...")
    max_response = direction_filter(z_score, params.LINE_KERNEL_LENGTH, params.LINE_ANGLES)
    
    # 步骤6: 组合特征与阈值
    print("[6/7] 特征组合与阈值分割...")
    combined = z_score * 0.2 + max_response * 0.8
    positive_values = combined[combined > 0]
    threshold = np.percentile(positive_values, params.THRESHOLD_PERCENTILE)
    print(f"       检测阈值: {threshold:.3f}")
    binary_initial = combined > threshold
    
    # 步骤7: 形态学处理
    print("[7/7] 形态学处理...")
    binary_final = morphological_processing(
        binary_initial, 
        params.MIN_OBJECT_SIZE, 
        params.MIN_ASPECT_RATIO
    )
    
    # 构建完整结果
    binary_full = np.zeros(data.shape, dtype=bool)
    binary_full[:, params.WATER_START:params.WATER_END] = binary_final
    
    # 水底检测（自动适应，支持起伏）
    print("\n[额外] 水底线自动检测...")
    bottom_line_raw = detect_bottom_line(
        data, 
        params.BOTTOM_MIN_DEPTH,
        params.BOTTOM_INTENSITY_PERCENTILE,
        params.BOTTOM_SMOOTH_WINDOW
    )
    
    # 应用安全边距：将水底线往上偏移，确保完全排除水底
    safety_margin = params.BOTTOM_SAFETY_MARGIN
    bottom_line = np.maximum(bottom_line_raw - safety_margin, params.BOTTOM_MIN_DEPTH)
    print(f"       原始水底位置范围: {bottom_line_raw.min()} - {bottom_line_raw.max()}")
    print(f"       应用{safety_margin}像素安全边距后: {bottom_line.min()} - {bottom_line.max()}")
    
    # 获取上有效区域边界
    valid_top = params.VALID_REGION_TOP
    
    # 【重要】使用水底线mask掉水底以下的区域，同时mask掉上有效区域之上的区域
    print("[额外] 应用有效区域限制...")
    print(f"       上有效区域边界: {valid_top}")
    for frame_idx in range(data.shape[0]):
        bottom_pos = bottom_line[frame_idx]
        # 将水底以下的检测结果清除
        binary_full[frame_idx, bottom_pos:] = False
        # 将上有效区域之上的检测结果清除
        if valid_top > 0:
            binary_full[frame_idx, :valid_top] = False
    
    # 统计移除后的目标数量
    from skimage.measure import label as sk_label
    _, remaining_count = sk_label(binary_full, return_num=True)
    print(f"       移除水底以下后剩余目标数: {remaining_count}")
    
    print("\n检测完成！")
    
    return binary_full, bottom_line, threshold


# ============================================================================
#                              统计分析函数
# ============================================================================
def compute_statistics(binary_result, data_shape):
    """
    计算检测结果的统计信息
    
    Args:
        binary_result: 二值检测结果
        data_shape: 原始数据形状
        
    Returns:
        统计信息字典
    """
    labeled, num_objects = label(binary_result, return_num=True)
    props = regionprops(labeled)
    
    stats = {
        'total_targets': num_objects,
        'total_pixels': int(binary_result.sum()),
        'data_shape': data_shape,
    }
    
    # 按面积分类
    areas = [p.area for p in props]
    stats['small_targets'] = sum(1 for a in areas if a < 100)
    stats['medium_targets'] = sum(1 for a in areas if 100 <= a < 500)
    stats['large_targets'] = sum(1 for a in areas if a >= 500)
    
    # 面积统计
    if areas:
        stats['min_area'] = min(areas)
        stats['max_area'] = max(areas)
        stats['mean_area'] = np.mean(areas)
        stats['median_area'] = np.median(areas)
    
    # 深度分布
    depths = [p.centroid[1] for p in props]  # 采样点方向的质心
    if depths:
        stats['min_depth'] = min(depths)
        stats['max_depth'] = max(depths)
        stats['mean_depth'] = np.mean(depths)
    
    # 帧分布
    frames = [p.centroid[0] for p in props]  # 帧方向的质心
    if frames:
        stats['min_frame'] = min(frames)
        stats['max_frame'] = max(frames)
    
    # 长宽比分布
    aspect_ratios = [p.major_axis_length / (p.minor_axis_length + 1e-6) for p in props]
    if aspect_ratios:
        stats['mean_aspect_ratio'] = np.mean(aspect_ratios)
        stats['max_aspect_ratio'] = max(aspect_ratios)
    
    return stats, props


def compute_segment_statistics(binary_result, segments):
    """
    计算分段统计信息
    
    Args:
        binary_result: 二值检测结果
        segments: 分段列表 [(start, end, name), ...]
        
    Returns:
        分段统计字典
    """
    segment_stats = {}
    for start_frame, end_frame, name in segments:
        segment_binary = binary_result[start_frame:end_frame]
        _, segment_count = label(segment_binary, return_num=True)
        segment_stats[name] = {
            'start_frame': start_frame,
            'end_frame': end_frame,
            'target_count': segment_count,
            'pixel_count': int(segment_binary.sum())
        }
    return segment_stats


def print_statistics(stats, segment_stats=None):
    """
    打印统计信息
    
    Args:
        stats: 统计信息字典
        segment_stats: 分段统计字典（可选）
    """
    print("\n" + "=" * 60)
    print("水母目标检测统计报告")
    print("=" * 60)
    
    print(f"\n【基本信息】")
    print(f"  数据形状: {stats['data_shape']}")
    print(f"  检测到的独立目标数量: {stats['total_targets']}")
    print(f"  目标总像素数: {stats['total_pixels']}")
    
    print(f"\n【按面积分类】")
    print(f"  小目标 (<100像素):    {stats['small_targets']}")
    print(f"  中目标 (100-500像素): {stats['medium_targets']}")
    print(f"  大目标 (>500像素):    {stats['large_targets']}")
    
    if 'min_area' in stats:
        print(f"\n【面积统计】")
        print(f"  最小面积: {stats['min_area']:.0f} 像素")
        print(f"  最大面积: {stats['max_area']:.0f} 像素")
        print(f"  平均面积: {stats['mean_area']:.1f} 像素")
        print(f"  中位面积: {stats['median_area']:.1f} 像素")
    
    if 'min_depth' in stats:
        print(f"\n【深度分布】(采样点)")
        print(f"  最浅位置: {stats['min_depth']:.0f}")
        print(f"  最深位置: {stats['max_depth']:.0f}")
        print(f"  平均深度: {stats['mean_depth']:.0f}")
    
    if 'mean_aspect_ratio' in stats:
        print(f"\n【形状特征】")
        print(f"  平均长宽比: {stats['mean_aspect_ratio']:.2f}")
        print(f"  最大长宽比: {stats['max_aspect_ratio']:.2f}")
    
    if segment_stats:
        print(f"\n【分段统计】")
        for name, seg_stat in segment_stats.items():
            print(f"  {name}:")
            print(f"    帧范围: {seg_stat['start_frame']} - {seg_stat['end_frame']-1}")
            print(f"    目标数量: {seg_stat['target_count']}")
    
    print("\n" + "=" * 60)


# ============================================================================
#                              可视化函数
# ============================================================================
def create_binary_image(data_shape, binary_result, bottom_line, params=None):
    """
    创建二值化输出图像
    
    Args:
        data_shape: 原始数据形状
        binary_result: 二值检测结果
        bottom_line: 水底线位置
        params: 参数配置
        
    Returns:
        RGB图像数组
    """
    if params is None:
        params = DetectionParams()
    
    result = np.zeros((*data_shape, 3), dtype=np.uint8)
    
    # 水母目标：白色
    result[binary_result] = [255, 255, 255]
    
    # 水底线：青色
    for frame_idx, bottom_pos in enumerate(bottom_line):
        bottom_pos = int(np.clip(bottom_pos, 0, data_shape[1] - 1))
        for offset in range(-2, 3):
            pos = bottom_pos + offset
            if 0 <= pos < data_shape[1]:
                result[frame_idx, pos] = [0, 255, 255]
    
    return result


def create_overlay_image(data, binary_result, bottom_line, props, params=None, 
                         title=None, show_centroids=True):
    """
    创建原图叠加检测结果的图像
    
    Args:
        data: 原始声呐数据
        binary_result: 二值检测结果
        bottom_line: 水底线位置
        props: 目标属性列表
        params: 参数配置
        title: 图像标题
        show_centroids: 是否显示质心
        
    Returns:
        matplotlib figure对象
    """
    if params is None:
        params = DetectionParams()
    
    fig, ax = plt.subplots(figsize=(26, 14), dpi=100)
    
    # 显示原始声呐图
    im = ax.imshow(data.T, aspect='auto', cmap='viridis', origin='upper')
    
    # 找到所有目标的轮廓并绘制
    binary_display = binary_result.T
    contours = find_contours(binary_display.astype(float), 0.5)
    
    for contour in contours:
        ax.plot(contour[:, 1], contour[:, 0], 
                color=params.CONTOUR_COLOR, 
                linewidth=params.CONTOUR_LINEWIDTH, 
                alpha=0.8)
    
    # 标记质心
    if show_centroids:
        for prop in props:
            if prop.area > 80:  # 只标记较大目标
                frame_pos = prop.centroid[0]
                sample_pos = prop.centroid[1]
                ax.plot(frame_pos, sample_pos, 'o',
                        color=params.CENTROID_COLOR,
                        markersize=params.CENTROID_SIZE,
                        alpha=0.7)
    
    # 绘制水底线
    ax.plot(range(len(bottom_line)), bottom_line, 
            color=params.BOTTOM_LINE_COLOR,
            linewidth=params.BOTTOM_LINE_WIDTH,
            label='Seafloor')
    
    # 设置标题和标签
    num_targets = len(props)
    if title is None:
        title = f'Jellyfish Detection on Original Sonar Data\nTotal Targets: {num_targets}'
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Frame', fontsize=12)
    ax.set_ylabel('Sample (Range)', fontsize=12)
    ax.legend(loc='lower right', fontsize=10)
    
    plt.colorbar(im, ax=ax, label='Intensity', shrink=0.8)
    plt.tight_layout()
    
    return fig


def save_all_results(data, binary_result, bottom_line, props, output_dir, 
                     params=None, segments=None, prefix='jellyfish'):
    """
    保存所有检测结果
    
    Args:
        data: 原始数据
        binary_result: 二值检测结果
        bottom_line: 水底线
        props: 目标属性
        output_dir: 输出目录
        params: 参数配置
        segments: 分段列表
        prefix: 文件名前缀
    """
    if params is None:
        params = DetectionParams()
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n保存检测结果...")
    
    # 1. 保存对比图（原图 + 二值图）
    print("  [1] 保存对比图...")
    binary_image = create_binary_image(data.shape, binary_result, bottom_line, params)
    
    fig, axes = plt.subplots(2, 1, figsize=(26, 16), dpi=100)
    
    ax = axes[0]
    ax.imshow(data.T, aspect='auto', cmap='viridis', origin='upper')
    ax.set_title('Original Sonar Echo Data', fontsize=16, fontweight='bold')
    ax.set_xlabel('Frame', fontsize=12)
    ax.set_ylabel('Sample (Range)', fontsize=12)
    
    ax = axes[1]
    ax.imshow(binary_image.transpose(1, 0, 2), aspect='auto', origin='upper')
    ax.set_title('Binary Detection: Jellyfish (White) + Seafloor (Cyan)', 
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('Frame', fontsize=12)
    ax.set_ylabel('Sample (Range)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{prefix}_comparison.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. 保存纯二值图
    print("  [2] 保存二值图...")
    fig, ax = plt.subplots(figsize=(26, 14))
    ax.imshow(binary_image.transpose(1, 0, 2), aspect='auto', origin='upper')
    ax.axis('off')
    plt.savefig(os.path.join(output_dir, f'{prefix}_binary.png'), 
                dpi=200, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # 3. 保存叠加图（完整）
    print("  [3] 保存完整叠加图...")
    fig = create_overlay_image(data, binary_result, bottom_line, props, params)
    plt.savefig(os.path.join(output_dir, f'{prefix}_overlay.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. 保存分段结果
    if segments:
        print("  [4] 保存分段结果...")
        for start_frame, end_frame, name in segments:
            # 分段二值图
            segment_binary = create_binary_image(
                (end_frame - start_frame, data.shape[1]),
                binary_result[start_frame:end_frame],
                bottom_line[start_frame:end_frame],
                params
            )
            
            fig, ax = plt.subplots(figsize=(16, 12))
            ax.imshow(segment_binary.transpose(1, 0, 2), aspect='auto', origin='upper')
            ax.axis('off')
            plt.savefig(os.path.join(output_dir, f'{prefix}_binary_{name}.png'), 
                        dpi=150, bbox_inches='tight', pad_inches=0)
            plt.close()
            
            # 分段叠加图
            segment_data = data[start_frame:end_frame]
            segment_binary_result = binary_result[start_frame:end_frame]
            segment_bottom = bottom_line[start_frame:end_frame]
            
            # 获取该段的目标属性
            segment_labeled = label(segment_binary_result)
            segment_props = regionprops(segment_labeled)
            segment_count = len(segment_props)
            
            fig, ax = plt.subplots(figsize=(16, 12), dpi=100)
            im = ax.imshow(segment_data.T, aspect='auto', cmap='viridis', origin='upper')
            
            # 绘制轮廓
            contours = find_contours(segment_binary_result.T.astype(float), 0.5)
            for contour in contours:
                ax.plot(contour[:, 1], contour[:, 0], 
                        color=params.CONTOUR_COLOR,
                        linewidth=params.CONTOUR_LINEWIDTH, alpha=0.8)
            
            # 绘制水底线
            ax.plot(range(len(segment_bottom)), segment_bottom, 
                    color=params.BOTTOM_LINE_COLOR,
                    linewidth=params.BOTTOM_LINE_WIDTH)
            
            ax.set_title(f'Frames {start_frame}-{end_frame-1} | Targets: {segment_count}',
                         fontsize=14, fontweight='bold')
            ax.set_xlabel('Frame (relative)', fontsize=11)
            ax.set_ylabel('Sample (Range)', fontsize=11)
            plt.colorbar(im, ax=ax, label='Intensity', shrink=0.8)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{prefix}_overlay_{name}.png'), 
                        dpi=150, bbox_inches='tight')
            plt.close()
    
    print(f"\n所有结果已保存到: {output_dir}")


def save_statistics_report(stats, segment_stats, output_path, params=None, threshold=None):
    """
    保存统计报告到文本文件
    
    Args:
        stats: 统计信息字典
        segment_stats: 分段统计字典
        output_path: 输出文件路径
        params: 参数配置
        threshold: 检测阈值
    """
    if params is None:
        params = DetectionParams()
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("水母目标检测统计报告\n")
        f.write("Jellyfish Detection Statistics Report\n")
        f.write("=" * 60 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        f.write("\n" + "-" * 40 + "\n")
        f.write("【检测参数】\n")
        f.write("-" * 40 + "\n")
        f.write(f"背景窗口大小: {params.BACKGROUND_WINDOW}\n")
        f.write(f"水体范围: {params.WATER_START} - {params.WATER_END}\n")
        f.write(f"阈值百分位: {params.THRESHOLD_PERCENTILE}%\n")
        if threshold:
            f.write(f"实际阈值: {threshold:.3f}\n")
        f.write(f"最小目标大小: {params.MIN_OBJECT_SIZE} 像素\n")
        f.write(f"最小长宽比: {params.MIN_ASPECT_RATIO}\n")
        
        f.write("\n" + "-" * 40 + "\n")
        f.write("【基本统计】\n")
        f.write("-" * 40 + "\n")
        f.write(f"数据形状: {stats['data_shape']}\n")
        f.write(f"检测到的目标数量: {stats['total_targets']}\n")
        f.write(f"目标总像素数: {stats['total_pixels']}\n")
        
        f.write("\n" + "-" * 40 + "\n")
        f.write("【面积分类】\n")
        f.write("-" * 40 + "\n")
        f.write(f"小目标 (<100像素): {stats['small_targets']}\n")
        f.write(f"中目标 (100-500像素): {stats['medium_targets']}\n")
        f.write(f"大目标 (>500像素): {stats['large_targets']}\n")
        
        if 'min_area' in stats:
            f.write("\n" + "-" * 40 + "\n")
            f.write("【面积统计】\n")
            f.write("-" * 40 + "\n")
            f.write(f"最小面积: {stats['min_area']:.0f} 像素\n")
            f.write(f"最大面积: {stats['max_area']:.0f} 像素\n")
            f.write(f"平均面积: {stats['mean_area']:.1f} 像素\n")
            f.write(f"中位面积: {stats['median_area']:.1f} 像素\n")
        
        if 'min_depth' in stats:
            f.write("\n" + "-" * 40 + "\n")
            f.write("【深度分布】\n")
            f.write("-" * 40 + "\n")
            f.write(f"最浅位置: {stats['min_depth']:.0f} 采样点\n")
            f.write(f"最深位置: {stats['max_depth']:.0f} 采样点\n")
            f.write(f"平均深度: {stats['mean_depth']:.0f} 采样点\n")
        
        if segment_stats:
            f.write("\n" + "-" * 40 + "\n")
            f.write("【分段统计】\n")
            f.write("-" * 40 + "\n")
            for name, seg_stat in segment_stats.items():
                f.write(f"\n{name}:\n")
                f.write(f"  帧范围: {seg_stat['start_frame']} - {seg_stat['end_frame']-1}\n")
                f.write(f"  目标数量: {seg_stat['target_count']}\n")
                f.write(f"  像素数: {seg_stat['pixel_count']}\n")
        
        f.write("\n" + "=" * 60 + "\n")


# ============================================================================
#                              主函数
# ============================================================================
def process_sonar_data(input_file, output_dir='./output', params=None, 
                       segments=None, save_report=True):
    """
    处理声呐数据的完整流程
    
    Args:
        input_file: 输入CSV文件路径
        output_dir: 输出目录
        params: 检测参数
        segments: 分段列表
        save_report: 是否保存统计报告
        
    Returns:
        stats: 统计信息
        segment_stats: 分段统计
    """
    if params is None:
        params = DetectionParams()
    
    # 读取数据
    print(f"读取数据: {input_file}")
    df = pd.read_csv(input_file)
    data = df.iloc[:, 1:].values.astype(np.float32)
    
    # 如果没有指定分段，自动创建
    if segments is None:
        num_frames = data.shape[0]
        segment_size = 600
        segments = []
        for i in range(0, num_frames, segment_size):
            end = min(i + segment_size, num_frames)
            name = f'frames_{i:06d}_{end-1:06d}'
            segments.append((i, end, name))
    
    # 执行检测
    binary_result, bottom_line, threshold = detect_jellyfish(data, params)
    
    # 计算统计
    stats, props = compute_statistics(binary_result, data.shape)
    segment_stats = compute_segment_statistics(binary_result, segments)
    
    # 打印统计
    print_statistics(stats, segment_stats)
    
    # 保存结果
    save_all_results(data, binary_result, bottom_line, props, output_dir, 
                     params, segments)
    
    # 保存统计报告
    if save_report:
        report_path = os.path.join(output_dir, 'detection_report.txt')
        save_statistics_report(stats, segment_stats, report_path, params, threshold)
        print(f"统计报告已保存: {report_path}")
    
    return stats, segment_stats


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description='声呐水母目标检测工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python jellyfish_detection_full.py data.csv
  python jellyfish_detection_full.py data.csv -o results --threshold 95
  python jellyfish_detection_full.py data.csv --min-size 50 --min-ratio 2.0
        """
    )
    
    parser.add_argument('input_file', help='输入CSV文件路径')
    parser.add_argument('-o', '--output', default='./output', help='输出目录 (默认: ./output)')
    parser.add_argument('--threshold', type=float, default=94, 
                        help='阈值百分位数 (默认: 94，范围0-100，越高越严格)')
    parser.add_argument('--min-size', type=int, default=30, 
                        help='最小目标像素数 (默认: 30)')
    parser.add_argument('--min-ratio', type=float, default=1.5, 
                        help='最小长宽比 (默认: 1.5)')
    parser.add_argument('--bg-window', type=int, default=151, 
                        help='背景估计窗口大小 (默认: 151)')
    parser.add_argument('--water-start', type=int, default=60, 
                        help='水体开始位置 (默认: 60)')
    parser.add_argument('--water-end', type=int, default=1400, 
                        help='水体结束位置 (默认: 1400)')
    
    args = parser.parse_args()
    
    # 设置参数
    params = DetectionParams()
    params.THRESHOLD_PERCENTILE = args.threshold
    params.MIN_OBJECT_SIZE = args.min_size
    params.MIN_ASPECT_RATIO = args.min_ratio
    params.BACKGROUND_WINDOW = args.bg_window
    params.WATER_START = args.water_start
    params.WATER_END = args.water_end
    
    # 处理数据
    process_sonar_data(args.input_file, args.output, params)


# ============================================================================
#                              直接运行示例
# ============================================================================
if __name__ == '__main__':
    import sys
    
    # 如果有命令行参数，使用argparse处理
    if len(sys.argv) > 1:
        main()
    else:
        # 否则使用默认示例（用于测试）
        print("使用方法: python jellyfish_detection_full.py <input_csv> [选项]")
        print("运行 python jellyfish_detection_full.py --help 查看所有选项")