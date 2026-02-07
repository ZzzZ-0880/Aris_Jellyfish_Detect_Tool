# -*- coding: utf-8 -*-
"""
ARIS水母检测与标注工具
功能：
1. 读取ARIS文件，转换为CSV
2. 可视化（固定帧窗口，上下翻页）
3. 目标检测，显示双图（原始图+检测结果）
4. 对检测到的目标进行编号和定位
5. 逐个标注目标（是水母/非水母）
6. 以YOLO格式保存标注结果
"""

import sys
import io

# 修复Windows控制台中文乱码
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from pathlib import Path
import threading
import struct
import os
import json
from datetime import datetime

# 导入检测模块
try:
    import jellyfish_detector as jd
    DetectionParams = jd.DetectionParams
    detect_jellyfish = jd.detect_jellyfish
    compute_statistics = jd.compute_statistics
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保 jellyfish_detector.py 文件存在")
    raise

from skimage.measure import find_contours, label, regionprops

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

import cv2
from PIL import Image, ImageTk
from PIL import ImageDraw
import scipy.ndimage as ndi


class TargetInfo:
    """目标信息类"""
    def __init__(self, target_id, frame_start, frame_end, sample_start, sample_end, 
                 centroid_frame, centroid_sample, area, bbox, label=None):
        self.id = target_id
        self.frame_start = frame_start
        self.frame_end = frame_end
        self.sample_start = sample_start
        self.sample_end = sample_end
        self.centroid_frame = centroid_frame
        self.centroid_sample = centroid_sample
        self.area = area
        self.bbox = bbox  # (min_row, min_col, max_row, max_col)
        self.label = label  # 'jellyfish', 'not_jellyfish', None
        self.contour = None  # 轮廓点
        
        # 每帧的样本范围信息 {frame_idx: (sample_min, sample_max, pixel_count, mean_value)}
        self.frame_samples = {}
    
    def to_yolo_format(self, total_frames, total_samples):
        """转换为YOLO格式 (class_id, x_center, y_center, width, height)"""
        # YOLO格式：归一化的中心坐标和宽高
        x_center = self.centroid_frame / total_frames
        y_center = self.centroid_sample / total_samples
        width = (self.frame_end - self.frame_start) / total_frames
        height = (self.sample_end - self.sample_start) / total_samples
        
        class_id = 0 if self.label == 'jellyfish' else 1
        return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
    
    def to_frame_annotations(self):
        """转换为逐帧标注列表"""
        annotations = []
        for frame_idx, (sample_min, sample_max, pixel_count, mean_value) in self.frame_samples.items():
            annotations.append({
                'target_id': self.id,
                'frame': int(frame_idx),
                'sample_start': int(sample_min),
                'sample_end': int(sample_max),
                'pixel_count': int(pixel_count),
                'mean_value': float(mean_value),
                'label': self.label
            })
        return annotations
    
    def to_dict(self):
        """转换为字典"""
        return {
            'id': self.id,
            'frame_start': int(self.frame_start),
            'frame_end': int(self.frame_end),
            'sample_start': int(self.sample_start),
            'sample_end': int(self.sample_end),
            'centroid_frame': float(self.centroid_frame),
            'centroid_sample': float(self.centroid_sample),
            'area': int(self.area),
            'label': self.label,
            'frame_details': [
                {
                    'frame': int(f),
                    'sample_start': int(s[0]),
                    'sample_end': int(s[1]),
                    'pixel_count': int(s[2]),
                    'mean_value': float(s[3])
                }
                for f, s in sorted(self.frame_samples.items())
            ]
        }


class ARISJellyfishAnnotator:
    def __init__(self, root):
        self.root = root
        self.root.title("ARIS水母检测工具")
        self.root.geometry("1900x1000")
        
        # 数据变量
        self.frames_data = None  # 添加 full frames_data
        self.profiles = None  # 处理后的数据
        self.binary_result = None  # 检测结果
        self.bottom_line = None  # 水底线
        self.total_frames = 0
        self.samples_per_frame = 0
        self.num_beams = 0
        self.current_start_frame = 0
        self.display_window = 600
        self.current_file = None
        self.output_folder = None
        
        # 检测参数
        self.params = DetectionParams()
        
        # 目标信息
        self.targets = []  # TargetInfo列表
        self.current_target_idx = 0  # 当前标注的目标索引
        
        # 文件头参数
        self.HEADER_SIZE = 1024
        
        # 显示模式：'normal' 正常彩色图, 'binary' 二值化黑白图
        self.display_mode = 'normal'
        
        # 扇形图相关
        self.fan_canvas = None
        self.fan_image_id = None
        self.fan_image_ref = None  # 保持引用
        
        # 播放控制
        self.is_playing = False
        self.play_speed = 30
        self.play_timer = None
        
        # 额外检测相关
        self.background = None
        self.threshold = None
        
        # 框选缩放因子
        self.box_scale = 1.5  # 可以调整此值来改变正方形大小
        
        # 深度分布统计相关
        self.depth_stats_label = None  # 用于显示深度统计信息的标签
        
        self.setup_ui()
    
    def setup_ui(self):
        """设置用户界面"""
        # 顶部控制面板
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(side=tk.TOP, fill=tk.X)
        
        # 文件操作按钮
        ttk.Button(control_frame, text="打开ARIS文件", command=self.load_aris_file).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="打开CSV文件", command=self.load_csv_file).pack(side=tk.LEFT, padx=5)
        
        # 检测按钮
        self.detect_button = ttk.Button(control_frame, text="开始检测", command=self.start_detection, state=tk.DISABLED)
        self.detect_button.pack(side=tk.LEFT, padx=5)
        
        # 保存按钮
        self.save_button = ttk.Button(control_frame, text="保存结果", command=self.save_all_results, state=tk.DISABLED)
        self.save_button.pack(side=tk.LEFT, padx=5)
        
        # 文件路径显示
        self.file_label = ttk.Label(control_frame, text="未选择文件", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=10)
        
        # 进度条
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(control_frame, variable=self.progress_var, mode='determinate', length=200)
        self.progress_bar.pack(side=tk.RIGHT, padx=5)
        
        self.status_label = ttk.Label(control_frame, text="就绪")
        self.status_label.pack(side=tk.RIGHT, padx=5)
        
        # 帧范围控制面板
        range_frame = ttk.LabelFrame(self.root, text="显示范围控制", padding="10")
        range_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        
        # 当前显示范围标签
        self.range_label = ttk.Label(range_frame, text="显示帧: 0 - 0 / 总帧数: 0", font=("Arial", 10, "bold"))
        self.range_label.pack(side=tk.TOP, pady=5)
        
        # 滑动条
        slider_frame = ttk.Frame(range_frame)
        slider_frame.pack(side=tk.TOP, fill=tk.X, pady=5)
        
        ttk.Label(slider_frame, text="起始帧:").pack(side=tk.LEFT, padx=5)
        self.frame_slider = ttk.Scale(slider_frame, from_=0, to=0, orient=tk.HORIZONTAL, command=self.on_slider_change)
        self.frame_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        # 快速跳转按钮
        button_frame = ttk.Frame(range_frame)
        button_frame.pack(side=tk.TOP, pady=5)
        
        ttk.Button(button_frame, text="◀◀ -100帧", command=lambda: self.jump_frames(-100)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="◀ -10帧", command=lambda: self.jump_frames(-10)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="回到开始", command=lambda: self.set_start_frame(0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="▶ +10帧", command=lambda: self.jump_frames(10)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="▶▶ +100帧", command=lambda: self.jump_frames(100)).pack(side=tk.LEFT, padx=2)
        
        # 显示窗口大小和显示模式切换
        window_frame = ttk.Frame(range_frame)
        window_frame.pack(side=tk.TOP, pady=5)
        
        ttk.Label(window_frame, text="显示窗口大小:").pack(side=tk.LEFT, padx=5)
        self.window_var = tk.StringVar(value="600")
        
        # 验证函数，确保只输入数字，输入时不限制范围
        def validate_input(new_value):
            if new_value == "":
                return True
            if new_value == "-":  # 允许输入负号
                return True
            try:
                int(new_value)  # 只检查是否为有效数字
                return True
            except ValueError:
                return False
        
        vcmd = (self.root.register(validate_input), '%P')
        
        # 创建Entry控件
        window_entry = ttk.Entry(
            window_frame, 
            textvariable=self.window_var, 
            width=10,
            validate='key',
            validatecommand=vcmd
        )
        
        # 绑定回车键和失去焦点事件
        def on_window_entry_change(event=None):
            try:
                value = int(self.window_var.get())
                # 确保值在有效范围内且是100的倍数
                if value < 100:
                    value = 100
                elif value > 2000:
                    value = 2000
                else:
                    # 四舍五入到最接近的100的倍数
                    value = round(value / 100) * 100
                
                self.window_var.set(str(value))
                self.display_window = value
                self.update_display()
                
            except ValueError:
                # 如果转换失败，恢复为之前的值
                self.window_var.set(str(self.display_window))
        
        window_entry.bind('<Return>', on_window_entry_change)
        window_entry.bind('<FocusOut>', on_window_entry_change)
        
        window_entry.pack(side=tk.LEFT, padx=5)
        
        # 添加工具提示
        def show_tooltip(event):
            tooltip = tk.Toplevel(self.root)
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+15}+{event.y_root+15}")
            label = ttk.Label(tooltip, text="输入100-2000之间的数字，自动调整为100的倍数", 
                            background="#ffffe0", relief="solid", borderwidth=1, padding=5)
            label.pack()
            
            def on_leave(event):
                tooltip.destroy()
                
            tooltip.bind("<Leave>", on_leave)
        
        ttk.Label(window_frame, text="帧 (100-2000)").pack(side=tk.LEFT)
        
        # 右侧：播放控制
        control_right = ttk.Frame(window_frame)
        control_right.pack(side=tk.RIGHT, padx=10)
        
        # 显示模式切换按钮
        ttk.Label(control_right, text="检测结果显示:").pack(side=tk.LEFT, padx=5)
        self.display_mode_var = tk.StringVar(value="彩色叠加图")
        self.toggle_display_btn = ttk.Button(
            control_right, 
            textvariable=self.display_mode_var,
            command=self.toggle_display_mode,
            width=12
        )
        self.toggle_display_btn.pack(side=tk.LEFT, padx=5)
        
        # 分隔符
        ttk.Separator(control_right, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=10, fill=tk.Y)
        
        # 播放控制按钮
        self.play_button = ttk.Button(control_right, text="▶ 播放", command=self.toggle_play, width=8)
        self.play_button.pack(side=tk.LEFT, padx=2)
        
        # 速度控制
        ttk.Label(control_right, text="速度:").pack(side=tk.LEFT, padx=2)
        self.speed_var = tk.IntVar(value=30)
        ttk.Spinbox(control_right, from_=1, to=60, increment=5, 
                   textvariable=self.speed_var, width=6, 
                   command=self.on_speed_change).pack(side=tk.LEFT, padx=2)
        ttk.Label(control_right, text="FPS").pack(side=tk.LEFT, padx=2)
        
        # 主内容区域
        main_content = ttk.Frame(self.root)
        main_content.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 左侧：扇形图显示区域
        left_frame = ttk.Frame(main_content)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)  # 不扩展
        
        fan_frame = ttk.LabelFrame(left_frame, text="扇形视图（灰度）", padding="5")
        fan_frame.pack(fill=tk.BOTH, expand=True)
        
        self.fan_canvas = tk.Canvas(fan_frame, bg='black', width=600, height=900)  # 调整高度以匹配双图
        self.fan_canvas.pack(fill=tk.BOTH, expand=True)
        self.fan_image_id = None
        
        # 右侧：双图显示区域 + 信息面板
        right_main = ttk.Frame(main_content)
        right_main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 使用grid布局确保面板可见
        right_main.columnconfigure(0, weight=1)
        right_main.columnconfigure(1, weight=0)
        right_main.rowconfigure(0, weight=1)
        
        # 双图
        plot_frame = ttk.Frame(right_main)
        plot_frame.grid(row=0, column=0, sticky="nsew")
        
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(14, 10), dpi=100)
        self.fig.tight_layout(pad=3.0)
        
        self.ax1.set_title("原始声呐数据 (等待加载...)")
        self.ax2.set_title("目标检测结果 (等待检测...)")
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        
        # 信息面板（右侧）
        right_panel = ttk.Frame(right_main, width=320)  # 减小宽度
        right_panel.grid(row=0, column=1, sticky="ns", padx=(10, 10))  # 添加水平内边距
        right_panel.pack_propagate(False)
        
        right_canvas = tk.Canvas(right_panel, highlightthickness=0)
        #right_scrollbar = ttk.Scrollbar(right_panel, orient="vertical", command=right_canvas.yview)
        right_scrollable_frame = ttk.Frame(right_canvas)
        
        right_scrollable_frame.bind(
            "<Configure>",
            lambda e: right_canvas.configure(scrollregion=right_canvas.bbox("all"))
        )
        
        right_canvas.create_window((0, 0), window=right_scrollable_frame, anchor="nw")
        #right_canvas.configure(yscrollcommand=right_scrollbar.set)
        
        #right_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        right_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        #def _on_mousewheel(event):
        #    right_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        #right_canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # ============ 检测信息 ============
        info_frame = ttk.LabelFrame(right_scrollable_frame, text="检测信息", padding="10")
        info_frame.pack(fill=tk.X, pady=(5, 0), padx=10, anchor=tk.CENTER)  # 修改为居中对齐
        
        self.info_labels = {}
        info_items = [
            ("文件名:", "filename"),
            ("数据形状:", "data_shape"),
        #    ("目标数量:", "target_count"),
        #    ("已标注:", "annotated_count"),
        ]
        
        for label_text, key in info_items:
            frame = ttk.Frame(info_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=label_text, width=12, anchor=tk.W).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="--", foreground="gray", anchor=tk.W)
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.info_labels[key] = label
            
        # ============ 检测参数面板 ============
        params_frame = ttk.LabelFrame(right_scrollable_frame, text="检测参数", padding="10")
        params_frame.pack(fill=tk.X, pady=5, padx=10, anchor=tk.CENTER)  # 修改为居中对齐
        
        # 创建参数变量
        self.param_vars = {}
        
        # 从 DetectionParams 类读取默认值，确保一致性
        dp = self.params
        
        # 参数配置列表 (标签, 键名, 默认值, 最小值, 最大值, 步长, 说明)
        param_configs = [
            ("背景窗口:", "BACKGROUND_WINDOW", dp.BACKGROUND_WINDOW, 51, 301, 10, "帧方向平滑窗口"),
            ("水体起始:", "WATER_START", dp.WATER_START, 0, 500, 10, "水体开始位置"),
            ("水体结束:", "WATER_END", dp.WATER_END, 500, 5000, 50, "水体结束位置"),
            ("上有效边界:", "VALID_REGION_TOP", dp.VALID_REGION_TOP, 0, 1500, 10, "0=不限制"),
            ("阈值百分位:", "THRESHOLD_PERCENTILE", dp.THRESHOLD_PERCENTILE, 80, 99, 1, "越高越严格"),
            ("最小目标:", "MIN_OBJECT_SIZE", dp.MIN_OBJECT_SIZE, 10, 200, 5, "最小像素数"),
            ("最小长宽比:", "MIN_ASPECT_RATIO", dp.MIN_ASPECT_RATIO, 1.0, 5.0, 0.1, "越高越细长"),
            ("水底最小深度:", "BOTTOM_MIN_DEPTH", dp.BOTTOM_MIN_DEPTH, 50, 1500, 50, "排除水面噪声"),
            ("水底亮度阈值:", "BOTTOM_INTENSITY_PERCENTILE", dp.BOTTOM_INTENSITY_PERCENTILE, 70, 99, 1, "水底检测灵敏度"),
            ("水底平滑窗口:", "BOTTOM_SMOOTH_WINDOW", dp.BOTTOM_SMOOTH_WINDOW, 11, 101, 2, "平滑起伏(奇数)"),
            ("水底安全边距:", "BOTTOM_SAFETY_MARGIN", dp.BOTTOM_SAFETY_MARGIN, 0, 100, 5, "往上偏移像素"),
        ]
        
        for label_text, key, default, min_val, max_val, step, tooltip in param_configs:
            frame = ttk.Frame(params_frame)
            frame.pack(fill=tk.X, pady=2)
            
            ttk.Label(frame, text=label_text, width=10, anchor=tk.W).pack(side=tk.LEFT)
            
            if isinstance(default, float):
                var = tk.DoubleVar(value=default)
            else:
                var = tk.IntVar(value=default)
            
            self.param_vars[key] = var
            
            spinbox = ttk.Spinbox(
                frame, 
                from_=min_val, 
                to=max_val, 
                increment=step,
                textvariable=var, 
                width=8
            )
            spinbox.pack(side=tk.LEFT, padx=2)
            
            # 添加简短说明
            ttk.Label(frame, text=tooltip, foreground="gray", font=("Arial", 8)).pack(side=tk.LEFT, padx=2)
        
        # 应用参数按钮
        param_btn_frame = ttk.Frame(params_frame)
        param_btn_frame.pack(fill=tk.X, pady=5)
        
        self.apply_params_btn = ttk.Button(
            param_btn_frame, 
            text="应用参数并重新检测", 
            command=self.apply_params_and_detect,
            state=tk.DISABLED
        )
        self.apply_params_btn.pack(fill=tk.X)
        
        ttk.Button(
            param_btn_frame, 
            text="恢复默认参数", 
            command=self.reset_params
        ).pack(fill=tk.X, pady=(5, 0))
        
        # ============ 深度分布统计 ============
        depth_stats_frame = ttk.LabelFrame(right_scrollable_frame, text="生物量分层统计", padding="10")
        depth_stats_frame.pack(fill=tk.X, pady=5, padx=10, anchor=tk.CENTER)
        
        # 添加一个标签来显示深度分布统计信息
        self.depth_stats_label = ttk.Label(
            depth_stats_frame, 
            text="检测完成后显示分层统计结果...",
            wraplength=280,  # 设置换行宽度
            justify=tk.LEFT
        )
        self.depth_stats_label.pack(fill=tk.X)
        
        # # 标注面板
        # annotate_frame = ttk.LabelFrame(right_scrollable_frame, text="目标标注", padding="10")
        # annotate_frame.pack(fill=tk.X, pady=5, padx=5)
        
        # # 当前目标信息
        # self.target_info_label = ttk.Label(annotate_frame, text="当前目标: --", font=("Arial", 10, "bold"))
        # self.target_info_label.pack(pady=5)
        
        # self.target_detail_label = ttk.Label(annotate_frame, text="位置: --\n面积: --", justify=tk.LEFT)
        # self.target_detail_label.pack(pady=5)
        
        # # 标注按钮
        # btn_frame = ttk.Frame(annotate_frame)
        # btn_frame.pack(fill=tk.X, pady=10)
        
        # self.jellyfish_btn = ttk.Button(btn_frame, text="✓ 是水母", command=lambda: self.annotate_target('jellyfish'), state=tk.DISABLED)
        # self.jellyfish_btn.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        # self.not_jellyfish_btn = ttk.Button(btn_frame, text="✗ 非水母", command=lambda: self.annotate_target('not_jellyfish'), state=tk.DISABLED)
        # self.not_jellyfish_btn.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        # # 导航按钮
        # nav_frame = ttk.Frame(annotate_frame)
        # nav_frame.pack(fill=tk.X, pady=5)
        
        # self.prev_target_btn = ttk.Button(nav_frame, text="◀ 上一个", command=self.prev_target, state=tk.DISABLED)
        # self.prev_target_btn.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        # self.next_target_btn = ttk.Button(nav_frame, text="下一个 ▶", command=self.next_target, state=tk.DISABLED)
        # self.next_target_btn.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        # # 跳转到目标
        # jump_frame = ttk.Frame(annotate_frame)
        # jump_frame.pack(fill=tk.X, pady=5)
        
        # ttk.Label(jump_frame, text="跳转到目标:").pack(side=tk.LEFT)
        # self.target_jump_var = tk.StringVar()
        # self.target_jump_entry = ttk.Entry(jump_frame, textvariable=self.target_jump_var, width=10)
        # self.target_jump_entry.pack(side=tk.LEFT, padx=5)
        # ttk.Button(jump_frame, text="跳转", command=self.jump_to_target).pack(side=tk.LEFT)
        
        # # 目标列表
        # list_frame = ttk.LabelFrame(right_scrollable_frame, text="目标列表", padding="10")
        # list_frame.pack(fill=tk.X, pady=5, padx=5)
        
        # # 创建带滚动条的列表（固定高度）
        # list_container = ttk.Frame(list_frame, height=200)
        # list_container.pack(fill=tk.X)
        # list_container.pack_propagate(False)
        
        # scrollbar = ttk.Scrollbar(list_container)
        # scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # self.target_listbox = tk.Listbox(list_container, yscrollcommand=scrollbar.set, font=("Consolas", 9), height=10)
        # self.target_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # scrollbar.config(command=self.target_listbox.yview)
        
        # self.target_listbox.bind('<<ListboxSelect>>', self.on_target_select)
    
    def load_aris_file(self):
        """加载ARIS文件"""
        filepath = filedialog.askopenfilename(
            title="选择ARIS文件",
            filetypes=[("ARIS files", "*.aris"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
        
        self.current_file = filepath
        self.file_label.config(text=Path(filepath).name)
        self.status_label.config(text="加载中...")
        
        # 创建输出文件夹
        self.output_folder = Path(filepath).parent / "output" / Path(filepath).stem
        self.output_folder.mkdir(parents=True, exist_ok=True)
        
        # 在新线程中处理
        thread = threading.Thread(target=self.process_aris_file, args=(filepath,))
        thread.start()
    
    def process_aris_file(self, filepath):
        """处理ARIS文件"""
        try:
            file_path = Path(filepath)
            
            # 读取文件头参数
            with open(filepath, 'rb') as f:
                version = struct.unpack('I', f.read(4))[0]
                f.seek(0x10, 0)
                num_beams = struct.unpack('I', f.read(4))[0]
                f.seek(0x18, 0)
                samples_per_beam = struct.unpack('I', f.read(4))[0]
            
            self.num_beams = num_beams
            self.samples_per_frame = samples_per_beam
            
            # 计算帧数
            file_size = file_path.stat().st_size
            frame_data_size = num_beams * samples_per_beam
            total_frame_size = 1024 + frame_data_size
            est_frames = max((file_size - self.HEADER_SIZE) // total_frame_size, 0)
            
            # 预分配数组
            profiles = np.zeros((est_frames, samples_per_beam), dtype=np.float32)
            
            # 添加 full frames 加载
            frames_list = []
            
            # 读取所有帧
            with open(filepath, 'rb') as f:
                f.read(self.HEADER_SIZE)
                
                for i in range(est_frames):
                    frame_offset = self.HEADER_SIZE + i * total_frame_size
                    f.seek(frame_offset + 1024, 0)
                    
                    buf = f.read(frame_data_size)
                    if len(buf) < frame_data_size:
                        break
                    
                    frame = np.frombuffer(buf, dtype=np.uint8)
                    frame = frame.reshape((samples_per_beam, num_beams))
                    frames_list.append(frame)  # 保存 full frame
                    profile = np.max(frame, axis=1)
                    profiles[i, :] = profile
                    
                    if (i + 1) % 100 == 0:
                        progress = ((i + 1) / est_frames) * 100
                        self.root.after(0, self.update_progress, progress, f"读取中 {i+1}/{est_frames}")
            
            self.frames_data = np.array(frames_list, dtype=np.uint8)  # 保存 frames_data
            self.profiles = profiles[:i+1, :]
            self.total_frames = i + 1
            
            # 保存CSV
            self.save_csv()
            
            # 更新UI
            self.root.after(0, self.init_display_after_load)
            self.root.after(0, self.update_progress, 0, "加载完成")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"处理文件时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
    
    def load_csv_file(self):
        """加载CSV文件"""
        filepath = filedialog.askopenfilename(
            title="选择CSV文件",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
        
        self.current_file = filepath
        self.file_label.config(text=Path(filepath).name)
        self.status_label.config(text="加载中...")
        
        # 创建输出文件夹
        self.output_folder = Path(filepath).parent / "output" / Path(filepath).stem
        self.output_folder.mkdir(parents=True, exist_ok=True)
        
        # 在新线程中处理
        thread = threading.Thread(target=self.process_csv_file, args=(filepath,))
        thread.start()
    
    def process_csv_file(self, filepath):
        """处理CSV文件"""
        try:
            df = pd.read_csv(filepath)
            self.profiles = df.iloc[:, 1:].values.astype(np.float32)
            self.total_frames = self.profiles.shape[0]
            self.samples_per_frame = self.profiles.shape[1]
            
            # 注意: CSV 没有 full frames_data，无法显示扇形图
            self.frames_data = None
            
            self.root.after(0, self.init_display_after_load)
            self.root.after(0, self.update_progress, 0, "加载完成")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"加载CSV时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
    
    def save_csv(self):
        """保存CSV文件"""
        if self.profiles is None or self.output_folder is None:
            return
        
        df = pd.DataFrame(self.profiles)
        df.columns = [f'Sample_{i}' for i in range(self.profiles.shape[1])]
        df.index.name = 'Frame'
        
        csv_path = self.output_folder / f"{Path(self.current_file).stem}.csv"
        df.to_csv(csv_path, encoding='utf-8-sig')
        print(f"已保存CSV: {csv_path}")
    
    def init_display_after_load(self):
        """加载后初始化显示"""
        if self.profiles is None:
            return
        
        # 更新信息
        self.info_labels['filename'].config(text=Path(self.current_file).name, foreground="black")
        self.info_labels['data_shape'].config(text=f"({self.total_frames}, {self.samples_per_frame})", foreground="black")
        
        # 更新滑动条
        max_start = max(0, self.total_frames - self.display_window)
        self.frame_slider.config(to=max_start)
        self.frame_slider.set(0)
        
        # 启用检测按钮和参数应用按钮
        self.detect_button.config(state=tk.NORMAL)
        self.apply_params_btn.config(state=tk.NORMAL)
        
        # 显示数据
        self.current_start_frame = 0
        self.update_display()
    
    def apply_params_and_detect(self):
        """应用参数并重新检测"""
        if self.profiles is None:
            messagebox.showwarning("警告", "请先加载数据")
            return
        
        # 更新所有参数
        self.params.BACKGROUND_WINDOW = int(self.param_vars['BACKGROUND_WINDOW'].get())
        self.params.WATER_START = int(self.param_vars['WATER_START'].get())
        self.params.WATER_END = int(self.param_vars['WATER_END'].get())
        self.params.VALID_REGION_TOP = int(self.param_vars['VALID_REGION_TOP'].get())
        self.params.THRESHOLD_PERCENTILE = int(self.param_vars['THRESHOLD_PERCENTILE'].get())
        self.params.MIN_OBJECT_SIZE = int(self.param_vars['MIN_OBJECT_SIZE'].get())
        self.params.MIN_ASPECT_RATIO = float(self.param_vars['MIN_ASPECT_RATIO'].get())
        
        # 水底检测参数
        self.params.BOTTOM_MIN_DEPTH = int(self.param_vars['BOTTOM_MIN_DEPTH'].get())
        self.params.BOTTOM_INTENSITY_PERCENTILE = int(self.param_vars['BOTTOM_INTENSITY_PERCENTILE'].get())
        smooth_window = int(self.param_vars['BOTTOM_SMOOTH_WINDOW'].get())
        # 确保平滑窗口是奇数
        if smooth_window % 2 == 0:
            smooth_window += 1
        self.params.BOTTOM_SMOOTH_WINDOW = smooth_window
        self.params.BOTTOM_SAFETY_MARGIN = int(self.param_vars['BOTTOM_SAFETY_MARGIN'].get())
        
        # 打印参数确认
        print("\n" + "=" * 50)
        print("应用新参数:")
        print(f"  背景窗口: {self.params.BACKGROUND_WINDOW}")
        print(f"  水体范围: {self.params.WATER_START} - {self.params.WATER_END}")
        print(f"  上有效边界: {self.params.VALID_REGION_TOP}")
        print(f"  阈值百分位: {self.params.THRESHOLD_PERCENTILE}")
        print(f"  最小目标: {self.params.MIN_OBJECT_SIZE}")
        print(f"  最小长宽比: {self.params.MIN_ASPECT_RATIO}")
        print(f"  水底最小深度: {self.params.BOTTOM_MIN_DEPTH}")
        print(f"  水底亮度阈值: {self.params.BOTTOM_INTENSITY_PERCENTILE}")
        print(f"  水底平滑窗口: {self.params.BOTTOM_SMOOTH_WINDOW}")
        print(f"  水底安全边距: {self.params.BOTTOM_SAFETY_MARGIN}")
        print("=" * 50 + "\n")
        
        # 清除之前的标注
        if self.targets:
            result = messagebox.askyesno("确认", "重新检测将清除现有标注，是否继续？")
            if not result:
                return
        
        # 重置目标和标注
        self.targets = []
        self.current_target_idx = 0
        
        # 开始检测
        self.start_detection()
    
    def reset_params(self):
        """恢复默认参数"""
        default_params = DetectionParams()
        
        self.param_vars['BACKGROUND_WINDOW'].set(default_params.BACKGROUND_WINDOW)
        self.param_vars['WATER_START'].set(default_params.WATER_START)
        self.param_vars['WATER_END'].set(default_params.WATER_END)
        self.param_vars['VALID_REGION_TOP'].set(default_params.VALID_REGION_TOP)
        self.param_vars['THRESHOLD_PERCENTILE'].set(default_params.THRESHOLD_PERCENTILE)
        self.param_vars['MIN_OBJECT_SIZE'].set(default_params.MIN_OBJECT_SIZE)
        self.param_vars['MIN_ASPECT_RATIO'].set(default_params.MIN_ASPECT_RATIO)
        self.param_vars['BOTTOM_MIN_DEPTH'].set(default_params.BOTTOM_MIN_DEPTH)
        self.param_vars['BOTTOM_INTENSITY_PERCENTILE'].set(default_params.BOTTOM_INTENSITY_PERCENTILE)
        self.param_vars['BOTTOM_SMOOTH_WINDOW'].set(default_params.BOTTOM_SMOOTH_WINDOW)
        self.param_vars['BOTTOM_SAFETY_MARGIN'].set(default_params.BOTTOM_SAFETY_MARGIN)
        
        messagebox.showinfo("提示", "参数已恢复为默认值")
    
    def start_detection(self):
        """开始检测"""
        if self.profiles is None:
            messagebox.showwarning("警告", "请先加载数据")
            return
        
        # 禁用所有检测相关按钮，防止重复点击
        self.detect_button.config(state=tk.DISABLED)
        self.apply_params_btn.config(state=tk.DISABLED)
        self.status_label.config(text="检测中...")
        
        thread = threading.Thread(target=self.run_detection)
        thread.start()
    
    def run_detection(self):
        """执行检测"""
        try:
            self.root.after(0, self.update_progress, 10, "开始检测...")
            
            # 计算背景
            self.background = ndi.minimum_filter1d(self.profiles, self.params.BACKGROUND_WINDOW, axis=0)
            
            # 执行检测
            self.binary_result, self.bottom_line, self.threshold = detect_jellyfish(self.profiles, self.params)
            
            self.root.after(0, self.update_progress, 70, "提取目标信息...")
            
            # 提取目标信息
            self.extract_targets()
            
            self.root.after(0, self.update_progress, 90, "更新显示...")
            
            # 更新UI
            self.root.after(0, self.update_after_detection)
            self.root.after(0, self.update_progress, 100, "检测完成")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"检测时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
            self.root.after(0, self.detect_button.config, {'state': tk.NORMAL})
            self.root.after(0, self.apply_params_btn.config, {'state': tk.NORMAL})
    
    def extract_targets(self):
        """提取目标信息，包括每帧的样本范围"""
        self.targets = []
        
        if self.binary_result is None:
            return
        
        # 标记连通区域
        labeled, num_targets = label(self.binary_result, return_num=True)
        props = regionprops(labeled)
        
        for idx, prop in enumerate(props):
            # 获取边界框
            min_row, min_col, max_row, max_col = prop.bbox
            
            # 创建目标信息
            target = TargetInfo(
                target_id=idx + 1,
                frame_start=min_row,
                frame_end=max_row,
                sample_start=min_col,
                sample_end=max_col,
                centroid_frame=prop.centroid[0],
                centroid_sample=prop.centroid[1],
                area=prop.area,
                bbox=prop.bbox
            )
            
            # 获取轮廓
            target_mask = labeled == prop.label
            contours = find_contours(target_mask.T.astype(float), 0.5)
            if contours:
                target.contour = contours[0]  # 取第一个轮廓
            
            # 提取每帧的样本范围信息
            for frame_idx in range(min_row, max_row):
                # 获取该帧中属于该目标的像素
                frame_mask = target_mask[frame_idx, :]
                if np.any(frame_mask):
                    # 找到该帧中目标的样本范围
                    sample_indices = np.where(frame_mask)[0]
                    sample_min = sample_indices.min()
                    sample_max = sample_indices.max()
                    pixel_count = len(sample_indices)
                    
                    # 获取原始数据的均值
                    mean_value = self.profiles[frame_idx, sample_indices].mean() if self.profiles is not None else 0
                    
                    target.frame_samples[frame_idx] = (sample_min, sample_max, pixel_count, mean_value)
            
            self.targets.append(target)
    
    def calculate_depth_distribution(self):
        """计算目标在深度上的分布"""
        if not self.targets or self.samples_per_frame == 0:
            return "没有检测到目标或数据未加载"
        
        # 计算每个1米深度层的目标数
        depth_ranges = {}  # 存储每个深度层的目标数
        total_targets = len(self.targets)
        
        for target in self.targets:
            # 使用目标的质心深度（以米为单位）
            depth_m = target.centroid_sample * 0.0055
            depth_key = f"{int(depth_m)}-{int(depth_m)+1}m"
            
            if depth_key not in depth_ranges:
                depth_ranges[depth_key] = 0
            depth_ranges[depth_key] += 1
        
        # 生成统计信息文本
        if not depth_ranges:
            return "没有检测到目标"
        
        # 按深度排序
        sorted_depths = sorted(depth_ranges.items(), 
                              key=lambda x: int(x[0].split('-')[0]))
        
        # 计算每个深度层的百分比
        stats = [f"总计 {total_targets} 个目标"]
        for depth_range, count in sorted_depths:
            percentage = (count / total_targets) * 100
            stats.append(f"{depth_range}: {count}个（占总数的{percentage:.1f}%）")

        return "\n".join(stats)
    
    def update_after_detection(self):
        """检测后更新UI"""
        try:
            # 更新目标数量
            if 'target_count' in self.info_labels:
                self.info_labels['target_count'].config(text=str(len(self.targets)), foreground="blue")
                self.info_labels['annotated_count'].config(text="0", foreground="blue")
            
            # 更新目标列表
            # self.update_target_list()
            
            # 更新深度分布统计
            if hasattr(self, 'depth_stats_label') and self.depth_stats_label:
                try:
                    stats = self.calculate_depth_distribution()
                    self.depth_stats_label.config(text=stats)
                    self.depth_stats_label.update()  # 强制更新标签
                except Exception as e:
                    print(f"更新深度统计时出错: {str(e)}")
            
            # 启用标注按钮
            if self.targets:
                if hasattr(self, 'jellyfish_btn'):
                    self.jellyfish_btn.config(state=tk.NORMAL)
                    self.not_jellyfish_btn.config(state=tk.NORMAL)
                    self.prev_target_btn.config(state=tk.NORMAL)
                    self.next_target_btn.config(state=tk.NORMAL)
                self.current_target_idx = 0
                self.update_current_target_info()
            
            # 启用保存按钮和检测按钮
            if hasattr(self, 'save_button'):
                self.save_button.config(state=tk.NORMAL)
                self.detect_button.config(state=tk.NORMAL)
                self.apply_params_btn.config(state=tk.NORMAL)
            
            # 更新显示
            self.update_display()
            
        except Exception as e:
            print(f"更新UI时出错: {str(e)}")
            # 仍然尝试更新显示，即使其他部分出错
            self.update_display()
    
    def update_target_list(self):
        """更新目标列表"""
        self.target_listbox.delete(0, tk.END)
        
        for target in self.targets:
            status = "?" if target.label is None else ("✓" if target.label == 'jellyfish' else "✗")
            text = f"[{status}] #{target.id}: F{target.frame_start}-{target.frame_end}, S{target.sample_start}-{target.sample_end}"
            self.target_listbox.insert(tk.END, text)
    
    def update_current_target_info(self):
        """更新当前目标信息"""
        if not self.targets or self.current_target_idx >= len(self.targets):
            self.target_info_label.config(text="当前目标: --")
            self.target_detail_label.config(text="位置: --\n面积: --")
            return
        
        target = self.targets[self.current_target_idx]
        self.target_info_label.config(text=f"当前目标: #{target.id} / {len(self.targets)}")
        
        # 统计帧数
        num_frames = len(target.frame_samples)
        label_text = "水母" if target.label == 'jellyfish' else ("非水母" if target.label == 'not_jellyfish' else "未标注")
        
        self.target_detail_label.config(
            text=f"帧范围: {target.frame_start} - {target.frame_end-1}\n"
                 f"跨越帧数: {num_frames} 帧\n"
                 f"采样范围: {target.sample_start} - {target.sample_end}\n"
                 f"质心: ({target.centroid_frame:.1f}, {target.centroid_sample:.1f})\n"
                 f"面积: {target.area} 像素\n"
                 f"标注: {label_text}"
        )
        
        # 高亮列表项
        self.target_listbox.selection_clear(0, tk.END)
        self.target_listbox.selection_set(self.current_target_idx)
        self.target_listbox.see(self.current_target_idx)
        
        # 跳转到目标所在帧
        self.jump_to_target_frame(target)
    
    def jump_to_target_frame(self, target):
        """跳转到目标所在帧"""
        # 计算目标中心帧
        center_frame = int(target.centroid_frame)
        
        # 计算起始帧，使目标在显示窗口中间
        start_frame = center_frame - self.display_window // 2
        start_frame = max(0, min(start_frame, self.total_frames - self.display_window))
        
        self.current_start_frame = start_frame
        self.frame_slider.set(start_frame)
        self.update_display()
    
    def annotate_target(self, label_type):
        """标注目标"""
        if not self.targets or self.current_target_idx >= len(self.targets):
            return
        
        target = self.targets[self.current_target_idx]
        target.label = label_type
        
        # 自动保存单个目标的标注结果（防止丢失）
        self.auto_save_single_annotation(target)
        
        # 更新列表
        self.update_target_list()
        
        # 更新已标注数量
        annotated = sum(1 for t in self.targets if t.label is not None)
        self.info_labels['annotated_count'].config(text=str(annotated))
        
        # 更新显示
        self.update_current_target_info()
        self.update_display()
        
        # 自动跳到下一个
        self.next_target()
    
    def auto_save_single_annotation(self, target):
        """自动保存单个目标的标注结果（重新标注时只保留最新结果）"""
        if self.output_folder is None:
            return
        
        # 创建单个标注文件夹
        single_folder = self.output_folder / "annotations_single"
        single_folder.mkdir(parents=True, exist_ok=True)
        
        # 先删除该目标之前的标注文件（如果存在）
        old_files = list(single_folder.glob(f"target_{target.id:04d}_*.txt"))
        for old_file in old_files:
            old_file.unlink()
            print(f"已删除旧标注: {old_file.name}")
        
        # 文件名：target_目标ID_标签.txt
        label_cn = "jellyfish" if target.label == 'jellyfish' else "not_jellyfish"
        filename = f"target_{target.id:04d}_{label_cn}.txt"
        filepath = single_folder / filename
        
        # 写入标注内容
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"# 目标 #{target.id} 标注结果\n")
            f.write(f"# 文件: {Path(self.current_file).name}\n")
            f.write(f"# 标注时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# 标签: {'水母' if target.label == 'jellyfish' else '非水母'}\n")
            f.write("#" + "=" * 50 + "\n\n")
            
            # 目标基本信息
            f.write(f"target_id: {target.id}\n")
            f.write(f"label: {target.label}\n")
            f.write(f"label_id: {0 if target.label == 'jellyfish' else 1}\n")
            f.write(f"frame_start: {target.frame_start}\n")
            f.write(f"frame_end: {target.frame_end}\n")
            f.write(f"sample_start: {target.sample_start}\n")
            f.write(f"sample_end: {target.sample_end}\n")
            f.write(f"centroid_frame: {target.centroid_frame:.2f}\n")
            f.write(f"centroid_sample: {target.centroid_sample:.2f}\n")
            f.write(f"area: {target.area}\n")
            f.write(f"num_frames: {len(target.frame_samples)}\n\n")
            
            # 逐帧信息
            f.write("# 逐帧详细信息\n")
            f.write("# frame, sample_start, sample_end, pixel_count, mean_intensity\n")
            for frame_idx, (s_min, s_max, px_count, mean_val) in sorted(target.frame_samples.items()):
                f.write(f"{frame_idx}, {s_min}, {s_max}, {px_count}, {mean_val:.2f}\n")
        
        print(f"已自动保存: {filepath}")
    
    def prev_target(self):
        """上一个目标"""
        if self.current_target_idx > 0:
            self.current_target_idx -= 1
            self.update_current_target_info()
    
    def next_target(self):
        """下一个目标"""
        if self.current_target_idx < len(self.targets) - 1:
            self.current_target_idx += 1
            self.update_current_target_info()
    
    def jump_to_target(self):
        """跳转到指定目标"""
        try:
            target_id = int(self.target_jump_var.get())
            if 1 <= target_id <= len(self.targets):
                self.current_target_idx = target_id - 1
                self.update_current_target_info()
        except ValueError:
            pass
    
    def on_target_select(self, event):
        """目标列表选择事件"""
        selection = self.target_listbox.curselection()
        if selection:
            self.current_target_idx = selection[0]
            self.update_current_target_info()
    
    def on_slider_change(self, value):
        """滑动条变化"""
        if self.profiles is None:
            return
        
        new_start = int(float(value))
        if new_start != self.current_start_frame:
            self.current_start_frame = new_start
            self.update_display()
    
    def on_window_size_change(self):
        """窗口大小变化"""
        if self.profiles is None:
            return
        
        self.display_window = self.window_var.get()
        max_start = max(0, self.total_frames - self.display_window)
        self.frame_slider.config(to=max_start)
        
        if self.current_start_frame > max_start:
            self.current_start_frame = max_start
            self.frame_slider.set(self.current_start_frame)
        
        self.update_display()
    
    def toggle_display_mode(self):
        """切换显示模式"""
        if self.display_mode == 'normal':
            self.display_mode = 'binary'
            self.display_mode_var.set("二值化黑白图")
        else:
            self.display_mode = 'normal'
            self.display_mode_var.set("彩色叠加图")
        
        self.update_display()
    
    def jump_frames(self, delta):
        """跳转帧"""
        if self.profiles is None:
            return
        
        new_start = self.current_start_frame + delta
        max_start = max(0, self.total_frames - self.display_window)
        new_start = max(0, min(new_start, max_start))
        
        self.frame_slider.set(new_start)
    
    def set_start_frame(self, frame):
        """设置起始帧"""
        if self.profiles is None:
            return
        
        max_start = max(0, self.total_frames - self.display_window)
        frame = max(0, min(frame, max_start))
        self.frame_slider.set(frame)
    
    def update_display(self):
        """更新显示"""
        if self.profiles is None:
            return
        
        start_frame = self.current_start_frame
        end_frame = min(start_frame + self.display_window, self.total_frames)
        
        # 更新范围标签
        self.range_label.config(text=f"显示帧: {start_frame} - {end_frame-1} / 总帧数: {self.total_frames}")
        
        # 提取数据切片
        data_slice = self.profiles[start_frame:end_frame, :]
        
        # 清除旧图
        self.ax1.clear()
        self.ax2.clear()
        
        # 上图：原始数据
        im1 = self.ax1.imshow(
            data_slice.T, aspect='auto', cmap='viridis', origin='upper',
            extent=[start_frame, end_frame-1, self.samples_per_frame-1, 0]
        )
        self.ax1.set_title(f"原始声呐数据 (Frame {start_frame} - {end_frame-1})")
        self.ax1.set_xlabel("Frame Index")
        self.ax1.set_ylabel("Depth (m)")
        
        # 设置y轴刻度为整数深度值（米）
        max_depth = self.samples_per_frame * 0.0055
        depth_step = 1.0  # 1米间隔
        tick_vals = np.arange(0, max_depth + depth_step, depth_step)
        sample_ticks = tick_vals / 0.0055
        sample_ticks = [tick for tick in sample_ticks if 0 <= tick < self.samples_per_frame]
        self.ax1.set_yticks(sample_ticks)
        self.ax1.set_yticklabels([f"{int(tick*0.0055)}" for tick in sample_ticks])
        
        # 下图：检测结果（根据显示模式）
        if self.display_mode == 'binary' and self.binary_result is not None:
            # 二值化黑白图模式
            binary_slice = self.binary_result[start_frame:end_frame, :]
            self.ax2.imshow(
                binary_slice.T, aspect='auto', cmap='gray', origin='upper',
                extent=[start_frame, end_frame-1, self.samples_per_frame-1, 0],
                vmin=0, vmax=1
            )
            self.ax2.set_ylabel("Depth (m)")
            # 设置y轴刻度为整数深度值（米）
            max_depth = self.samples_per_frame * 0.0055
            depth_step = 1.0  # 1米间隔
            tick_vals = np.arange(0, max_depth + depth_step, depth_step)
            sample_ticks = tick_vals / 0.0055
            sample_ticks = [tick for tick in sample_ticks if 0 <= tick < self.samples_per_frame]
            self.ax2.set_yticks(sample_ticks)
            self.ax2.set_yticklabels([f"{int(tick*0.0055)}" for tick in sample_ticks])
            self.ax2.set_facecolor('black')
            
            # 绘制水底线（青色）
            if self.bottom_line is not None:
                bottom_slice = self.bottom_line[start_frame:end_frame]
                frame_indices = np.arange(start_frame, end_frame)
                self.ax2.plot(frame_indices, bottom_slice, color='cyan', linewidth=2, label='水底线', alpha=0.9)
            
            # 绘制上有效区域线
            valid_top = self.params.VALID_REGION_TOP
            if valid_top > 0:
                self.ax2.axhline(y=valid_top, color='magenta', linewidth=2, linestyle='--', label='上有效边界', alpha=0.9)
        else:
            # 正常彩色叠加图模式
            im2 = self.ax2.imshow(
                data_slice.T, aspect='auto', cmap='viridis', origin='upper',
                extent=[start_frame, end_frame-1, self.samples_per_frame-1, 0]
            )
            self.ax2.set_ylabel("Depth (m)")
            # 设置y轴刻度为整数深度值（米）
            max_depth = self.samples_per_frame * 0.0055
            depth_step = 1.0  # 1米间隔
            tick_vals = np.arange(0, max_depth + depth_step, depth_step)
            sample_ticks = tick_vals / 0.0055
            sample_ticks = [tick for tick in sample_ticks if 0 <= tick < self.samples_per_frame]
            self.ax2.set_yticks(sample_ticks)
            self.ax2.set_yticklabels([f"{int(tick*0.0055)}" for tick in sample_ticks])
            
            # 叠加检测结果轮廓
            if self.binary_result is not None:
                binary_slice = self.binary_result[start_frame:end_frame, :]
                contours = find_contours(binary_slice.T.astype(float), 0.5)
                
                for contour in contours:
                    contour_frames = contour[:, 1] + start_frame
                    contour_samples = contour[:, 0]
                    self.ax2.plot(contour_frames, contour_samples, color='red', linewidth=1.5, alpha=0.8)
            
            # 绘制水底线
            if self.bottom_line is not None:
                bottom_slice = self.bottom_line[start_frame:end_frame]
                frame_indices = np.arange(start_frame, end_frame)
                self.ax2.plot(frame_indices, bottom_slice, color='cyan', linewidth=2, label='水底线', alpha=0.9)
            
            # 绘制上有效区域线（如果设置了非零值）
            valid_top = self.params.VALID_REGION_TOP
            if valid_top > 0:
                self.ax2.axhline(y=valid_top, color='magenta', linewidth=2, linestyle='--', label='上有效边界', alpha=0.9)
            
            # 标记目标编号
            if self.targets:
                for target in self.targets:
                    # 只显示在当前范围内的目标
                    if target.frame_start < end_frame and target.frame_end > start_frame:
                        # 在质心位置标记编号
                        if start_frame <= target.centroid_frame < end_frame:
                            color = 'yellow' if target.label is None else ('lime' if target.label == 'jellyfish' else 'red')
                            self.ax2.plot(target.centroid_frame, target.centroid_sample, 'o', 
                                         color=color, markersize=8, alpha=0.8)
                            self.ax2.annotate(f'#{target.id}', 
                                             (target.centroid_frame, target.centroid_sample),
                                             xytext=(5, 5), textcoords='offset points',
                                             fontsize=8, color='white', fontweight='bold',
                                             bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.7))
        
        # 高亮当前目标（两种模式都显示）
        if self.targets and self.current_target_idx < len(self.targets):
            current_target = self.targets[self.current_target_idx]
            if current_target.contour is not None and start_frame <= current_target.centroid_frame < end_frame:
                # 在原始图上也显示当前目标
                if current_target.frame_start < end_frame and current_target.frame_end > start_frame:
                    # 绘制高亮边框
                    rect = mpatches.Rectangle(
                        (current_target.frame_start, current_target.sample_start),
                        current_target.frame_end - current_target.frame_start,
                        current_target.sample_end - current_target.sample_start,
                        linewidth=3, edgecolor='yellow', facecolor='none', linestyle='--'
                    )
                    self.ax1.add_patch(rect)
        
        # 设置标题
        mode_text = "二值化黑白图" if self.display_mode == 'binary' else "彩色叠加图"
        self.ax2.set_title(f"目标检测结果 - {mode_text} (共 {len(self.targets)} 个目标)")
        self.ax2.set_xlabel("Frame Index")
        self.ax2.set_ylabel("Depth (m)")
        
        if self.bottom_line is not None:
            self.ax2.legend(loc='lower right', fontsize=9)
        
        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()
        
        # 更新扇形图
        self.display_fan()
    
    def create_fan_image(self, frame_data):
        """创建梯形扇形图像"""
        samples, beams = frame_data.shape

        img_height = 800
        img_width = 400
        img = np.zeros((img_height, img_width), dtype=np.uint8)

        top_width_ratio = 0.1
        bottom_width_ratio = 0.95
        top_margin = 20

        for sample_idx in range(samples):
            y_ratio = sample_idx / max(samples - 1, 1)
            y = int(top_margin + y_ratio * (img_height - top_margin - 10))
            if y >= img_height:
                continue

            current_width_ratio = top_width_ratio + y_ratio * (bottom_width_ratio - top_width_ratio)
            current_width = int(img_width * current_width_ratio)
            x_start = (img_width - current_width) // 2

            if current_width > 0:
                beam_indices = np.linspace(0, beams - 1, current_width)
                for i, beam_idx_float in enumerate(beam_indices):
                    x = x_start + i
                    if 0 <= x < img_width:
                        beam_idx = int(beam_idx_float)
                        if beam_idx < beams - 1:
                            frac = beam_idx_float - beam_idx
                            value = (1 - frac) * frame_data[sample_idx, beam_idx] + frac * frame_data[sample_idx, beam_idx + 1]
                        else:
                            value = frame_data[sample_idx, beam_idx]
                        img[y, x] = int(value)

        kernel = np.ones((2, 2), np.uint8)
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        img = cv2.GaussianBlur(img, (3, 3), 0)

        return Image.fromarray(img, mode='L')
    
    def display_fan(self):
        """显示扇形图（使用当前起始帧）"""
        if self.frames_data is None:
            return

        # 使用起始帧作为显示（可调整为窗口中心）
        frame_idx = self.current_start_frame
        if frame_idx >= self.total_frames:
            return

        frame_data = self.frames_data[frame_idx]
        
        fan_gray = self.create_fan_image(frame_data)
        fan_pil = Image.merge("RGB", (fan_gray, fan_gray, fan_gray))
        
        if self.binary_result is not None and self.background is not None and self.threshold is not None:
            draw = ImageDraw.Draw(fan_pil, "RGBA")
            samples = self.samples_per_frame
            beams = self.num_beams
            img_width, img_height = fan_pil.size
            top_width_ratio = 0.1  # 与create_fan_image中的设置一致
            bottom_width_ratio = 0.95  # 与create_fan_image中的设置一致
            top_margin = 20  # 与create_fan_image中的设置一致
            
            # 绘制水底线
            if self.bottom_line is not None:
                bottom_sample = self.bottom_line[frame_idx]
                if not np.isnan(bottom_sample):
                    y = int(top_margin + (bottom_sample / max(samples - 1, 1)) * (img_height - top_margin - 10))
                    draw.line([(0, y), (img_width, y)], fill="cyan", width=2)
            
            # 获取当前帧的目标
            targets_in_frame = [t for t in self.targets if frame_idx in t.frame_samples]
            binary_row = self.binary_result[frame_idx, :]
            background_row = self.background[frame_idx, :]
            
            current_target_id = self.targets[self.current_target_idx].id if 0 <= self.current_target_idx < len(self.targets) else -1
            
            for target in targets_in_frame:
                sample_min, sample_max, _, _ = target.frame_samples[frame_idx]
                
                # 计算中心 sample
                center_sample = int((sample_min + sample_max) / 2)

                # 获取目标区域的强度分布
                target_data = frame_data[sample_min:sample_max+1, :]
                if target_data.shape[0] == 0:
                    continue
                sum_over_s = np.sum(target_data, axis=0)

                # 找到强度最大的beam作为中心
                center_beam = np.argmax(sum_over_s)

                # 【改进】使用目标的实际深度跨度，并应用缩放因子
                # 计算目标在该帧的实际深度跨度
                sample_span = sample_max - sample_min

                # 应用缩放因子，向周围等比放大
                # box_scale 控制框的大小（1.5表示放大1.5倍）
                scaled_span = sample_span * self.box_scale

                # 限制最大跨度，避免过大（最多80个sample）
                max_span = 80
                scaled_span = min(scaled_span, max_span)

                # 确保最小跨度，避免框太小（至少20个sample）
                min_span = 20
                scaled_span = max(scaled_span, min_span)

                # 以中心为基准，向上下扩展
                half_span = scaled_span / 2
                sample_min_box = max(0, int(center_sample - half_span))
                sample_max_box = min(samples - 1, int(center_sample + half_span))

                # 计算框的像素高度
                y_min = int(top_margin + (sample_min_box / max(samples - 1, 1)) * (img_height - top_margin - 10))
                y_max = int(top_margin + (sample_max_box / max(samples - 1, 1)) * (img_height - top_margin - 10))
                height_px = y_max - y_min
                if height_px <= 0:
                    continue

                # 计算中点位置的扇形图宽度
                y_ratio_mid = (center_sample / max(samples - 1, 1))
                current_width_mid = int(img_width * (top_width_ratio + y_ratio_mid * (bottom_width_ratio - top_width_ratio)))

                # 计算beam宽度，使框接近正方形
                beam_width = height_px * (beams - 1) / current_width_mid * self.box_scale

                # 限制beam宽度范围
                min_beam_width = beams * 0.1  # 至少10%的beam宽度
                max_beam_width = beams * 0.4  # 最多40%的beam宽度
                beam_width = max(min_beam_width, min(beam_width, max_beam_width))

                beam_min = max(0, center_beam - beam_width / 2)
                beam_max = min(beams - 1, center_beam + beam_width / 2)
                
                # 上边
                y_ratio_top = sample_min / max(samples - 1, 1)
                current_width_top = int(img_width * (top_width_ratio + y_ratio_top * (bottom_width_ratio - top_width_ratio)))
                x_start_top = (img_width - current_width_top) // 2
                x_left_top = x_start_top + int((beam_min / (beams - 1)) * (current_width_top - 1))
                x_right_top = x_start_top + int((beam_max / (beams - 1)) * (current_width_top - 1))
                
                # 下边
                y_ratio_bottom = sample_max / max(samples - 1, 1)
                current_width_bottom = int(img_width * (top_width_ratio + y_ratio_bottom * (bottom_width_ratio - top_width_ratio)))
                x_start_bottom = (img_width - current_width_bottom) // 2
                x_left_bottom = x_start_bottom + int((beam_min / (beams - 1)) * (current_width_bottom - 1))
                x_right_bottom = x_start_bottom + int((beam_max / (beams - 1)) * (current_width_bottom - 1))
                
                # 绘制梯形边框
                color = "yellow" if target.id == current_target_id else "red"
                width = 3 if target.id == current_target_id else 1
                draw.polygon(
                    [(x_left_top, y_min), (x_right_top, y_min), (x_right_bottom, y_max), (x_left_bottom, y_max)],
                    outline=color, width=width
                )
                
                # 添加标签
                # y_ratio_mid = center_sample / max(samples - 1, 1)
                # current_width_mid = int(img_width * (top_width_ratio + y_ratio_mid * (bottom_width_ratio - top_width_ratio)))
                # x_start_mid = (img_width - current_width_mid) // 2
                # mid_beam = (beam_min + beam_max) / 2
                # x_mid = x_start_mid + int((mid_beam / (beams - 1)) * (current_width_mid - 1))
                # y_mid = int(top_margin + y_ratio_mid * (img_height - top_margin - 10))
                # draw.text((x_mid, y_mid - 15), f"#{target.id}", fill="white")
        
        self.fan_canvas.update()
        canvas_width = self.fan_canvas.winfo_width()
        canvas_height = self.fan_canvas.winfo_height()
        
        img_width, img_height = fan_pil.size
        scale = min(canvas_width / img_width, canvas_height / img_height)
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        resized_img = fan_pil.resize((new_width, new_height), Image.LANCZOS)
        self.fan_image_ref = ImageTk.PhotoImage(resized_img)
        
        x = (canvas_width - new_width) // 2
        y = (canvas_height - new_height) // 2
        
        if self.fan_image_id:
            self.fan_canvas.delete(self.fan_image_id)
        self.fan_image_id = self.fan_canvas.create_image(x, y, image=self.fan_image_ref, anchor=tk.NW)
    
    def toggle_play(self):
        """切换播放状态"""
        if self.profiles is None or self.binary_result is None:
            messagebox.showwarning("警告", "请先加载数据并完成检测")
            return
        
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_button.config(text="⏸ 暂停")
            self.play_next_frame()
        else:
            self.play_button.config(text="▶ 播放")
            if self.play_timer:
                self.root.after_cancel(self.play_timer)
                self.play_timer = None
    
    def play_next_frame(self):
        """播放下一帧"""
        if self.current_start_frame + 1 < self.total_frames - self.display_window + 1:
            self.current_start_frame += 1
            self.frame_slider.set(self.current_start_frame)
            self.update_display()
        
        if self.is_playing:
            delay = 1000 // self.play_speed
            self.play_timer = self.root.after(delay, self.play_next_frame)
    
    def on_speed_change(self):
        """更新播放速度"""
        self.play_speed = self.speed_var.get()
    
    def save_all_results(self):
        """保存所有结果"""
        if self.profiles is None or self.output_folder is None:
            messagebox.showwarning("警告", "没有数据可保存")
            return
        
        try:
            # 1. 保存逐帧标注CSV（主要格式）
            self.save_frame_annotations_csv()
            
            # 2. 保存YOLO格式标注
            self.save_yolo_annotations()
            
            # 3. 保存详细JSON
            self.save_json_annotations()
            
            # 4. 保存可视化图片
            self.save_visualization()
            
            messagebox.showinfo("完成", f"结果已保存到:\n{self.output_folder}")
            
        except Exception as e:
            messagebox.showerror("错误", f"保存时出错:\n{str(e)}")
    
    def save_frame_annotations_csv(self):
        """保存逐帧标注CSV - 每个目标的每一帧单独一行"""
        csv_path = self.output_folder / "annotations_per_frame.csv"
        
        # 收集所有帧标注
        all_annotations = []
        for target in self.targets:
            if target.label is not None:  # 只保存已标注的目标
                for frame_idx, (sample_min, sample_max, pixel_count, mean_value) in target.frame_samples.items():
                    all_annotations.append({
                        'target_id': target.id,
                        'frame': frame_idx,
                        'sample_start': sample_min,
                        'sample_end': sample_max,
                        'sample_center': (sample_min + sample_max) // 2,
                        'sample_width': sample_max - sample_min,
                        'pixel_count': pixel_count,
                        'mean_intensity': round(mean_value, 2),
                        'label': target.label,
                        'label_id': 0 if target.label == 'jellyfish' else 1
                    })
        
        # 按帧号和目标ID排序
        all_annotations.sort(key=lambda x: (x['frame'], x['target_id']))
        
        # 保存为CSV
        if all_annotations:
            df = pd.DataFrame(all_annotations)
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"已保存逐帧标注CSV: {csv_path}")
            print(f"  - 共 {len(all_annotations)} 条标注记录")
            print(f"  - 涉及 {len(set(a['target_id'] for a in all_annotations))} 个目标")
        else:
            print("没有已标注的目标，跳过逐帧标注CSV")
        
        # 同时保存一个更简洁的格式（类似用户描述的）
        txt_path = self.output_folder / "annotations_readable.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("# ARIS水母标注结果\n")
            f.write(f"# 文件: {Path(self.current_file).name}\n")
            f.write(f"# 总帧数: {self.total_frames}, 采样数: {self.samples_per_frame}\n")
            f.write(f"# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("#" + "=" * 60 + "\n")
            f.write("# 格式: 帧号, 样本起始, 样本结束, 标签, 目标ID\n")
            f.write("#" + "=" * 60 + "\n\n")
            
            current_target = None
            for ann in all_annotations:
                if ann['target_id'] != current_target:
                    current_target = ann['target_id']
                    f.write(f"\n# === 目标 #{ann['target_id']} ({ann['label']}) ===\n")
                
                label_cn = "水母" if ann['label'] == 'jellyfish' else "非水母"
                f.write(f"帧{ann['frame']}, 样本{ann['sample_start']}-{ann['sample_end']}, label={label_cn}\n")
        
        print(f"已保存可读标注文件: {txt_path}")
    
    def save_yolo_annotations(self):
        """保存YOLO格式标注"""
        yolo_path = self.output_folder / "annotations_yolo.txt"
        
        with open(yolo_path, 'w') as f:
            for target in self.targets:
                if target.label is not None:
                    yolo_line = target.to_yolo_format(self.total_frames, self.samples_per_frame)
                    f.write(yolo_line + '\n')
        
        print(f"已保存YOLO标注: {yolo_path}")
    
    def save_json_annotations(self):
        """保存详细JSON标注"""
        json_path = self.output_folder / "annotations_detail.json"
        
        data = {
            'file': str(self.current_file),
            'total_frames': self.total_frames,
            'samples_per_frame': self.samples_per_frame,
            'total_targets': len(self.targets),
            'annotated_targets': sum(1 for t in self.targets if t.label is not None),
            'jellyfish_count': sum(1 for t in self.targets if t.label == 'jellyfish'),
            'not_jellyfish_count': sum(1 for t in self.targets if t.label == 'not_jellyfish'),
            'timestamp': datetime.now().isoformat(),
            'targets': [t.to_dict() for t in self.targets]
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"已保存JSON标注: {json_path}")
    
    def save_visualization(self):
        """保存可视化图片"""
        # 保存对比图（每600帧一张）
        frames_per_image = 600
        num_images = (self.total_frames + frames_per_image - 1) // frames_per_image
        
        for img_idx in range(num_images):
            start_frame = img_idx * frames_per_image
            end_frame = min(start_frame + frames_per_image, self.total_frames)
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), dpi=100)
            
            data_slice = self.profiles[start_frame:end_frame, :]
            
            # 原始图
            ax1.imshow(data_slice.T, aspect='auto', cmap='viridis', origin='upper',
                      extent=[start_frame, end_frame-1, self.samples_per_frame-1, 0])
            ax1.set_title(f"原始声呐数据 (Frame {start_frame} - {end_frame-1})")
            ax1.set_xlabel("Frame Index")
            ax1.set_ylabel("Sample (Range)")
            
            # 检测结果图
            ax2.imshow(data_slice.T, aspect='auto', cmap='viridis', origin='upper',
                      extent=[start_frame, end_frame-1, self.samples_per_frame-1, 0])
            
            if self.binary_result is not None:
                binary_slice = self.binary_result[start_frame:end_frame, :]
                contours = find_contours(binary_slice.T.astype(float), 0.5)
                
                for contour in contours:
                    contour_frames = contour[:, 1] + start_frame
                    contour_samples = contour[:, 0]
                    ax2.plot(contour_frames, contour_samples, color='red', linewidth=1.5, alpha=0.8)
            
            if self.bottom_line is not None:
                bottom_slice = self.bottom_line[start_frame:end_frame]
                frame_indices = np.arange(start_frame, end_frame)
                ax2.plot(frame_indices, bottom_slice, color='cyan', linewidth=2, alpha=0.9)
            
            # 标记目标
            for target in self.targets:
                if target.frame_start < end_frame and target.frame_end > start_frame:
                    if start_frame <= target.centroid_frame < end_frame:
                        color = 'yellow' if target.label is None else ('lime' if target.label == 'jellyfish' else 'red')
                        ax2.plot(target.centroid_frame, target.centroid_sample, 'o', color=color, markersize=6)
                        ax2.annotate(f'#{target.id}', (target.centroid_frame, target.centroid_sample),
                                    xytext=(3, 3), textcoords='offset points', fontsize=7, color='white',
                                    bbox=dict(boxstyle='round,pad=0.1', facecolor=color, alpha=0.6))
            
            ax2.set_title(f"目标检测结果 (Frame {start_frame} - {end_frame-1})")
            ax2.set_xlabel("Frame Index")
            ax2.set_ylabel("Sample (Range)")
            
            plt.tight_layout()
            
            img_path = self.output_folder / f"detection_frames_{start_frame:06d}_{end_frame-1:06d}.png"
            plt.savefig(img_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"已保存图片: {img_path}")
    
    def update_progress(self, value, text):
        """更新进度"""
        self.progress_var.set(value)
        self.status_label.config(text=text)


def main():
    root = tk.Tk()
    app = ARISJellyfishAnnotator(root)
    root.mainloop()


if __name__ == "__main__":
    main()