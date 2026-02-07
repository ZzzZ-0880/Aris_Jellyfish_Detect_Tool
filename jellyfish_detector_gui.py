# -*- coding: utf-8 -*-
"""
水母检测工具 - GUI版本
支持选择CSV文件进行检测，可视化检测结果，批量处理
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
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import threading
import os

# 导入检测模块
try:
    import jellyfish_detector as jd
    DetectionParams = jd.DetectionParams
    detect_jellyfish = jd.detect_jellyfish
    compute_statistics = jd.compute_statistics
    save_all_results = jd.save_all_results
    save_statistics_report = jd.save_statistics_report
    create_overlay_image = jd.create_overlay_image
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保 jellyfish_detector.py 文件已保存且没有语法错误")
    raise

from skimage.measure import find_contours, label, regionprops

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class JellyfishDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("水母检测工具 - GUI版本")
        self.root.geometry("1800x1000")
        
        # 数据变量
        self.original_data = None  # 原始数据
        self.binary_result = None  # 检测结果
        self.bottom_line = None  # 水底线
        self.props = None  # 目标属性
        self.total_frames = 0
        self.samples_per_frame = 0
        self.current_start_frame = 0
        self.display_window = 600  # 一次显示600帧
        self.current_file = None
        self.params = DetectionParams()
        
        self.setup_ui()
        
    def setup_ui(self):
        """设置用户界面"""
        # 顶部控制面板
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(side=tk.TOP, fill=tk.X)
        
        # 文件选择按钮
        ttk.Button(
            control_frame, 
            text="选择CSV文件", 
            command=self.load_file
        ).pack(side=tk.LEFT, padx=5)
        
        # 批量处理按钮
        ttk.Button(
            control_frame, 
            text="批量处理文件夹", 
            command=self.batch_process_folder
        ).pack(side=tk.LEFT, padx=5)
        
        # 开始检测按钮
        self.detect_button = ttk.Button(
            control_frame, 
            text="开始检测", 
            command=self.start_detection,
            state=tk.DISABLED
        )
        self.detect_button.pack(side=tk.LEFT, padx=5)
        
        # 保存结果按钮
        self.save_button = ttk.Button(
            control_frame, 
            text="保存结果", 
            command=self.save_results,
            state=tk.DISABLED
        )
        self.save_button.pack(side=tk.LEFT, padx=5)
        
        # 文件路径显示
        self.file_label = ttk.Label(control_frame, text="未选择文件", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=10)
        
        # 进度条
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            control_frame, 
            variable=self.progress_var,
            mode='determinate',
            length=200
        )
        self.progress_bar.pack(side=tk.RIGHT, padx=5)
        
        self.status_label = ttk.Label(control_frame, text="就绪")
        self.status_label.pack(side=tk.RIGHT, padx=5)
        
        # 信息面板
        info_frame = ttk.Frame(self.root, padding="5")
        info_frame.pack(side=tk.TOP, fill=tk.X)
        
        self.info_label = ttk.Label(
            info_frame, 
            text="请选择CSV文件开始处理",
            font=("Arial", 10)
        )
        self.info_label.pack(side=tk.LEFT, padx=10)
        
        # 帧范围控制面板
        range_frame = ttk.LabelFrame(self.root, text="显示范围控制", padding="10")
        range_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        
        # 当前显示范围标签
        self.range_label = ttk.Label(
            range_frame, 
            text="显示帧: 0 - 0 / 总帧数: 0",
            font=("Arial", 10, "bold")
        )
        self.range_label.pack(side=tk.TOP, pady=5)
        
        # 滑动条
        slider_frame = ttk.Frame(range_frame)
        slider_frame.pack(side=tk.TOP, fill=tk.X, pady=5)
        
        ttk.Label(slider_frame, text="起始帧:").pack(side=tk.LEFT, padx=5)
        
        self.frame_slider = ttk.Scale(
            slider_frame,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            command=self.on_slider_change
        )
        self.frame_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        # 快速跳转按钮
        button_frame = ttk.Frame(range_frame)
        button_frame.pack(side=tk.TOP, pady=5)
        
        ttk.Button(button_frame, text="◀◀ -100帧", command=lambda: self.jump_frames(-100)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="◀ -10帧", command=lambda: self.jump_frames(-10)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="回到开始", command=lambda: self.set_start_frame(0)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="▶ +10帧", command=lambda: self.jump_frames(10)).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="▶▶ +100帧", command=lambda: self.jump_frames(100)).pack(side=tk.LEFT, padx=2)
        
        # 显示窗口大小调整
        window_frame = ttk.Frame(range_frame)
        window_frame.pack(side=tk.TOP, pady=5)
        
        ttk.Label(window_frame, text="显示窗口大小:").pack(side=tk.LEFT, padx=5)
        self.window_var = tk.IntVar(value=600)
        window_spinbox = ttk.Spinbox(
            window_frame,
            from_=100,
            to=2000,
            increment=100,
            textvariable=self.window_var,
            width=10,
            command=self.on_window_size_change
        )
        window_spinbox.pack(side=tk.LEFT, padx=5)
        ttk.Label(window_frame, text="帧").pack(side=tk.LEFT)
        
        # 主内容区域
        main_content = ttk.Frame(self.root)
        main_content.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 左侧：图形显示区域
        plot_frame = ttk.Frame(main_content)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 创建matplotlib图形
        self.fig = Figure(figsize=(14, 8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("水母检测结果 (等待加载数据...)")
        self.ax.set_xlabel("Frame Index")
        self.ax.set_ylabel("Range / Sample Bin")
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # 添加工具栏
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        
        # 右侧：信息面板
        info_panel = ttk.LabelFrame(main_content, text="检测信息", padding="10")
        info_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        
        # 创建信息显示区域
        self.create_info_panel(info_panel)
    
    def create_info_panel(self, parent):
        """创建信息显示面板"""
        # 文件基本信息
        basic_frame = ttk.LabelFrame(parent, text="文件信息", padding="10")
        basic_frame.pack(fill=tk.X, pady=5)
        
        info_items = [
            ("文件名:", "filename"),
            ("数据形状:", "data_shape"),
            ("总帧数:", "total_frames"),
        ]
        
        self.info_labels = {}
        for label_text, key in info_items:
            frame = ttk.Frame(basic_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=label_text, width=12, anchor=tk.W).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="--", foreground="gray", anchor=tk.W)
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.info_labels[key] = label
        
        # 检测结果信息
        result_frame = ttk.LabelFrame(parent, text="检测结果", padding="10")
        result_frame.pack(fill=tk.X, pady=5)
        
        result_items = [
            ("目标数量:", "target_count"),
            ("目标像素:", "target_pixels"),
            ("水底位置:", "bottom_range"),
        ]
        
        for label_text, key in result_items:
            frame = ttk.Frame(result_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=label_text, width=12, anchor=tk.W).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="--", foreground="gray", anchor=tk.W)
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.info_labels[key] = label
        
        # 显示状态
        status_frame = ttk.LabelFrame(parent, text="当前显示", padding="10")
        status_frame.pack(fill=tk.X, pady=5)
        
        status_items = [
            ("显示范围:", "display_range"),
            ("显示帧数:", "display_count"),
        ]
        
        for label_text, key in status_items:
            frame = ttk.Frame(status_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=label_text, width=12, anchor=tk.W).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="--", foreground="gray", anchor=tk.W)
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.info_labels[key] = label
    
    def load_file(self):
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
        
        # 在新线程中加载文件
        thread = threading.Thread(target=self.load_csv_file, args=(filepath,))
        thread.start()
    
    def load_csv_file(self, filepath):
        """加载CSV文件"""
        try:
            df = pd.read_csv(filepath)
            # 第一列是帧索引，其余是数据
            self.original_data = df.iloc[:, 1:].values.astype(np.float32)
            self.total_frames = self.original_data.shape[0]
            self.samples_per_frame = self.original_data.shape[1]
            
            # 更新UI
            self.root.after(0, self.update_file_info_after_load)
            self.root.after(0, self.update_progress, 0, "文件加载完成，可以开始检测")
            self.root.after(0, self.detect_button.config, {'state': tk.NORMAL})
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"加载文件时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
    
    def update_file_info_after_load(self):
        """加载文件后更新信息"""
        if self.original_data is not None:
            self.info_labels['filename'].config(
                text=Path(self.current_file).name, 
                foreground="black"
            )
            self.info_labels['data_shape'].config(
                text=f"({self.total_frames}, {self.samples_per_frame})",
                foreground="black"
            )
            self.info_labels['total_frames'].config(
                text=str(self.total_frames),
                foreground="black"
            )
    
    def start_detection(self):
        """开始检测"""
        if self.original_data is None:
            messagebox.showwarning("警告", "请先加载CSV文件")
            return
        
        self.detect_button.config(state=tk.DISABLED)
        self.status_label.config(text="检测中...")
        
        # 在新线程中执行检测
        thread = threading.Thread(target=self.run_detection)
        thread.start()
    
    def run_detection(self):
        """执行检测"""
        try:
            self.root.after(0, self.update_progress, 10, "开始检测...")
            
            # 执行检测
            self.binary_result, self.bottom_line, threshold = detect_jellyfish(
                self.original_data, self.params
            )
            
            self.root.after(0, self.update_progress, 80, "计算统计信息...")
            
            # 计算统计
            stats, self.props = compute_statistics(self.binary_result, self.original_data.shape)
            
            # 更新UI
            self.root.after(0, self.update_detection_info, stats)
            self.root.after(0, self.init_display)
            self.root.after(0, self.update_progress, 100, "检测完成")
            self.root.after(0, self.save_button.config, {'state': tk.NORMAL})
            self.root.after(0, self.detect_button.config, {'state': tk.NORMAL})
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"检测时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
            self.root.after(0, self.detect_button.config, {'state': tk.NORMAL})
    
    def update_detection_info(self, stats):
        """更新检测结果信息"""
        self.info_labels['target_count'].config(
            text=str(stats['total_targets']),
            foreground="blue"
        )
        self.info_labels['target_pixels'].config(
            text=str(stats['total_pixels']),
            foreground="blue"
        )
        if self.bottom_line is not None:
            self.info_labels['bottom_range'].config(
                text=f"{self.bottom_line.min()} - {self.bottom_line.max()}",
                foreground="blue"
            )
    
    def init_display(self):
        """初始化显示"""
        if self.original_data is None or self.binary_result is None:
            return
        
        # 更新滑动条范围
        max_start = max(0, self.total_frames - self.display_window)
        self.frame_slider.config(to=max_start)
        self.frame_slider.set(0)
        
        # 显示数据
        self.current_start_frame = 0
        self.update_display()
    
    def on_slider_change(self, value):
        """滑动条变化时的回调"""
        if self.original_data is None:
            return
        
        new_start = int(float(value))
        if new_start != self.current_start_frame:
            self.current_start_frame = new_start
            self.update_display()
    
    def on_window_size_change(self):
        """显示窗口大小变化"""
        if self.original_data is None:
            return
        
        self.display_window = self.window_var.get()
        
        # 更新滑动条范围
        max_start = max(0, self.total_frames - self.display_window)
        self.frame_slider.config(to=max_start)
        
        # 如果当前位置超出范围，调整
        if self.current_start_frame > max_start:
            self.current_start_frame = max_start
            self.frame_slider.set(self.current_start_frame)
        
        self.update_display()
    
    def jump_frames(self, delta):
        """跳转指定帧数"""
        if self.original_data is None:
            return
        
        new_start = self.current_start_frame + delta
        max_start = max(0, self.total_frames - self.display_window)
        new_start = max(0, min(new_start, max_start))
        
        self.frame_slider.set(new_start)
    
    def set_start_frame(self, frame):
        """设置起始帧"""
        if self.original_data is None:
            return
        
        max_start = max(0, self.total_frames - self.display_window)
        frame = max(0, min(frame, max_start))
        self.frame_slider.set(frame)
    
    def update_display(self):
        """更新显示"""
        if self.original_data is None:
            return
        
        # 计算显示范围
        start_frame = self.current_start_frame
        end_frame = min(start_frame + self.display_window, self.total_frames)
        
        # 提取数据切片
        data_slice = self.original_data[start_frame:end_frame, :]
        binary_slice = None
        bottom_slice = None
        
        if self.binary_result is not None:
            binary_slice = self.binary_result[start_frame:end_frame, :]
        if self.bottom_line is not None:
            bottom_slice = self.bottom_line[start_frame:end_frame]
        
        # 更新范围标签
        self.range_label.config(
            text=f"显示帧: {start_frame} - {end_frame-1} / 总帧数: {self.total_frames}"
        )
        
        # 清除旧图
        self.ax.clear()
        
        # 显示原始数据
        im = self.ax.imshow(
            data_slice.T,
            aspect='auto',
            cmap='viridis',
            origin='upper',
            extent=[start_frame, end_frame-1, self.samples_per_frame-1, 0]
        )
        
        # 叠加检测结果（轮廓）
        if binary_slice is not None:
            binary_display = binary_slice.T
            contours = find_contours(binary_display.astype(float), 0.5)
            
            for contour in contours:
                # 调整坐标到正确的范围
                contour_frames = contour[:, 1] + start_frame
                contour_samples = contour[:, 0]
                self.ax.plot(contour_frames, contour_samples, 
                            color='red', linewidth=1.5, alpha=0.8)
        
        # 绘制水底线
        if bottom_slice is not None:
            frame_indices = np.arange(start_frame, end_frame)
            self.ax.plot(frame_indices, bottom_slice, 
                        color='cyan', linewidth=2, label='Seafloor', alpha=0.9)
        
        # 标记质心
        if self.props is not None:
            for prop in self.props:
                if prop.area > 80:  # 只标记较大目标
                    frame_pos = prop.centroid[0]
                    sample_pos = prop.centroid[1]
                    # 只显示在当前范围内的目标
                    if start_frame <= frame_pos < end_frame:
                        self.ax.plot(frame_pos, sample_pos, 'o',
                                   color='yellow', markersize=4, alpha=0.7)
        
        self.ax.set_title(f"水母检测结果 (Frame {start_frame} - {end_frame-1})")
        self.ax.set_xlabel("Frame Index (Time →)")
        self.ax.set_ylabel("Range / Sample Bin (Distance →)")
        
        if bottom_slice is not None:
            self.ax.legend(loc='lower right', fontsize=9)
        
        # 更新或创建colorbar
        if not hasattr(self, 'colorbar') or self.colorbar is None:
            self.colorbar = self.fig.colorbar(im, ax=self.ax)
            self.colorbar.set_label("Intensity")
        else:
            self.colorbar.update_normal(im)
        
        self.canvas.draw()
        
        # 更新显示信息
        self.update_display_info()
    
    def update_display_info(self):
        """更新显示信息"""
        if self.original_data is None:
            return
        
        start_frame = self.current_start_frame
        end_frame = min(start_frame + self.display_window, self.total_frames)
        
        self.info_labels['display_range'].config(
            text=f"{start_frame} - {end_frame-1}",
            foreground="blue"
        )
        self.info_labels['display_count'].config(
            text=f"{end_frame - start_frame} 帧",
            foreground="blue"
        )
    
    def save_results(self):
        """保存检测结果"""
        if self.original_data is None or self.binary_result is None:
            messagebox.showwarning("警告", "请先完成检测")
            return
        
        # 选择输出文件夹
        output_dir = filedialog.askdirectory(title="选择输出文件夹")
        if not output_dir:
            return
        
        self.status_label.config(text="保存中...")
        
        # 在新线程中保存
        thread = threading.Thread(target=self.save_results_thread, args=(output_dir,))
        thread.start()
    
    def save_results_thread(self, output_dir):
        """保存结果线程"""
        try:
            # 创建输出目录
            os.makedirs(output_dir, exist_ok=True)
            
            # 计算统计
            stats, _ = compute_statistics(self.binary_result, self.original_data.shape)
            
            # 自动创建分段（每600帧）
            num_frames = self.original_data.shape[0]
            segment_size = 600
            segments = []
            for i in range(0, num_frames, segment_size):
                end = min(i + segment_size, num_frames)
                name = f'frames_{i:06d}_{end-1:06d}'
                segments.append((i, end, name))
            
            segment_stats = {}
            for start_frame, end_frame, name in segments:
                segment_binary = self.binary_result[start_frame:end_frame]
                _, segment_count = label(segment_binary, return_num=True)
                segment_stats[name] = {
                    'start_frame': start_frame,
                    'end_frame': end_frame,
                    'target_count': segment_count,
                    'pixel_count': int(segment_binary.sum())
                }
            
            # 保存所有结果
            prefix = Path(self.current_file).stem
            save_all_results(
                self.original_data, 
                self.binary_result, 
                self.bottom_line, 
                self.props, 
                output_dir,
                self.params, 
                segments
            )
            
            # 保存统计报告
            threshold = None  # 可以从检测过程中获取
            report_path = os.path.join(output_dir, 'detection_report.txt')
            save_statistics_report(stats, segment_stats, report_path, self.params, threshold)
            
            self.root.after(0, messagebox.showinfo, "完成", 
                          f"结果已保存到:\n{output_dir}")
            self.root.after(0, self.update_progress, 0, "保存完成")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"保存时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "保存失败")
    
    def batch_process_folder(self):
        """批量处理文件夹"""
        folder_path = filedialog.askdirectory(title="选择包含CSV文件的文件夹")
        
        if not folder_path:
            return
        
        # 选择输出文件夹
        output_dir = filedialog.askdirectory(title="选择输出文件夹")
        if not output_dir:
            return
        
        # 在新线程中批量处理
        thread = threading.Thread(target=self.process_folder, args=(folder_path, output_dir))
        thread.start()
    
    def process_folder(self, folder_path, output_dir):
        """批量处理文件夹下的所有CSV文件"""
        try:
            folder = Path(folder_path)
            csv_files = list(folder.glob("*.csv"))
            
            if not csv_files:
                self.root.after(0, messagebox.showwarning, "警告", "文件夹中没有找到CSV文件")
                return
            
            total_files = len(csv_files)
            self.root.after(0, self.update_progress, 0, f"找到 {total_files} 个文件，开始处理...")
            
            # 处理每个文件
            for idx, csv_file in enumerate(csv_files):
                try:
                    self.root.after(0, self.update_progress, 
                                   (idx / total_files) * 100, 
                                   f"处理中: {csv_file.name} ({idx+1}/{total_files})")
                    
                    # 读取数据
                    df = pd.read_csv(csv_file)
                    data = df.iloc[:, 1:].values.astype(np.float32)
                    
                    # 执行检测
                    binary_result, bottom_line, threshold = detect_jellyfish(data, self.params)
                    
                    # 计算统计
                    stats, props = compute_statistics(binary_result, data.shape)
                    
                    # 创建分段
                    num_frames = data.shape[0]
                    segment_size = 600
                    segments = []
                    for i in range(0, num_frames, segment_size):
                        end = min(i + segment_size, num_frames)
                        name = f'frames_{i:06d}_{end-1:06d}'
                        segments.append((i, end, name))
                    
                    # 保存结果到子文件夹
                    file_output_dir = os.path.join(output_dir, csv_file.stem)
                    save_all_results(data, binary_result, bottom_line, props, 
                                   file_output_dir, self.params, segments)
                    
                    # 保存统计报告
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
                    
                    report_path = os.path.join(file_output_dir, 'detection_report.txt')
                    save_statistics_report(stats, segment_stats, report_path, self.params, threshold)
                    
                except Exception as e:
                    error_msg = f"处理文件 {csv_file.name} 时出错: {str(e)}"
                    print(error_msg)
                    self.root.after(0, messagebox.showerror, "错误", error_msg)
            
            self.root.after(0, self.update_progress, 100, "批量处理完成")
            self.root.after(0, messagebox.showinfo, "完成", 
                          f"已处理 {total_files} 个文件\n输出目录: {output_dir}")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"批量处理时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
    
    def update_progress(self, value, text):
        """更新进度"""
        self.progress_var.set(value)
        self.status_label.config(text=text)

def main():
    root = tk.Tk()
    app = JellyfishDetectorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()

