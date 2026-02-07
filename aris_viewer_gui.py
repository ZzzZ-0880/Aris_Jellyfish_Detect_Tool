# -*- coding: utf-8 -*-
"""
ARIS声呐数据查看器 - GUI版本
可以加载ARIS文件，处理后显示echogram，支持左右拖动查看
支持批量处理文件夹下的所有ARIS文件，导出PNG和CSV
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
import struct
from pathlib import Path
import threading
import pandas as pd
import os

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号'-'显示为方块的问题

class ARISViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("ARIS 声呐数据查看器")
        self.root.geometry("1600x900")
        
        # 数据变量
        self.profiles = None  # 处理后的数据 (n_frames, n_samples)
        self.total_frames = 0
        self.samples_per_frame = 0
        self.num_beams = 0
        self.current_start_frame = 0
        self.display_window = 600  # 一次显示600帧
        self.current_file = None
        
        # 文件头参数（动态读取）
        self.HEADER_SIZE = 1024
        self.file_info = {}  # 存储文件详细信息
        
        self.setup_ui()
        
    def setup_ui(self):
        """设置用户界面"""
        # 顶部控制面板
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(side=tk.TOP, fill=tk.X)
        
        # 文件选择按钮
        ttk.Button(
            control_frame, 
            text="选择ARIS文件", 
            command=self.load_file
        ).pack(side=tk.LEFT, padx=5)
        
        # 批量处理按钮
        ttk.Button(
            control_frame, 
            text="批量处理文件夹", 
            command=self.batch_process_folder
        ).pack(side=tk.LEFT, padx=5)
        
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
            text="请选择ARIS文件开始处理",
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
        
        # 主内容区域 - 分为左右两部分
        main_content = ttk.Frame(self.root)
        main_content.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 左侧：图形显示区域
        plot_frame = ttk.Frame(main_content)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 创建matplotlib图形
        self.fig = Figure(figsize=(11, 7), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("ARIS Echogram (等待加载数据...)")
        self.ax.set_xlabel("Frame Index")
        self.ax.set_ylabel("Range / Sample Bin")
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # 添加工具栏
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        
        # 右侧：文件信息面板
        info_panel = ttk.LabelFrame(main_content, text="文件信息", padding="10")
        info_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        
        # 创建信息显示区域
        self.create_info_panel(info_panel)
    
    def create_info_panel(self, parent):
        """创建信息显示面板"""
        # 文件基本信息
        basic_frame = ttk.LabelFrame(parent, text="基本信息", padding="10")
        basic_frame.pack(fill=tk.X, pady=5)
        
        info_items = [
            ("文件名:", "filename"),
            ("文件大小:", "file_size"),
            ("版本号:", "version"),
        ]
        
        self.info_labels = {}
        for label_text, key in info_items:
            frame = ttk.Frame(basic_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=label_text, width=12, anchor=tk.W).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="--", foreground="gray", anchor=tk.W)
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.info_labels[key] = label
        
        # 帧数据信息
        frame_frame = ttk.LabelFrame(parent, text="帧数据", padding="10")
        frame_frame.pack(fill=tk.X, pady=5)
        
        frame_items = [
            ("总帧数:", "total_frames"),
            ("波束数:", "num_beams"),
            ("采样数:", "samples_per_beam"),
            ("帧数据大小:", "frame_data_size"),
        ]
        
        for label_text, key in frame_items:
            frame = ttk.Frame(frame_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=label_text, width=12, anchor=tk.W).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="--", foreground="gray", anchor=tk.W)
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.info_labels[key] = label
        
        # 处理信息
        process_frame = ttk.LabelFrame(parent, text="处理信息", padding="10")
        process_frame.pack(fill=tk.X, pady=5)
        
        process_items = [
            ("压缩方法:", "compression"),
            ("输出形状:", "output_shape"),
        ]
        
        for label_text, key in process_items:
            frame = ttk.Frame(process_frame)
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
        
        # 统计信息
        stats_frame = ttk.LabelFrame(parent, text="数据统计", padding="10")
        stats_frame.pack(fill=tk.X, pady=5)
        
        stats_items = [
            ("最小值:", "data_min"),
            ("最大值:", "data_max"),
            ("平均值:", "data_mean"),
        ]
        
        for label_text, key in stats_items:
            frame = ttk.Frame(stats_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=label_text, width=12, anchor=tk.W).pack(side=tk.LEFT)
            label = ttk.Label(frame, text="--", foreground="gray", anchor=tk.W)
            label.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.info_labels[key] = label
        
    def load_file(self):
        """加载ARIS文件"""
        filepath = filedialog.askopenfilename(
            title="选择ARIS文件",
            filetypes=[("ARIS files", "*.aris"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
        
        self.file_label.config(text=Path(filepath).name)
        self.status_label.config(text="处理中...")
        
        # 在新线程中处理文件，避免界面卡死
        thread = threading.Thread(target=self.process_file, args=(filepath,))
        thread.start()
    
    def batch_process_folder(self):
        """批量处理文件夹"""
        folder_path = filedialog.askdirectory(title="选择包含ARIS文件的文件夹")
        
        if not folder_path:
            return
        
        # 在新线程中批量处理，避免界面卡死
        thread = threading.Thread(target=self.process_folder, args=(folder_path,))
        thread.start()
    
    def process_folder(self, folder_path):
        """批量处理文件夹下的所有ARIS文件"""
        try:
            folder = Path(folder_path)
            aris_files = list(folder.glob("*.aris"))
            
            if not aris_files:
                self.root.after(0, messagebox.showwarning, "警告", "文件夹中没有找到.aris文件")
                return
            
            total_files = len(aris_files)
            self.root.after(0, self.update_progress, 0, f"找到 {total_files} 个文件，开始处理...")
            
            # 创建输出文件夹
            output_folder = folder / "output"
            output_folder.mkdir(exist_ok=True)
            
            # 处理每个文件
            for idx, aris_file in enumerate(aris_files):
                try:
                    self.root.after(0, self.update_progress, 
                                   (idx / total_files) * 100, 
                                   f"处理中: {aris_file.name} ({idx+1}/{total_files})")
                    
                    # 处理文件并导出
                    self.process_and_export_file(aris_file, output_folder)
                    
                except Exception as e:
                    error_msg = f"处理文件 {aris_file.name} 时出错: {str(e)}"
                    print(error_msg)
                    self.root.after(0, messagebox.showerror, "错误", error_msg)
            
            self.root.after(0, self.update_progress, 100, "批量处理完成")
            self.root.after(0, messagebox.showinfo, "完成", 
                          f"已处理 {total_files} 个文件\n输出目录: {output_folder}")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"批量处理时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
    
    def process_and_export_file(self, filepath, output_folder):
        """处理单个ARIS文件并导出PNG和CSV"""
        file_path = Path(filepath)
        
        # 读取文件头参数
        with open(filepath, 'rb') as f:
            version = struct.unpack('I', f.read(4))[0]
            f.seek(0x10, 0)
            num_beams = struct.unpack('I', f.read(4))[0]
            f.seek(0x18, 0)
            samples_per_beam = struct.unpack('I', f.read(4))[0]
        
        # 计算帧数
        file_size = file_path.stat().st_size
        frame_data_size = num_beams * samples_per_beam
        total_frame_size = 1024 + frame_data_size
        est_frames = max((file_size - self.HEADER_SIZE) // total_frame_size, 0)
        
        # 预分配数组
        profiles = np.zeros((est_frames, samples_per_beam), dtype=np.float32)
        
        # 读取并处理所有帧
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
                profile = np.max(frame, axis=1)
                profiles[i, :] = profile
        
        # 实际帧数
        actual_frames = i + 1
        profiles = profiles[:actual_frames, :]
        
        # 导出CSV（所有帧数据）
        self.export_csv(profiles, file_path.stem, output_folder)
        
        # 导出PNG（每600帧一张，带坐标轴和色卡）
        self.export_pngs(profiles, file_path.stem, output_folder, samples_per_beam)
        
        # 导出纯图片（每600帧一张，无坐标轴和色卡）
        self.export_pure_pngs(profiles, file_path.stem, output_folder, samples_per_beam)
    
    def export_csv(self, profiles, filename_base, output_folder):
        """导出CSV文件，包含所有帧的数据"""
        # 创建DataFrame：行为帧，列为采样点
        df = pd.DataFrame(profiles)
        df.columns = [f'Sample_{i}' for i in range(profiles.shape[1])]
        df.index.name = 'Frame'
        
        # 保存CSV
        csv_path = output_folder / f"{filename_base}.csv"
        df.to_csv(csv_path, encoding='utf-8-sig')
        print(f"已导出CSV: {csv_path}")
    
    def export_pngs(self, profiles, filename_base, output_folder, samples_per_frame):
        """导出PNG图片，每600帧一张"""
        frames_per_image = 600
        total_frames = profiles.shape[0]
        
        # 计算需要导出的图片数量
        num_images = (total_frames + frames_per_image - 1) // frames_per_image
        
        for img_idx in range(num_images):
            start_frame = img_idx * frames_per_image
            end_frame = min(start_frame + frames_per_image, total_frames)
            
            # 提取数据切片
            data_slice = profiles[start_frame:end_frame, :]
            
            # 创建图形
            fig, ax = plt.subplots(figsize=(12, 8), dpi=100)
            
            # 绘制echogram
            im = ax.imshow(
                data_slice.T,
                aspect='auto',
                cmap='viridis',
                origin='upper',
                extent=[start_frame, end_frame-1, samples_per_frame-1, 0]
            )
            
            ax.set_title(f"ARIS Echogram - {filename_base}\nFrame {start_frame} - {end_frame-1} / Total: {total_frames}")
            ax.set_xlabel("Frame Index (Time →)")
            ax.set_ylabel("Range / Sample Bin (Distance →)")
            
            # 添加colorbar
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Intensity")
            
            # 保存图片
            png_path = output_folder / f"{filename_base}_frames_{start_frame:06d}_{end_frame-1:06d}.png"
            fig.savefig(png_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            print(f"已导出PNG: {png_path}")
    
    def export_pure_pngs(self, profiles, filename_base, output_folder, samples_per_frame):
        """导出纯PNG图片（无坐标轴和色卡），每600帧一张"""
        # 创建png子文件夹
        png_folder = output_folder / "png"
        png_folder.mkdir(exist_ok=True)
        
        frames_per_image = 600
        total_frames = profiles.shape[0]
        
        # 计算需要导出的图片数量
        num_images = (total_frames + frames_per_image - 1) // frames_per_image
        
        for img_idx in range(num_images):
            start_frame = img_idx * frames_per_image
            end_frame = min(start_frame + frames_per_image, total_frames)
            
            # 提取数据切片
            data_slice = profiles[start_frame:end_frame, :]
            
            # 创建图形，完全无边框和边距
            fig = plt.figure(figsize=(12, 8), dpi=100, frameon=False)
            ax = plt.Axes(fig, [0., 0., 1., 1.])
            ax.set_axis_off()
            fig.add_axes(ax)
            
            # 绘制echogram（纯图片，无任何装饰）
            ax.imshow(
                data_slice.T,
                aspect='auto',
                cmap='viridis',
                origin='upper',
                interpolation='nearest'
            )
            
            # 保存纯图片（无坐标轴、无色卡、无边距、无边框）
            png_path = png_folder / f"{filename_base}_frames_{start_frame:06d}_{end_frame-1:06d}.png"
            fig.savefig(png_path, dpi=100, bbox_inches='tight', pad_inches=0, 
                       facecolor='black', edgecolor='none', transparent=False)
            plt.close(fig)
            
            print(f"已导出纯PNG: {png_path}")
    
    def process_file(self, filepath):
        """处理ARIS文件"""
        try:
            self.current_file = filepath
            file_path = Path(filepath)
            
            # ========================================
            # 从文件头动态读取参数（与aris2image.py一致）
            # ========================================
            with open(filepath, 'rb') as f:
                # 读取版本号
                version = struct.unpack('I', f.read(4))[0]
                
                # 跳到 NumRawBeams 位置 (偏移 0x10)
                f.seek(0x10, 0)
                num_beams = struct.unpack('I', f.read(4))[0]
                
                # 跳到 SamplesPerChannel 位置 (偏移 0x18)
                f.seek(0x18, 0)
                samples_per_beam = struct.unpack('I', f.read(4))[0]
            
            self.num_beams = num_beams
            self.samples_per_frame = samples_per_beam
            
            # 保存文件信息
            self.file_info = {
                'filename': file_path.name,
                'file_size': f"{file_path.stat().st_size / (1024*1024):.2f} MB",
                'version': f"0x{version:08X}",
                'num_beams': num_beams,
                'samples_per_beam': samples_per_beam,
            }
            
            # 计算帧数（与aris2image.py一致）
            file_size = file_path.stat().st_size
            frame_data_size = num_beams * samples_per_beam
            total_frame_size = 1024 + frame_data_size  # 帧头 + 数据
            est_frames = max((file_size - self.HEADER_SIZE) // total_frame_size, 0)
            
            self.total_frames = est_frames
            
            # 更新文件信息
            self.file_info['total_frames'] = est_frames
            self.file_info['frame_data_size'] = f"{frame_data_size / 1024:.2f} KB"
            self.file_info['total_frame_size'] = f"{total_frame_size / 1024:.2f} KB"
            
            # 更新基本信息UI
            self.root.after(0, self.update_file_info)
            
            # 预分配数组
            profiles = np.zeros((est_frames, samples_per_beam), dtype=np.float32)
            
            # 读取并处理所有帧
            with open(filepath, 'rb') as f:
                f.read(self.HEADER_SIZE)  # 跳过文件头
                
                for i in range(est_frames):
                    # 计算帧偏移
                    frame_offset = self.HEADER_SIZE + i * total_frame_size
                    f.seek(frame_offset + 1024, 0)
                    
                    # 读取帧数据
                    buf = f.read(frame_data_size)
                    if len(buf) < frame_data_size:
                        break
                    
                    # Reshape和压缩
                    frame = np.frombuffer(buf, dtype=np.uint8)
                    frame = frame.reshape((samples_per_beam, num_beams))
                    
                    # 每个sample bin取最大值
                    profile = np.max(frame, axis=1)
                    profiles[i, :] = profile
                    
                    # 更新进度
                    if (i + 1) % 50 == 0 or i == est_frames - 1:
                        progress = ((i + 1) / est_frames) * 100
                        self.root.after(0, self.update_progress, progress, 
                                       f"处理中 {i+1}/{est_frames}")
            
            # 保存数据
            self.profiles = profiles[:i+1, :]
            self.total_frames = i + 1
            
            # 计算数据统计
            self.file_info['data_min'] = f"{self.profiles.min():.2f}"
            self.file_info['data_max'] = f"{self.profiles.max():.2f}"
            self.file_info['data_mean'] = f"{self.profiles.mean():.2f}"
            self.file_info['compression'] = "每行取最大值"
            self.file_info['output_shape'] = f"({self.total_frames}, {self.samples_per_frame})"
            
            # 更新完整信息
            self.root.after(0, self.update_file_info)
            
            # 初始化显示
            self.root.after(0, self.init_display)
            self.root.after(0, self.update_progress, 0, "完成")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "错误", f"处理文件时出错:\n{str(e)}")
            self.root.after(0, self.update_progress, 0, "错误")
    
    def init_display(self):
        """初始化显示"""
        if self.profiles is None:
            return
        
        # 更新滑动条范围
        max_start = max(0, self.total_frames - self.display_window)
        self.frame_slider.config(to=max_start)
        self.frame_slider.set(0)
        
        # 更新信息标签
        self.info_label.config(
            text=f"已加载: {self.total_frames}帧, "
                 f"采样数: {self.samples_per_frame}, "
                 f"波束数: {self.num_beams}"
        )
        
        # 显示数据
        self.current_start_frame = 0
        self.update_display()
    
    def on_slider_change(self, value):
        """滑动条变化时的回调"""
        if self.profiles is None:
            return
        
        new_start = int(float(value))
        if new_start != self.current_start_frame:
            self.current_start_frame = new_start
            self.update_display()
    
    def on_window_size_change(self):
        """显示窗口大小变化"""
        if self.profiles is None:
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
        
        # 计算显示范围
        start_frame = self.current_start_frame
        end_frame = min(start_frame + self.display_window, self.total_frames)
        
        # 提取数据切片
        data_slice = self.profiles[start_frame:end_frame, :]
        
        # 更新范围标签
        self.range_label.config(
            text=f"显示帧: {start_frame} - {end_frame-1} / 总帧数: {self.total_frames}"
        )
        
        # 清除旧图
        self.ax.clear()
        
        # 绘制echogram
        # extent格式: [left, right, bottom, top]
        # origin='upper'时，Y轴应该从上(0)到下(max)递增
        im = self.ax.imshow(
            data_slice.T,
            aspect='auto',
            cmap='viridis',
            origin='upper',
            extent=[start_frame, end_frame-1, self.samples_per_frame-1, 0]
        )
        
        self.ax.set_title(f"ARIS Echogram (Frame {start_frame} - {end_frame-1})")
        self.ax.set_xlabel("Frame Index (Time →)")
        self.ax.set_ylabel("Range / Sample Bin (Distance →)")
        
        # 更新或创建colorbar
        if not hasattr(self, 'colorbar') or self.colorbar is None:
            self.colorbar = self.fig.colorbar(im, ax=self.ax)
            self.colorbar.set_label("Intensity")
        else:
            self.colorbar.update_normal(im)
        
        self.canvas.draw()
        
        # 更新显示信息
        self.update_display_info()
    
    def update_progress(self, value, text):
        """更新进度"""
        self.progress_var.set(value)
        self.status_label.config(text=text)
    
    def update_info_label(self, text):
        """更新信息标签"""
        self.info_label.config(text=text)
    
    def update_file_info(self):
        """更新文件信息面板"""
        # 更新所有标签
        for key, label in self.info_labels.items():
            if key in self.file_info:
                label.config(text=str(self.file_info[key]), foreground="black")
    
    def update_display_info(self):
        """更新显示信息"""
        if self.profiles is None:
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

def main():
    root = tk.Tk()
    app = ARISViewer(root)
    root.mainloop()

if __name__ == "__main__":
    main()

