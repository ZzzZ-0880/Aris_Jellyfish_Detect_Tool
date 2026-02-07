import struct
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

def read_aris_header(filepath):
    """读取ARIS文件头信息"""
    try:
        with open(filepath, 'rb') as f:
            # 读取文件头前1024字节
            header_data = f.read(1024)
            
            # 如果文件小于1024字节，则读取全部
            if len(header_data) < 1024:
                print("警告: 文件头小于1024字节")
            
            # 解析已知的字段
            fields = [
                # (偏移量, 类型, 名称, 描述)
                (0x00, 'I', 'version', '文件版本'),
                (0x04, 'I', 'frame_count', '帧数'),
                (0x08, 'I', 'frame_rate', '帧率 (Hz)'),
                (0x0C, 'I', 'frame_size', '每帧大小 (字节)'),
                (0x10, 'I', 'num_beams', '波束数'),
                (0x14, 'I', 'samples_per_channel', '每通道采样点数'),
                (0x18, 'I', 'sample_bits', '每样本位数 (8/16)'),
                (0x1C, 'I', 'rx_sample_rate', '接收采样率 (Hz)'),
                (0x20, 'f', 'frequency', '声呐频率 (Hz)'),
                (0x24, 'f', 'sound_speed', '声速 (m/s)'),
                (0x28, 'f', 'receiver_bandwidth', '接收器带宽 (Hz)'),
                (0x2C, 'f', 'tx_pulse_width', '发射脉冲宽度 (μs)'),
                (0x30, 'f', 'tx_pulse_width_actual', '实际发射脉冲宽度 (μs)'),
                (0x34, 'f', 'tx_delay', '发射延迟 (μs)'),
                (0x38, 'I', 'pulse_mode', '脉冲模式 (0=CW, 1=FM)'),
                (0x3C, 'f', 'tx_power', '发射功率 (0-1)'),
                (0x40, 'f', 'sample_rate', '采样率 (Hz)'),
                (0x44, 'f', 'sample_rate_actual', '实际采样率 (Hz)'),
                (0x48, 'f', 'sample_start', '采样开始距离 (m)'),
                (0x4C, 'f', 'range', '最大量程 (m)'),
                (0x50, 'f', 'range_start', '量程起始 (m)'),
                (0x54, 'f', 'range_end', '量程结束 (m)'),
                (0x58, 'f', 'depth_offset', '深度偏移 (m)'),
                (0x5C, 'f', 'pitch', '俯仰角 (度)'),
                (0x60, 'f', 'roll', '横滚角 (度)'),
                (0x64, 'f', 'heading', '航向角 (度)'),
                (0x68, 'f', 'temperature', '温度 (°C)'),
                (0x6C, 'f', 'salinity', '盐度 (ppt)'),
                (0x70, 'f', 'pressure', '压力 (bar)'),
                (0x74, 'f', 'altitude', '高度 (m)'),
                (0x78, 'f', 'gps_latitude', '纬度 (度)'),
                (0x7C, 'f', 'gps_longitude', '经度 (度)'),
                (0x80, 'f', 'gps_altitude', 'GPS高度 (m)'),
                (0x84, 'I', 'gps_quality', 'GPS质量'),
                (0x88, 'I', 'gps_num_satellites', 'GPS卫星数'),
                (0x8C, 'f', 'gps_hdop', 'GPS水平精度因子'),
                (0x90, 'I', 'gps_altitude_ref', 'GPS高度参考'),
                (0x94, 'I', 'gps_speed', 'GPS速度 (cm/s)'),
                (0x98, 'I', 'gps_heading', 'GPS航向 (0.01度)'),
                (0x9C, 'I', 'gps_mag_variation', '磁偏角 (0.01度)'),
                (0xA0, 'I', 'gps_fix_quality', 'GPS定位质量'),
                (0xA4, 'I', 'gps_pdop', 'GPS位置精度因子'),
                (0xA8, 'I', 'gps_vdop', 'GPS垂直精度因子'),
                (0xAC, 'I', 'gps_tdop', 'GPS时间精度因子'),
                (0xB0, 'I', 'gps_satellites_used', '使用的GPS卫星数'),
                (0xB4, 'I', 'gps_satellites_view', '可见GPS卫星数'),
                (0xB8, 'I', 'gps_hdop_scaled', 'GPS水平精度因子 (缩放)'),
                (0xBC, 'I', 'gps_pdop_scaled', 'GPS位置精度因子 (缩放)'),
                (0xC0, 'I', 'gps_vdop_scaled', 'GPS垂直精度因子 (缩放)'),
                (0xC4, 'I', 'gps_tdop_scaled', 'GPS时间精度因子 (缩放)'),
                (0xC8, 'I', 'gps_altitude_msl', 'GPS平均海平面高度 (cm)'),
                (0xCC, 'I', 'gps_geoid_separation', '大地水准面高度差 (cm)'),
                (0xD0, 'I', 'gps_age_differential', '差分GPS数据年龄 (s)'),
                (0xD4, 'I', 'gps_reference_station_id', '差分参考站ID'),
                (0xD8, 'I', 'gps_update_rate', 'GPS更新率 (Hz)'),
                (0xDC, 'I', 'gps_baud_rate', 'GPS波特率 (bps)'),
                (0xE0, 'I', 'gps_antenna_offset', 'GPS天线偏移 (cm)'),
                (0xE4, 'I', 'gps_antenna_height', 'GPS天线高度 (cm)'),
                (0xE8, 'I', 'gps_antenna_separation', 'GPS天线间距 (cm)'),
                (0xEC, 'I', 'gps_antenna_type', 'GPS天线类型'),
                (0xF0, 'I', 'gps_antenna_serial', 'GPS天线序列号'),
                (0xF4, 'I', 'gps_antenna_firmware', 'GPS固件版本'),
                (0xF8, 'I', 'gps_antenna_power', 'GPS天线电源状态'),
                (0xFC, 'I', 'gps_antenna_status', 'GPS天线状态'),
            ]
            
            # 解析字段
            header = {}
            for offset, dtype, name, desc in fields:
                if offset + 4 > len(header_data):
                    continue
                    
                try:
                    value = struct.unpack(dtype, header_data[offset:offset+4])[0]
                    header[name] = value
                except:
                    header[name] = None
            
            return header
            
    except Exception as e:
        print(f"读取文件头时出错: {e}")
        return None

def format_value(name, value):
    """格式化显示值"""
    if value is None:
        return "N/A"
    
    # 特殊格式化
    if 'speed' in name:
        return f"{value:.2f} m/s"
    elif 'rate' in name or 'frequency' in name:
        if value >= 1000:
            return f"{value/1000:.2f} kHz"
        return f"{value:.2f} Hz"
    elif 'width' in name or 'delay' in name:
        return f"{value:.2f} μs"
    elif 'angle' in name or 'pitch' in name or 'roll' in name or 'heading' in name:
        return f"{value:.2f}°"
    elif 'temperature' in name:
        return f"{value:.2f}°C"
    elif 'pressure' in name:
        return f"{value:.2f} bar"
    elif 'altitude' in name or 'depth' in name or 'range' in name or 'height' in name or 'separation' in name or 'offset' in name:
        return f"{value:.2f} m"
    elif 'salinity' in name:
        return f"{value:.2f} ppt"
    elif 'latitude' in name or 'longitude' in name:
        return f"{value:.6f}°"
    elif 'power' in name:
        return f"{value*100:.1f}%"
    elif 'quality' in name or 'dop' in name or 'hdop' in name or 'vdop' in name or 'pdop' in name or 'tdop' in name:
        return f"{value/100:.2f}" if value != 0 else "N/A"
    elif isinstance(value, float):
        return f"{value:.6f}"
    elif isinstance(value, int):
        return str(value)
    else:
        return str(value)

def show_header_info(header, filepath):
    """显示文件头信息"""
    if not header:
        print("无法读取文件头信息")
        return
    
    # 创建主窗口
    root = tk.Tk()
    root.title(f"ARIS文件头信息 - {Path(filepath).name}")
    root.geometry("900x800")
    
    # 创建主框架
    main_frame = ttk.Frame(root)
    main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    # 创建滚动条
    canvas = tk.Canvas(main_frame)
    scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
    scrollable_frame = ttk.Frame(canvas)
    
    # 配置滚动区域
    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )
    
    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    
    # 添加标题
    ttk.Label(scrollable_frame, 
             text=f"ARIS文件头信息: {Path(filepath).name}",
             font=('Arial', 12, 'bold')).pack(pady=10)
    
    # 创建表格
    columns = ("参数", "值", "描述")
    tree = ttk.Treeview(scrollable_frame, columns=columns, show="headings", height=30)
    
    # 设置列宽
    tree.column("参数", width=200, anchor=tk.W)
    tree.column("值", width=150, anchor=tk.W)
    tree.column("描述", width=500, anchor=tk.W)
    
    # 设置列标题
    for col in columns:
        tree.heading(col, text=col)
    
    # 添加数据
    for field in [
        ('version', '文件版本'),
        ('frame_count', '帧数'),
        ('frame_rate', '帧率 (Hz)'),
        ('frame_size', '每帧大小 (字节)'),
        ('num_beams', '波束数'),
        ('samples_per_channel', '每通道采样点数'),
        ('sample_bits', '每样本位数'),
        ('rx_sample_rate', '接收采样率 (Hz)'),
        ('frequency', '声呐频率 (Hz)'),
        ('sound_speed', '声速 (m/s)'),
        ('receiver_bandwidth', '接收器带宽 (Hz)'),
        ('tx_pulse_width', '发射脉冲宽度 (μs)'),
        ('tx_pulse_width_actual', '实际发射脉冲宽度 (μs)'),
        ('tx_delay', '发射延迟 (μs)'),
        ('pulse_mode', '脉冲模式 (0=CW, 1=FM)'),
        ('tx_power', '发射功率'),
        ('sample_rate', '采样率 (Hz)'),
        ('sample_rate_actual', '实际采样率 (Hz)'),
        ('sample_start', '采样开始距离 (m)'),
        ('range', '最大量程 (m)'),
        ('range_start', '量程起始 (m)'),
        ('range_end', '量程结束 (m)'),
        ('depth_offset', '深度偏移 (m)'),
        ('pitch', '俯仰角 (度)'),
        ('roll', '横滚角 (度)'),
        ('heading', '航向角 (度)'),
        ('temperature', '温度 (°C)'),
        ('salinity', '盐度 (ppt)'),
        ('pressure', '压力 (bar)'),
        ('altitude', '高度 (m)'),
        ('gps_latitude', '纬度 (度)'),
        ('gps_longitude', '经度 (度)'),
        ('gps_altitude', 'GPS高度 (m)'),
        ('gps_quality', 'GPS质量'),
        ('gps_num_satellites', 'GPS卫星数'),
    ]:
        name, desc = field
        value = header.get(name, None)
        if value is not None:
            tree.insert("", tk.END, values=(name, format_value(name, value), desc))
    
    tree.pack(fill=tk.BOTH, expand=True)
    
    # 添加关闭按钮
    ttk.Button(scrollable_frame, text="关闭", command=root.destroy).pack(pady=10)
    
    # 布局
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    
    root.mainloop()

def main():
    # 创建文件选择对话框
    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口
    
    filepath = filedialog.askopenfilename(
        title="选择ARIS文件",
        filetypes=[("ARIS files", "*.aris"), ("All files", "*.*")],
        initialdir=r"H:\ARIS DATA"
    )
    
    if not filepath:
        print("未选择文件")
        return
    
    print(f"正在分析文件: {filepath}")
    
    # 读取文件头
    header = read_aris_header(filepath)
    
    # 显示文件头信息
    if header:
        show_header_info(header, filepath)
    else:
        messagebox.showerror("错误", "无法读取文件头信息")

if __name__ == "__main__":
    main()