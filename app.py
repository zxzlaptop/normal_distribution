import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import scipy.stats as stats

# --- 页面基础设置 ---
st.set_page_config(page_title="Normal Distribution Demo", layout="centered")
st.title("Normal Distribution: Fixed vs Dynamic")

# --- 侧边栏：滑块 ---
st.sidebar.header("Parameters")
# 均值滑块
mu = st.sidebar.slider("Mean", min_value=-3.0, max_value=3.0, value=0.0, step=0.1)
# 标准差滑块
sigma = st.sidebar.slider("Std Dev", min_value=0.5, max_value=3.0, value=1.0, step=0.1)

# --- 核心计算 ---
N = 1000
# 1. 生成正态分布随机数据 (对应 MATLAB: mu + sigma * randn)
np.random.seed(42) # 固定随机种子，保证每次刷新稍微稳定点（可选）
x = np.random.normal(mu, sigma, N)

# 2. 固定直方图边缘 (Edges) - 关键点，对应 MATLAB 的 fixed_edges
binWidth = 0.5
fixed_edges = np.arange(-10, 10 + binWidth, binWidth)
centers = (fixed_edges[:-1] + fixed_edges[1:]) / 2

# 3. 计算频数
counts, _ = np.histogram(x, bins=fixed_edges)

# --- 绘图 ---
fig, ax = plt.subplots(figsize=(8, 6))

# A. 绘制彩色条形图
# 归一化颜色，模拟 jet 效果
norm = plt.Normalize(counts.min(), counts.max())
colors = cm.jet(norm(counts))
ax.bar(centers, counts, width=binWidth*0.9, color=colors, edgecolor='k', label='Sample Data')

# 设置固定视图范围 (和 MATLAB 一致)
ax.set_xlim([-10, 10])
ax.set_ylim([0, 400])

# 准备曲线的 X 坐标
x_ref = np.linspace(-10, 10, 500)

# B. 绘制红色实线 (固定参考 N(0,1)) - 永远不动
y_ref = stats.norm.pdf(x_ref, 0, 1) * N * binWidth
ax.plot(x_ref, y_ref, 'r-', linewidth=2, label='Standard Normal Ref (Red)')

# C. 绘制蓝色实线 (动态跟随) - 随滑块变化
y_dyn = stats.norm.pdf(x_ref, mu, sigma) * N * binWidth
ax.plot(x_ref, y_dyn, 'b-', linewidth=2, label='Current Theory (Blue)')

# 装饰图形
ax.set_ylabel("Frequency")
ax.set_title(f"Data: Mean={mu:.2f}, Std={sigma:.2f} (Blue) vs Ref: N(0,1) (Red)")
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

# --- 显示图形 ---
st.pyplot(fig)
