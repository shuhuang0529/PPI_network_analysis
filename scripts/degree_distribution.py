import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pickle
import seaborn as sns

# 加载网络
with open('data\processed\ppi_network_200.pkl', 'rb') as f:
    G = pickle.load(f)

def plot_degree_distribution_basic(G, figsize=(12, 8)):
    """绘制基础的度分布直方图"""
    
    # 计算度分布
    degrees = [d for n, d in G.degree()]
    
    plt.figure(figsize=figsize)
    
    # 绘制直方图
    plt.hist(degrees, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Degree', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Degree Distribution of PPI Network', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息
    avg_degree = np.mean(degrees)
    max_degree = max(degrees)
    plt.axvline(avg_degree, color='red', linestyle='--', linewidth=2, 
                label=f'Average Degree: {avg_degree:.2f}')
    
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # 打印统计信息
    print(f"网络度分布统计:")
    print(f"  平均度: {avg_degree:.2f}")
    print(f"  最大度: {max_degree}")
    print(f"  最小度: {min(degrees)}")
    print(f"  度标准差: {np.std(degrees):.2f}")

def plot_degree_distribution_log(G, figsize=(12, 8)):
    """绘制对数坐标的度分布图（用于检验无标度特性）"""
    
    degrees = [d for n, d in G.degree()]
    degree_counts = np.bincount(degrees)
    
    plt.figure(figsize=figsize)
    
    # 双对数坐标
    plt.loglog(range(len(degree_counts)), degree_counts, 'bo', alpha=0.6, markersize=6)
    plt.xlabel('Degree (log scale)', fontsize=12)
    plt.ylabel('Frequency (log scale)', fontsize=12)
    plt.title('Degree Distribution (Log-Log Plot)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 检验幂律分布
    from scipy import stats
    nonzero_degrees = [d for d in degrees if d > 0]
    if len(nonzero_degrees) > 10:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            np.log(range(1, len(degree_counts))), 
            np.log(degree_counts[1:])
        )
        print(f"幂律拟合: 斜率 = {slope:.3f}, R² = {r_value**2:.3f}")

# 使用
# plot_degree_distribution_log(G)

# 使用
plot_degree_distribution_basic(G)