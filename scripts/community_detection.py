import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import community as community_louvain
from networkx.algorithms import community
import colorsys

# 加载网络
with open(r'data\processed\ppi_network_700.pkl', 'rb') as f:
    G = pickle.load(f)

def louvain_community_detection(network):
    """
    使用Louvain算法进行社区检测
    """
    # 计算社区划分
    partition = community_louvain.best_partition(network, weight='combined_score')
    
    # 统计社区信息
    communities = {}
    for node, community_id in partition.items():
        if community_id not in communities:
            communities[community_id] = []
        communities[community_id].append(node)
    
    # 计算模块度
    modularity = community_louvain.modularity(partition, network, weight='combined_score')
    
    return partition, communities, modularity

# 执行Louvain社区检测
partition, communities, modularity = louvain_community_detection(G)
print(f"Louvain方法找到 {len(communities)} 个社区，模块度: {modularity:.4f}")

# 过滤小社区，将大小小于50的社区标记为-1
def filter_small_communities(communities, min_size=50):
    """
    将小于指定大小的社区标记为-1
    """
    # 创建新的分区字典
    filtered_partition = {}
    
    # 统计小社区信息
    small_communities = []
    large_communities = []
    
    for comm_id, nodes in communities.items():
        if len(nodes) < min_size:
            small_communities.append((comm_id, len(nodes)))
            # 将这些社区的所有节点标记为-1
            for node in nodes:
                filtered_partition[node] = -1
        else:
            large_communities.append((comm_id, len(nodes)))
            # 保留原始社区ID
            for node in nodes:
                filtered_partition[node] = comm_id
    
    print(f"\n社区过滤结果 (阈值: {min_size}个节点):")
    print("=" * 50)
    print(f"大社区(≥{min_size}): {len(large_communities)} 个")
    print(f"小社区(<{min_size}): {len(small_communities)} 个")
    print(f"标记为-1的节点数: {sum(size for _, size in small_communities)}")
    
    if small_communities:
        print(f"\n小社区详情 (前10个):")
        for comm_id, size in sorted(small_communities, key=lambda x: x[1], reverse=True)[:10]:
            print(f"  社区ID {comm_id}: {size} 个节点")
    
    return filtered_partition, large_communities, small_communities

# 过滤小社区
filtered_partition, large_communities, small_communities = filter_small_communities(communities, min_size=50)

# 添加从大到小排序社区大小的代码（只显示大社区）
def analyze_communities_sorted(large_communities):
    """
    分析社区并按大小从大到小排序（只显示大社区）
    """
    # 按社区大小从大到小排序
    community_sizes_sorted = sorted(large_communities, key=lambda x: x[1], reverse=True)
    
    print(f"\n大社区大小从大到小排序 (前30个社区，共 {len(community_sizes_sorted)} 个社区):")
    print("=" * 60)
    
    # 只输出前30个社区
    for i, (comm_id, size) in enumerate(community_sizes_sorted[:30], 1):
        print(f"排名 {i:2d}: 社区ID {comm_id:3d} - 大小 {size:3d} 个节点")
    
    # 如果总社区数超过30，显示提示信息
    if len(community_sizes_sorted) > 30:
        print(f"... 还有 {len(community_sizes_sorted) - 30} 个社区")
    
    # 统计信息
    sizes = [size for _, size in community_sizes_sorted]
    if sizes:  # 确保列表不为空
        total_nodes = sum(sizes)
        
        print(f"\n大社区统计信息:")
        print(f"总节点数: {total_nodes}")
        print(f"最大社区: {max(sizes)} 个节点")
        print(f"最小社区: {min(sizes)} 个节点")
        print(f"平均社区大小: {np.mean(sizes):.2f} 个节点")
        print(f"中位数社区大小: {np.median(sizes):.2f} 个节点")
        
        # 前10大社区占比
        top10_total = sum(sizes[:10])
        top10_percentage = (top10_total / total_nodes) * 100
        print(f"前10大社区包含 {top10_total} 个节点 ({top10_percentage:.1f}%)")
    
    return community_sizes_sorted

# 执行社区分析并排序（只显示大社区）
sorted_communities = analyze_communities_sorted(large_communities)

# 生成颜色映射：使用更丰富的彩虹颜色
def generate_color_mapping(filtered_partition, large_communities):
    """
    根据社区大小生成彩虹颜色映射
    社区越大颜色越鲜艳，小社区(-1)用灰色
    """
    # 统计每个社区的大小
    comm_sizes = {}
    for node, comm_id in filtered_partition.items():
        if comm_id != -1:
            if comm_id not in comm_sizes:
                comm_sizes[comm_id] = 0
            comm_sizes[comm_id] += 1
    
    # 获取社区大小范围
    if comm_sizes:
        min_size = min(comm_sizes.values())
        max_size = max(comm_sizes.values())
        size_range = max_size - min_size
        
        print(f"\n社区大小范围: {min_size} - {max_size}")
    
    # 生成颜色映射
    color_mapping = {}
    
    # 为每个有效社区生成彩虹颜色
    sorted_comm_ids = sorted(comm_sizes.keys(), key=lambda x: comm_sizes[x], reverse = True)
    
    for i, comm_id in enumerate(sorted_comm_ids):
        size = comm_sizes[comm_id]
        
        if len(sorted_comm_ids) > 1:
            # 在彩虹色系中均匀分布
            hue = i / (len(sorted_comm_ids) - 1) * 0.8  # 0.8覆盖红到紫的彩虹色
            saturation = 0.7 + 0.3 * (size - min_size) / size_range  # 饱和度随大小增加
            value = 0.7 + 0.3 * (size - min_size) / size_range  # 亮度随大小增加
        else:
            # 如果只有一个社区
            hue = 0.5  # 青色
            saturation = 0.9
            value = 0.9
        
        # 转换为RGB
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        
        # 转换为十六进制颜色代码
        hex_color = '#{:02x}{:02x}{:02x}'.format(
            int(rgb[0] * 255),
            int(rgb[1] * 255),
            int(rgb[2] * 255)
        )
        
        color_mapping[comm_id] = hex_color
    
    # 为小社区(-1)设置灰色
    color_mapping[-1] = '#cccccc'
    
    print(f"\n彩虹颜色映射生成完成:")
    print(f"  - 有效社区: {len(comm_sizes)} 个，使用彩虹渐变色")
    print(f"  - 小社区(-1): 使用灰色 (#cccccc)")
    
    # 按大小排序显示前10大社区的颜色
    print(f"\n前10大社区彩虹颜色示例:")
    sorted_large = sorted(large_communities, key=lambda x: x[1], reverse=True)[:10]
    for comm_id, size in sorted_large:
        print(f"  社区ID {comm_id} (大小 {size}): {color_mapping[comm_id]}")
    
    return color_mapping

# 生成颜色映射
color_mapping = generate_color_mapping(filtered_partition, large_communities)

# 保存节点和社区信息到CSV文件（包含颜色属性）
def save_nodes_with_communities_and_color(filtered_partition, color_mapping, output_file='data/processed/nodes_with_communities_filtered.csv'):
    """
    将节点、社区信息和颜色保存为CSV文件
    """
    # 创建包含节点ID、社区ID和颜色的列表
    nodes_data = []
    for node, comm_id in filtered_partition.items():
        nodes_data.append({
            'id': node,
            'comm_id': comm_id,
            'color': color_mapping[comm_id]
        })
    
    # 创建DataFrame
    nodes_df = pd.DataFrame(nodes_data)
    
    # 按节点ID排序
    nodes_df = nodes_df.sort_values('id').reset_index(drop=True)
    
    # 统计社区分布
    comm_distribution = nodes_df['comm_id'].value_counts()
    
    # 保存为CSV文件
    nodes_df.to_csv(output_file, index=False)
    
    print(f"\n节点、社区信息和颜色已保存到: {output_file}")
    print(f"文件包含 {len(nodes_df)} 个节点")
    print(f"有效社区数(≥50): {len(comm_distribution) - 1 if -1 in comm_distribution else len(comm_distribution)}")
    print(f"标记为-1的节点数: {comm_distribution.get(-1, 0)}")
    print(f"颜色列已添加")
    print(f"文件列名: {nodes_df.columns.tolist()}")
    print("\n文件前5行预览:")
    print(nodes_df.head())
    
    # 显示颜色分布
    print(f"\n颜色分布预览:")
    color_counts = nodes_df[['comm_id', 'color']].drop_duplicates()
    for _, row in color_counts.head(10).iterrows():
        comm_type = "小社区" if row['comm_id'] == -1 else "有效社区"
        print(f"  社区ID {row['comm_id']} ({comm_type}): {row['color']}")
    
    return nodes_df

# 保存节点和社区信息（包含颜色）
nodes_df = save_nodes_with_communities_and_color(filtered_partition, color_mapping)

# 保存社区摘要信息（包含颜色）
def save_communities_summary_with_color(filtered_partition, color_mapping, output_file='data/processed/communities_summary_filtered.csv'):
    """
    保存过滤后的社区摘要信息（包含颜色）
    """
    # 重新组织过滤后的社区数据
    filtered_communities = {}
    for node, comm_id in filtered_partition.items():
        if comm_id not in filtered_communities:
            filtered_communities[comm_id] = []
        filtered_communities[comm_id].append(node)
    
    community_summary = []
    for comm_id, nodes in filtered_communities.items():
        community_summary.append({
            'comm_id': comm_id,
            'size': len(nodes),
            'color': color_mapping[comm_id],
            'nodes': ', '.join(nodes)  # 将节点列表转换为字符串
        })
    
    # 创建DataFrame并按社区大小排序（-1社区放在最后）
    comm_df = pd.DataFrame(community_summary)
    comm_df['is_small'] = comm_df['comm_id'] == -1
    comm_df = comm_df.sort_values(['is_small', 'size'], ascending=[True, False]).reset_index(drop=True)
    comm_df = comm_df.drop('is_small', axis=1)
    
    # 保存为CSV文件
    comm_df.to_csv(output_file, index=False)
    
    print(f"\n过滤后的社区摘要信息已保存到: {output_file}")
    print(f"文件包含 {len(comm_df)} 个社区的统计信息")
    print("\n前5大社区预览:")
    print(comm_df.head())
    
    return comm_df

# 保存社区摘要信息（包含颜色）
comm_summary_df = save_communities_summary_with_color(filtered_partition, color_mapping)

# 可视化社区大小分布和颜色
def plot_community_size_distribution_with_color(filtered_partition, color_mapping):
    """
    绘制过滤后的社区大小分布图（带颜色）
    """
    # 统计社区大小（不包括标记为-1的节点）
    comm_sizes = {}
    comm_colors = {}
    for node, comm_id in filtered_partition.items():
        if comm_id != -1:  # 只统计有效社区
            if comm_id not in comm_sizes:
                comm_sizes[comm_id] = 0
                comm_colors[comm_id] = color_mapping[comm_id]
            comm_sizes[comm_id] += 1
    
    sizes = list(comm_sizes.values())
    colors = list(comm_colors.values())
    sizes_sorted_indices = np.argsort(sizes)[::-1]  # 从大到小排序的索引
    sizes_sorted = [sizes[i] for i in sizes_sorted_indices]
    colors_sorted = [colors[i] for i in sizes_sorted_indices]
    
    plt.figure(figsize=(15, 5))
    
    # 子图1：社区大小排序图（带颜色）
    plt.subplot(1, 3, 1)
    bars = plt.bar(range(1, len(sizes_sorted) + 1), sizes_sorted, color=colors_sorted, alpha=0.8)
    plt.xlabel('Community Rank')
    plt.ylabel('Community Size (Number of Nodes)')
    plt.title(f'Community Size Distribution (≥50 nodes)\n{len(sizes_sorted)} communities')
    plt.grid(True, alpha=0.3)
    
    # 子图2：社区大小直方图
    plt.subplot(1, 3, 2)
    plt.hist(sizes, bins=30, alpha=0.7, edgecolor='black', color='skyblue')
    plt.xlabel('Community Size')
    plt.ylabel('Frequency')
    plt.title('Community Size Distribution Histogram')
    plt.grid(True, alpha=0.3)
    
    # 子图3：颜色图例
    plt.subplot(1, 3, 3)
    # 显示前10个社区的颜色示例
    top_10_indices = sizes_sorted_indices[:10]
    top_10_sizes = [sizes[i] for i in top_10_indices]
    top_10_colors = [colors[i] for i in top_10_indices]
    top_10_comm_ids = [list(comm_sizes.keys())[i] for i in top_10_indices]
    
    legend_bars = plt.bar(range(10), top_10_sizes, color=top_10_colors, alpha=0.8)
    plt.xticks(range(10), [f'ID{id}' for id in top_10_comm_ids], rotation=45)
    plt.xlabel('Community ID')
    plt.ylabel('Size')
    plt.title('Top 10 Communities Color Legend')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/processed/community_size_distribution_with_color.png', dpi=300, bbox_inches='tight')
    plt.show()

# 绘制带颜色的分布图
plot_community_size_distribution_with_color(filtered_partition, color_mapping)

print(f"\n所有分析完成！")
print(f"生成的文件:")
print(f"   - nodes_with_communities_filtered.csv: 包含所有节点、社区ID和颜色")
print(f"   - communities_summary_filtered.csv: 包含过滤后的社区统计信息和颜色")
print(f"   - community_size_distribution_with_color.png: 带颜色的社区大小分布图")
print(f"\n颜色方案:")
print(f"   - 有效社区(≥50): 社区越大颜色越鲜艳（红色系）")
print(f"   - 小社区(-1): 灰色 (#cccccc)")