import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# 读取CSV文件
df = pd.read_csv('data\\raw\9606.protein.links.full.v12.0.csv', sep=' ')

# 创建无向图
G = nx.Graph()

# 设置过滤阈值
MIN_SCORE_THRESHOLD = 700

for _, row in df.iterrows():
    # 添加过滤条件
    if row['combined_score'] >= MIN_SCORE_THRESHOLD:
        G.add_edge(row['protein1'], row['protein2'], weight=row['combined_score'])

print(f"构建完成: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")

# 保存网络
with open('data\processed\ppi_network_700.pkl', 'wb') as f:
    pickle.dump(G, f)
