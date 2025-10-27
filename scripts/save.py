import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# 读取CSV文件
df = pd.read_csv('data\9606.protein.links.full.v12.0.csv', sep=' ')

print("1")

# 创建无向图
G = nx.Graph()

print("2")

# 添加带权重的边（使用combined_score作为权重）
for _, row in df.iterrows():
    G.add_edge(row['protein1'], row['protein2'], weight=row['combined_score'])

print("3")

# 保存网络
with open('ppi_network.pkl', 'wb') as f:
    pickle.dump(G, f)
