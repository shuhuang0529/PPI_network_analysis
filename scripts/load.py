import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# 加载网络
with open('data\ppi_network.pkl', 'rb') as f:
    G = pickle.load(f)
    
def analyze_network(G):
    """分析网络基本属性"""
    print(f"节点数量: {G.number_of_nodes()}")
    print(f"边数量: {G.number_of_edges()}")
    print(f"网络密度: {nx.density(G):.6f}")
    
    # 连通性分析
    if nx.is_connected(G):
        print("网络是连通的")
        print(f"直径: {nx.diameter(G)}")
    else:
        print(f"网络有 {nx.number_connected_components(G)} 个连通分量")
        largest_cc = max(nx.connected_components(G), key=len)
        print(f"最大连通分量包含 {len(largest_cc)} 个节点")
    
    # 度分布
    print("4")
    degrees = [d for n, d in G.degree()]
    print("5")
    print(f"平均度: {np.mean(degrees):.2f}")
    print(f"最大度: {max(degrees)}")



# 使用函数
# G = load_ppi_network('E:\\Desktop\\network_analysis\\data\\9606.protein.links.full.v12.0.csv', threshold=150)  # 只保留高置信度相互作用

# 执行分析
analyze_network(G)