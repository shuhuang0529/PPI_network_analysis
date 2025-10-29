import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import seaborn as sns

def analyze_score_distribution(df):
    """分析分数分布"""
    print("综合评分统计:")
    print(df['combined_score'].describe())
    
    # 分数分布直方图
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(df['combined_score'], bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Combined Score')
    plt.ylabel('Frequency')
    plt.title('Combined Score Distribution')
    
    # 累积分布
    plt.subplot(1, 2, 2)
    sorted_scores = np.sort(df['combined_score'])
    yvals = np.arange(len(sorted_scores)) / float(len(sorted_scores))
    plt.plot(sorted_scores, yvals)
    plt.xlabel('Combined Score')
    plt.ylabel('Cumulative Probability')
    plt.title('Cumulative Distribution')
    
    plt.tight_layout()
    plt.show()
    
    # 关键分位数
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    for q in quantiles:
        score = df['combined_score'].quantile(q)
        print(f"{q*100:.0f}% 分位数: {score:.0f}")

df = pd.read_csv('data\\raw\9606.protein.links.full.v12.0.csv', sep=' ')
analyze_score_distribution(df)