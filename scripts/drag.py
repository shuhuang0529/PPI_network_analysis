import pandas as pd

def filter_and_save_ppi_data(input_file, output_file, min_score=170):
    """
    读取PPI数据并基于分数过滤
    
    Parameters:
    -----------
    input_file : str
        输入文件路径
    output_file : str
        输出文件路径
    min_score : int
        最小combined_score阈值
    """
    # 读取数据（包含分数列）
    df = pd.read_csv(input_file, sep=' ')
    
    print(f"原始数据: {len(df)} 行")
    
    # 过滤低分相互作用
    filtered_df = df[df['combined_score'] >= min_score]
    
    print(f"过滤后数据: {len(filtered_df)} 行")
    print(f"过滤掉: {len(df) - len(filtered_df)} 行 ({(len(df) - len(filtered_df))/len(df)*100:.1f}%)")
    
    # 只保存前两列
    result_df = filtered_df[['protein1', 'protein2', 'combined_score']]
    
    # 保存结果
    result_df.to_csv(output_file, index=False, sep=' ')
    print(f"结果已保存到: {output_file}")

# 使用示例
filter_and_save_ppi_data(
    input_file='data\\raw\\9606.protein.links.full.v12.0.csv',
    output_file='data\\processed\\PPI_basic_700.csv',
    min_score=700
)