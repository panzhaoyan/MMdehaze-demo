import pandas as pd
import os

def merge_csv_files():
    # 定义文件路径
    base_path = "./benchCsv"
    brisque_file = os.path.join(base_path, "brisque_results.csv")
    liqe_file = os.path.join(base_path, "liqe_results.csv")
    maniqa_file = os.path.join(base_path, "MANIQA.csv")
    clipiqa_file = os.path.join(base_path, "results_clipiqa.csv")
    musiq_file = os.path.join(base_path, "results_musiq.csv")
    
    # 读取各个CSV文件
    df_brisque = pd.read_csv(brisque_file)
    df_liqe = pd.read_csv(liqe_file)
    df_maniqa = pd.read_csv(maniqa_file)
    df_clipiqa = pd.read_csv(clipiqa_file)
    df_musiq = pd.read_csv(musiq_file)
    
    # 处理brisque数据，提取文件名
    df_brisque['filename'] = df_brisque['path'].apply(lambda x: x.split('/')[-1])
    
    # 处理liqe数据，提取文件名
    df_liqe['filename'] = df_liqe['path'].apply(lambda x: x.split('/')[-1])
    
    # 重命名MANIQA列
    df_maniqa.rename(columns={'文件名': 'filename', 'MANIQA分数': 'maniqa_score'}, inplace=True)
    
    # 开始合并数据
    # 以brisque数据为基础，因为它包含了完整的路径信息
    merged_df = df_brisque[['path', 'filename', 'width', 'height']].copy()
    
    # 合并LIQE分数
    merged_df = pd.merge(merged_df, df_liqe[['filename', 'liqe']], on='filename', how='left')
    
    # 合并BRISQUE分数
    merged_df = pd.merge(merged_df, df_brisque[['filename', 'brisque']], on='filename', how='left')
    
    # 合并MANIQA分数
    merged_df = pd.merge(merged_df, df_maniqa, on='filename', how='left')
    
    # 合并CLIP-IQA分数
    merged_df = pd.merge(merged_df, df_clipiqa, on='filename', how='left')
    
    # 合并MUSIQ分数
    merged_df = pd.merge(merged_df, df_musiq, on='filename', how='left')
    
    # 重新排列列顺序
    column_order = ['path', 'filename', 'width', 'height', 'brisque', 'liqe', 'maniqa_score', 'clipiqa_score', 'musiq_score']
    merged_df = merged_df[column_order]
    
    # 保存合并后的数据
    output_file = os.path.join(base_path, "merged_results.csv")
    merged_df.to_csv(output_file, index=False)
    
    print(f"合并完成，共 {len(merged_df)} 行数据")
    print(f"输出文件保存在: {output_file}")
    print("列信息:")
    for col in merged_df.columns:
        print(f"  - {col}")

if __name__ == "__main__":
    merge_csv_files()