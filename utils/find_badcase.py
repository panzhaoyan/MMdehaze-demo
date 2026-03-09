#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据merged_results.csv文件检测badcase的脚本
规则：
- brisque_score: 高分是badcase（越小越好）
- liqe_score, maniqa_score, clipiqa_score, musiq_score: 低分是badcase（越大越好）
"""

import pandas as pd
import numpy as np
import os
import sys

def detect_outliers_iqr(data, coefficient=1.5):
    """
    使用IQR方法检测异常值
    """
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - coefficient * IQR
    upper_bound = Q3 + coefficient * IQR
    return lower_bound, upper_bound

def find_badcases(csv_file):
    """
    根据指标检测badcase
    """
    # 读取CSV文件
    df = pd.read_csv(csv_file)
    
    # 指标列
    metrics = {
        'brisque_score': 'high',      # 高分是bad
        'liqe_score': 'low',          # 低分是bad
        'maniqa_score': 'low',        # 低分是bad
        'clipiqa_score': 'low',       # 低分是bad
        'musiq_score': 'low'          # 低分是bad
    }
    
    # 存储每个样本的badcase原因
    badcase_reasons = []
    
    # 对每个指标检测异常值
    for metric, bad_type in metrics.items():
        if metric not in df.columns:
            print(f"警告: {metric} 列不存在于CSV文件中")
            continue
            
        # 移除NaN值
        clean_data = df[metric].dropna()
        if len(clean_data) == 0:
            print(f"警告: {metric} 列没有有效数据")
            continue
            
        # 计算异常值边界
        lower_bound, upper_bound = detect_outliers_iqr(clean_data)
        
        # 根据badcase类型标记异常值
        if bad_type == 'high':
            # 高分是badcase
            bad_mask = (df[metric] > upper_bound) & (~df[metric].isna())
            reason = f"{metric}过高({df[metric].loc[bad_mask].values} > {upper_bound:.4f})"
        else:
            # 低分是badcase
            bad_mask = (df[metric] < lower_bound) & (~df[metric].isna())
            reason = f"{metric}过低({df[metric].loc[bad_mask].values} < {lower_bound:.4f})"
            
        # 记录badcase
        for idx in df[bad_mask].index:
            # 查找是否已经有这个样本的记录
            existing_record = None
            for record in badcase_reasons:
                if record['index'] == idx:
                    existing_record = record
                    break
                    
            if existing_record:
                # 如果已有记录，添加新的原因
                existing_record['reasons'].append(reason)
            else:
                # 创建新记录
                badcase_reasons.append({
                    'index': idx,
                    'filename': df.loc[idx, 'filename'],
                    'reasons': [reason]
                })
    
    # 创建结果DataFrame
    if badcase_reasons:
        result_data = []
        for record in badcase_reasons:
            # 获取该行的所有指标值
            row_data = df.loc[record['index']].to_dict()
            row_data['badcase_reason'] = '; '.join(record['reasons'])
            result_data.append(row_data)
            
        result_df = pd.DataFrame(result_data)
        
        # 保存结果
        output_file = 'badcases_auto_with_reasons.csv'
        result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"检测到 {len(result_data)} 个badcase，结果已保存到 {output_file}")
        
        # 显示统计信息
        print("\n各指标异常值统计:")
        for metric, bad_type in metrics.items():
            if metric not in df.columns:
                continue
            clean_data = df[metric].dropna()
            if len(clean_data) == 0:
                continue
            lower_bound, upper_bound = detect_outliers_iqr(clean_data)
            if bad_type == 'high':
                count = len(df[(df[metric] > upper_bound) & (~df[metric].isna())])
                print(f"  {metric}: {count} 个高分异常值 (>{upper_bound:.4f})")
            else:
                count = len(df[(df[metric] < lower_bound) & (~df[metric].isna())])
                print(f"  {metric}: {count} 个低分异常值 (<{lower_bound:.4f})")
    else:
        print("未检测到badcase")
        # 创建空的结果文件
        pd.DataFrame(columns=['badcase_reason']).to_csv('badcases_auto_with_reasons.csv', index=False)

def main():
    csv_file = './benchCsv/merged_results.csv'
    
    if not os.path.exists(csv_file):
        print(f"错误: 找不到文件 {csv_file}")
        sys.exit(1)
    
    try:
        find_badcases(csv_file)
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()