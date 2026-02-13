import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
import pyreadr
import matplotlib
import seaborn as sns
matplotlib.use('Agg')

possible_paths = [
    "C:/Users/Administrator/Desktop/metabolic_all",
    "/mnt/c/Users/Administrator/Desktop/metabolic_all",
    "/Users/mrli/Desktop/metabolic_all"
]

root_path = None
for path in possible_paths:
    if os.path.exists(path):
        root_path = path
        break

if root_path is None:
    raise FileNotFoundError("no root_path。")
else:
    print(f"root_path: {root_path}")

data_folder = "data"
cluster_file = 'Results/s4_Cluster'

dd3 = pyreadr.read_r(os.path.join(root_path, data_folder, 'disease/d_ba_total.RData'))
dd4 = pyreadr.read_r(os.path.join(root_path, data_folder, 'disease/out_df_ba.RData'))
disease_code = pd.read_csv(os.path.join(root_path, data_folder, 'disease/disease_code_NC.csv'))
disease_code = disease_code[~disease_code['Chapter'].isin([16, 17])]
disease_df = dd3['d_ba_total']

out_df_ba = dd4['out_df_ba']

disease_cluster = pd.read_csv(os.path.join(root_path, cluster_file, 'disease_code_cluster_ba.csv'))
disease_cluster = disease_cluster[disease_cluster['Case_ba'].notna()]
disease_cluster.Cluster_ba.value_counts()

cluster_lst = disease_cluster['Cluster_ba'].unique().tolist()
disease_clu = {}
for clu in cluster_lst:
    disease_clu[clu] = disease_cluster[disease_cluster['Cluster_ba'] == clu]['Disease'].tolist()

disease_data = pd.DataFrame()
disease_data['id'] = disease_df['id']

print('计算每个簇的疾病数量')
for i, clu in enumerate(sorted(disease_clu.keys()), start=1):
    disease_clu_lst = disease_clu[clu]
    # 找出哪些疾病不在 disease_df.columns 中
    missing_diseases = [d for d in disease_clu_lst if d not in disease_df.columns]

    if missing_diseases:
        print(f"Cluster {i} has missing diseases: {missing_diseases}")
        continue

    disease_data[f'Cluster_{i}'] = disease_df[disease_clu_lst].sum(axis=1)

print('画图')
sns.set(style='whitegrid', palette='muted', font_scale=1.2)

output_dir = os.path.join(root_path, cluster_file, 'Figure_hist')
os.makedirs(output_dir, exist_ok=True)

cluster_cols = [col for col in disease_data.columns if col.startswith('Cluster_')]
for col in tqdm(cluster_cols):
    non_zero_data = disease_data[col][disease_data[col] != 0]
    # 统计该列中各数值的频数（1, 2, 3, ...）
    value_counts = non_zero_data.value_counts().sort_index()
    value_counts_df = value_counts.reset_index()
    value_counts_df.columns = ['Disease_count', 'Cases']
    value_counts_df.to_csv(os.path.join(output_dir, f'{col}_ba.csv'), index=False)
    if non_zero_data.empty:
        continue

    min_val = int(non_zero_data.min())
    max_val = int(non_zero_data.max())
    bin_range = max_val - min_val + 1

    bins = np.arange(min_val - 0.5, max_val + 1.5, 1)  # 控制每个整数为中心的bin

    plt.figure(figsize=(10, 5))
    ax = sns.histplot(non_zero_data, bins=bins, kde=False, color='#4A90E2', edgecolor='black', linewidth=0.8)

    plt.title(f'Distribution of {col}', fontsize=15, weight='bold')
    plt.xlabel('Number of Diseases', fontsize=8)
    plt.ylabel('Number of Individuals', fontsize=8)
    plt.xticks(range(min_val, max_val + 1),fontsize=8)
    plt.yticks(fontsize=8)
    plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
    sns.despine()


    # 提高排版紧凑度
    plt.tight_layout()
    save_path = os.path.join(output_dir, f'{col}_ba.pdf')
    plt.savefig(save_path, dpi=300)
    plt.close()

print('保存数据')
disease_data.to_csv(os.path.join(root_path, cluster_file, 'data/disease_data_cluster_ba.csv'), index=False)

# print('逻辑回归')
# disease_lg = disease_data.copy()
# disease_lg[cluster_cols] = disease_lg[cluster_cols].apply(lambda x: np.where(x > 0, 1, 0))

dd3 = pyreadr.read_r(os.path.join(root_path, data_folder, 'disease/d_in_total.RData'))
dd4 = pyreadr.read_r(os.path.join(root_path, data_folder, 'disease/out_df_in.RData'))
disease_code = pd.read_csv(os.path.join(root_path, data_folder, 'disease/disease_code_NC.csv'))
disease_code = disease_code[~disease_code['Chapter'].isin([16, 17])]
disease_df = dd3['d_in_total']
#
out_df_ba = dd4['out_df_in']


disease_cluster = pd.read_csv(os.path.join(root_path, cluster_file, 'disease_code_cluster_in.csv'))
disease_cluster = disease_cluster[disease_cluster['Case_in'].notna()]
disease_cluster.Cluster_in.value_counts()

cluster_lst = disease_cluster['Cluster_in'].unique().tolist()
disease_clu = {}
for clu in cluster_lst:
    disease_clu[clu] = disease_cluster[disease_cluster['Cluster_in'] == clu]['Disease'].tolist()

disease_data = pd.DataFrame()
disease_data['id'] = disease_df['id']

print('计算每个簇的疾病数量')
for i, clu in enumerate(sorted(disease_clu.keys()), start=1):
    disease_clu_lst = disease_clu[clu]
    # 找出哪些疾病不在 disease_df.columns 中
    missing_diseases = [d for d in disease_clu_lst if d not in disease_df.columns]

    if missing_diseases:
        print(f"Cluster {i} has missing diseases: {missing_diseases}")
        continue

    disease_data[f'Cluster_{i}'] = disease_df[disease_clu_lst].sum(axis=1)

print('画图')
sns.set(style='whitegrid', palette='muted', font_scale=1.2)

output_dir = os.path.join(root_path, cluster_file, 'Figure_hist')
os.makedirs(output_dir, exist_ok=True)

cluster_cols = [col for col in disease_data.columns if col.startswith('Cluster_')]
for col in tqdm(cluster_cols):
    non_zero_data = disease_data[col][disease_data[col] != 0]
    # 统计该列中各数值的频数（1, 2, 3, ...）
    value_counts = non_zero_data.value_counts().sort_index()
    value_counts_df = value_counts.reset_index()
    value_counts_df.columns = ['Disease_count', 'Cases']
    value_counts_df.to_csv(os.path.join(output_dir, f'{col}_in.csv'), index=False)
    if non_zero_data.empty:
        continue

    # 手动定义紧凑的 bin 范围，避免横向空档
    min_val = int(non_zero_data.min())
    max_val = int(non_zero_data.max())
    bin_range = max_val - min_val + 1

    bins = np.arange(min_val - 0.5, max_val + 1.5, 1)  # 控制每个整数为中心的bin

    plt.figure(figsize=(10, 5))
    ax = sns.histplot(non_zero_data, bins=bins, kde=False, color='#4A90E2', edgecolor='black', linewidth=0.8)

    plt.title(f'Distribution of {col}', fontsize=15, weight='bold')
    plt.xlabel('Number of Diseases', fontsize=8)
    plt.ylabel('Number of Individuals', fontsize=8)
    if col == 'Cluster_11':
        plt.xticks(range(min_val, max_val + 1), fontsize=6)
    else:
        plt.xticks(range(min_val, max_val + 1), fontsize=8)
    plt.yticks(fontsize=8)
    plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
    sns.despine()

    # 提高排版紧凑度
    plt.tight_layout()
    save_path = os.path.join(output_dir, f'{col}_in.pdf')
    plt.savefig(save_path, dpi=300)
    plt.close()

print('保存数据')
disease_data.to_csv(os.path.join(root_path, cluster_file, 'data/disease_data_cluster_in.csv'), index=False)