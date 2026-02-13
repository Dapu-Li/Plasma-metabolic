import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import matplotlib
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
results_folder = 'Results/association/disease/ba'
disease_code = pd.read_csv(os.path.join(root_path, data_folder, 'disease/disease_code_NC.csv'))
disease_code = disease_code[~disease_code['Chapter'].isin([16, 17])]
disease_code_need = disease_code[disease_code['Case_ba'].notna()]
disease_lst = disease_code_need.NAME.tolist()

all_files = os.listdir(os.path.join(root_path, results_folder))
COX_files = [f'LG_{d}.csv' for d in disease_lst]
COX_file_lst = [f for f in all_files if f in COX_files]
len(COX_file_lst)
# 读取所有COX文件
matrix_df = pd.DataFrame()
need_col = ['Pro_code', 'or','nb_case','nb_individuals']

#file_name = COX_file_lst[1]
less_100_lst = []

nb_df = pd.DataFrame({'NAME':disease_lst, 'nb_case':0, 'nb_control':0})

for file_name in tqdm(COX_file_lst):
    disease_name = file_name[3:-4]
    file_path = os.path.join(root_path, results_folder, file_name)
    df = pd.read_csv(file_path)
    df = df[need_col]
    df.rename(columns={'Pro_code': 'Pro_code', 'or': f'{disease_name}'}, inplace=True)
    nb_case = df['nb_case'][1]
    nb_df.loc[nb_df['NAME'] == disease_name, 'nb_case'] = nb_case
    nb_individuals = df['nb_individuals'][1]
    nb_df.loc[nb_df['NAME'] == disease_name, 'nb_control'] = nb_individuals - nb_case
    df.drop(columns='nb_case', inplace=True)
    df.drop(columns='nb_individuals', inplace=True)
    if nb_case >= 100:

        if matrix_df.empty:
            matrix_df = df
        else:
            matrix_df = pd.merge(matrix_df, df, on='Pro_code', how='outer')

    else:
        print(f"病例数不足，跳过 {disease_name} 的数据处理。")
        less_100_lst.append(disease_name)
        continue
matrix_df.shape


# 检查是否有缺失值
missing_values = matrix_df.isnull().sum()

# 标准化
matrix_values = matrix_df.drop(columns='Pro_code').values
scaler = StandardScaler()
matrix_scaled = scaler.fit_transform(matrix_values)

matrix_scaled_df = pd.DataFrame(matrix_scaled,
                                index=matrix_df['Pro_code'],
                                columns=matrix_df.columns[1:])

matrix_T = matrix_scaled_df.T

# 距离矩阵
distance_matrix = pdist(matrix_T, metric='euclidean')
linkage_matrix = linkage(distance_matrix, method='ward')


Figure_dir = os.path.join(root_path, 'Results/s4_Cluster/Figure')
os.makedirs(Figure_dir, exist_ok=True)

plt.figure(figsize=(110, 10))
dendrogram(linkage_matrix, labels=matrix_T.index, leaf_rotation=90)
plt.title('Hierarchical Clustering of Diseases based on Metabolite Associations')
plt.xlabel('Diseases')
plt.ylabel('Distance')
plt.tight_layout()
plt.savefig(os.path.join(Figure_dir, 'Disease_cluster_ba.pdf'), dpi=300)
plt.savefig(os.path.join(Figure_dir, 'Disease_cluster_ba.png'), dpi=300)
plt.close()



# 计算每个聚类下的平均轮廓系数：
sil_scores = []
cluster_range = range(10, 41)

for k in tqdm(cluster_range):
    labels = fcluster(linkage_matrix, k, criterion='maxclust')
    score = silhouette_score(matrix_T.values, labels, metric='euclidean')
    sil_scores.append(score)

# 画出评分
plt.plot(cluster_range, sil_scores, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores for Different Cluster Numbers')
plt.grid(True)
plt.savefig(os.path.join(Figure_dir, 'Silhouette_Scores_ba.png'), dpi=300)
plt.savefig(os.path.join(Figure_dir, 'Silhouette_Scores_ba.pdf'), dpi=300)
plt.close()


best_k = cluster_range[np.argmax(sil_scores)]
print(f'最佳聚类数为：{best_k}')

fig_df = pd.DataFrame({'cluster_range': cluster_range, 'sil_scores': sil_scores})
fig_df.to_csv(os.path.join(Figure_dir, 'Silhouette_Scores_ba.csv'), index=False)

cluster_labels = fcluster(linkage_matrix, t=best_k, criterion='maxclust')

cluster_df = pd.DataFrame({
    'Disease': matrix_T.index,
    'Cluster': cluster_labels
})

#Cluster每类的数量
cluster_counts = cluster_df['Cluster'].value_counts().reset_index()

disease_code_Cluster = pd.merge(disease_code, cluster_df, left_on='NAME', right_on='Disease', how='left')
disease_code_Cluster.rename(columns={'Cluster': 'Cluster_ba'}, inplace=True)
disease_code_Cluster.to_csv(os.path.join(Figure_dir, '../disease_code_cluster_ba.csv'), index=False)
