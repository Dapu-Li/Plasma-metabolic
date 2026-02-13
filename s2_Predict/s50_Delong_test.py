import numpy as np
import pandas as pd
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy.stats import norm

def delong_roc_test(ground_truth, predictions_one, predictions_two):
    """
    Computes log(p-value) for hypothesis that two ROC AUCs are different
    Args:
       ground_truth: np.array of 0 and 1
       predictions_one: predictions of the first model,
          np.array of floats of the probability of being class 1
       predictions_two: predictions of the second model,
          np.array of floats of the probability of being class 1
    """
    order, label_1_count = compute_ground_truth_statistics(ground_truth)
    predictions_sorted_transposed = np.vstack((predictions_one, predictions_two))[:, order]
    aucs, delongcov = fastDeLong(predictions_sorted_transposed, label_1_count)
    return calc_pvalue(aucs, delongcov)
def compute_ground_truth_statistics(ground_truth):
    assert np.array_equal(np.unique(ground_truth), [0, 1])
    order = (-ground_truth).argsort()
    label_1_count = int(ground_truth.sum())
    return order, label_1_count

def calc_pvalue(aucs, sigma):
    l = np.array([[1, -1]])
    var = np.dot(np.dot(l, sigma), l.T)
    var = var.item()  # 把单元素数组转换成标量

    # 防止除零或负值导致错误
    if var <= 0:
        # 方差为0或负，无法计算，返回p=1，表示无显著差异
        return 1.0

    z = np.abs(np.diff(aucs)) / np.sqrt(var)
    p = float(2 * norm.sf(z))
    return p

def fastDeLong(predictions_sorted_transposed, label_1_count):
    """
    The fast version of DeLong's method for computing the covariance of
    unadjusted AUC.
    Args:
       predictions_sorted_transposed: a 2D numpy.array[n_classifiers, n_examples]
          sorted such as the examples with label "1" are first
    Returns:
       (AUC value, DeLong covariance)
    Reference:
     @article{sun2014fast,
       title={Fast Implementation of DeLong's Algorithm for
              Comparing the Areas Under Correlated Receiver Operating Characteristic Curves},
       author={Xu Sun and Weichao Xu},
       journal={IEEE Signal Processing Letters},
       volume={21},
       number={11},
       pages={1389--1393},
       year={2014},
       publisher={IEEE}
     }
    """
    # Short variables are named as they are in the paper
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)#dtype=np.float
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov
def compute_midrank(x):
    """Computes midranks.
    Args:
       x - a 1D numpy array
    Returns:
       array of midranks
    """
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5*(i + j - 1)
        i = j
    T2 = np.empty(N, dtype=np.float64)
    # Note(kazeevn) +1 is due to Python using 0-based indexing
    # instead of 1-based in the AUC formula in the paper
    T2[J] = T + 1
    return T2


def process_disease_file(disease_name):
    file_path = os.path.join(root_path, PRED_dir, f'PRED_{disease_name}.csv')
    if not os.path.exists(file_path):
        return None

    df = pd.read_csv(file_path)
    y_true = df['target_y'].values
    y_pred_pro = df['y_pred_pro'].values
    y_pred_cov = df['y_pred_cov'].values
    y_pred_pro_cov = df['y_pred_pro_cov'].values

    try:
        p1 = delong_roc_test(y_true, y_pred_pro, y_pred_cov)
        p2 = delong_roc_test(y_true, y_pred_pro, y_pred_pro_cov)
        p3 = delong_roc_test(y_true, y_pred_cov, y_pred_pro_cov)

        return {
            'disease_name': disease_name,
            'Metabolites versus Demographic': p1,
            'Metabolites versus Integrated': p2,
            'Demographic versus Integrated': p3
        }
    except Exception as e:
        print(f"Error processing {disease_name}: {e}")
        return None

root_path = "C:/Users/Administrator/Desktop/metabolic_all"
#root_path = '/Users/vievie/Desktop/metabolic_all'
#root_path = '/mnt/c/Users/Administrator/Desktop/metabolic_all'
data_folder = "data"

disease_code = pd.read_csv(os.path.join(root_path, data_folder, 'disease/disease_code_total_revise.csv'))
disease_code = disease_code[~disease_code['Chapter'].isin([16, 17])]
disease_code_in = disease_code[disease_code['Case_in'].notna()]
disease_in_lst = disease_code_in.NAME.tolist()

disease_code_ba = disease_code[disease_code['Case_ba'].notna()]
disease_ba_lst = disease_code_ba.NAME.tolist()

# PRED_dir = 'Results/predict/ba'
#
# result_list = []
# for disease_name in tqdm(disease_ba_lst):
#     file_name = f'PRED_{disease_name}.csv'
#     file_path = os.path.join(root_path, PRED_dir, file_name)
#
#     if not os.path.exists(file_path):
#         print(f"文件不存在: {file_name}")
#         continue
#
#     try:
#         df = pd.read_csv(file_path)
#         if not {'target_y', 'y_pred_pro', 'y_pred_cov', 'y_pred_pro_cov'}.issubset(df.columns):
#             print(f"文件列不全，跳过: {file_name}")
#             continue
#
#         y_true = df['target_y'].values
#         y_pred_pro = df['y_pred_pro'].values
#         y_pred_cov = df['y_pred_cov'].values
#         y_pred_pro_cov = df['y_pred_pro_cov'].values
#
#         # DeLong 检验
#         p1 = delong_roc_test(y_true, y_pred_pro, y_pred_cov)  # Metabolites vs Demographic
#         p2 = delong_roc_test(y_true, y_pred_pro, y_pred_pro_cov)  # Metabolites vs Integrated
#         p3 = delong_roc_test(y_true, y_pred_cov, y_pred_pro_cov)  # Demographic vs Integrated
#
#         result_list.append({
#             'disease_name': disease_name,
#             'Metabolites versus Demographic': p1,
#             'Metabolites versus Integrated': p2,
#             'Demographic versus Integrated': p3,
#         })
#
#     except Exception as e:
#         print(f"处理 {file_name} 时出错：{e}")
#         continue
#
# result_df = pd.DataFrame(result_list)
#
# output_path = os.path.join(root_path, PRED_dir,'Delong')
# os.makedirs(output_path, exist_ok=True)
# output_file = os.path.join(output_path, 'Delong_test_results.csv')
# result_df.to_csv(output_file, index=False)
# print(f"已保存结果至: {output_path}")

# Incedence ALl
PRED_dir = 'Results/predict/in/ALL'
result_list = []
for disease_name in tqdm(disease_in_lst):
    file_name = f'PRED_{disease_name}.csv'
    file_path = os.path.join(root_path, PRED_dir, file_name)

    if not os.path.exists(file_path):
        print(f"文件不存在: {file_name}")
        continue

    try:
        df = pd.read_csv(file_path)
        if not {'target_y', 'y_pred_pro', 'y_pred_cov', 'y_pred_pro_cov'}.issubset(df.columns):
            print(f"文件列不全，跳过: {file_name}")
            continue

        y_true = df['target_y'].values
        y_pred_pro = df['y_pred_pro'].values
        y_pred_cov = df['y_pred_cov'].values
        y_pred_pro_cov = df['y_pred_pro_cov'].values

        # DeLong 检验
        p1 = delong_roc_test(y_true, y_pred_pro, y_pred_cov)  # Metabolites vs Demographic
        p2 = delong_roc_test(y_true, y_pred_pro, y_pred_pro_cov)  # Metabolites vs Integrated
        p3 = delong_roc_test(y_true, y_pred_cov, y_pred_pro_cov)  # Demographic vs Integrated

        result_list.append({
            'disease_name': disease_name,
            'Metabolites versus Demographic': p1,
            'Metabolites versus Integrated': p2,
            'Demographic versus Integrated': p3,
        })

    except Exception as e:
        print(f"处理 {file_name} 时出错：{e}")
        continue
result_df = pd.DataFrame(result_list)
output_path = os.path.join(root_path, PRED_dir,'Delong')
os.makedirs(output_path, exist_ok=True)
output_file = os.path.join(output_path, 'Delong_test_results.csv')
result_df.to_csv(output_file, index=False)
print(f"已保存结果至: {output_path}")

# Incedence 5Years
PRED_dir = 'Results/predict/in/5Years'
result_list = []
for disease_name in tqdm(disease_in_lst):
    file_name = f'PRED_{disease_name}.csv'
    file_path = os.path.join(root_path, PRED_dir, file_name)

    if not os.path.exists(file_path):
        print(f"文件不存在: {file_name}")
        continue

    try:
        df = pd.read_csv(file_path)
        if not {'target_y', 'y_pred_pro', 'y_pred_cov', 'y_pred_pro_cov'}.issubset(df.columns):
            print(f"文件列不全，跳过: {file_name}")
            continue

        y_true = df['target_y'].values
        y_pred_pro = df['y_pred_pro'].values
        y_pred_cov = df['y_pred_cov'].values
        y_pred_pro_cov = df['y_pred_pro_cov'].values

        # DeLong 检验
        p1 = delong_roc_test(y_true, y_pred_pro, y_pred_cov)  # Metabolites vs Demographic
        p2 = delong_roc_test(y_true, y_pred_pro, y_pred_pro_cov)  # Metabolites vs Integrated
        p3 = delong_roc_test(y_true, y_pred_cov, y_pred_pro_cov)  # Demographic vs Integrated

        result_list.append({
            'disease_name': disease_name,
            'Metabolites versus Demographic': p1,
            'Metabolites versus Integrated': p2,
            'Demographic versus Integrated': p3,
        })

    except Exception as e:
        print(f"处理 {file_name} 时出错：{e}")
        continue
result_df = pd.DataFrame(result_list)
output_path = os.path.join(root_path, PRED_dir,'Delong')
os.makedirs(output_path, exist_ok=True)
output_file = os.path.join(output_path, 'Delong_test_results.csv')
result_df.to_csv(output_file, index=False)
print(f"已保存结果至: {output_path}")

# Incedence Over5Years
PRED_dir = 'Results/predict/in/Over5Years'
result_list = []
for disease_name in tqdm(disease_in_lst):
    file_name = f'PRED_{disease_name}.csv'
    file_path = os.path.join(root_path, PRED_dir, file_name)

    if not os.path.exists(file_path):
        print(f"文件不存在: {file_name}")
        continue

    try:
        df = pd.read_csv(file_path)
        if not {'target_y', 'y_pred_pro', 'y_pred_cov', 'y_pred_pro_cov'}.issubset(df.columns):
            print(f"文件列不全，跳过: {file_name}")
            continue

        y_true = df['target_y'].values
        y_pred_pro = df['y_pred_pro'].values
        y_pred_cov = df['y_pred_cov'].values
        y_pred_pro_cov = df['y_pred_pro_cov'].values

        # DeLong 检验
        p1 = delong_roc_test(y_true, y_pred_pro, y_pred_cov)  # Metabolites vs Demographic
        p2 = delong_roc_test(y_true, y_pred_pro, y_pred_pro_cov)  # Metabolites vs Integrated
        p3 = delong_roc_test(y_true, y_pred_cov, y_pred_pro_cov)  # Demographic vs Integrated

        result_list.append({
            'disease_name': disease_name,
            'Metabolites versus Demographic': p1,
            'Metabolites versus Integrated': p2,
            'Demographic versus Integrated': p3,
        })

    except Exception as e:
        print(f"处理 {file_name} 时出错：{e}")
        continue
result_df = pd.DataFrame(result_list)
output_path = os.path.join(root_path, PRED_dir,'Delong')
os.makedirs(output_path, exist_ok=True)
output_file = os.path.join(output_path, 'Delong_test_results.csv')
result_df.to_csv(output_file, index=False)
print(f"已保存结果至: {output_path}")