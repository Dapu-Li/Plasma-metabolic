
import glob
import re
import os
import traceback

import numpy as np
from tqdm import tqdm
import warnings
import pandas as pd
import seaborn as sns
warnings.filterwarnings('error')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sort_nicely(l):
    convert = lambda text: int(text) if text.isdigit() else text
    alphanum_key = lambda key: [ convert(c.replace("_","")) for c in re.split('([0-9]+)', key) ]
    l.sort( key=alphanum_key )
    return l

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
    raise FileNotFoundError("未找到有效的 root_path，请检查路径设置。")
else:
    print(f"使用的路径为: {root_path}")


Evaluation_file = 'Results/predict/in/Over5Years/Evaluation'
tgt_dir_lst = sort_nicely(glob.glob(os.path.join(root_path, 'Results/predict/in/Over5Years/IMP_*.csv')))
tgt_dict = pd.read_csv(os.path.join(root_path, 'data/disease/disease_code_total_revise.csv'))
disease_code_need = tgt_dict[tgt_dict['Case_in'].notna()]
#tgt_dir_lst = disease_code_need.NAME.tolist()


save_dir = os.path.join(root_path, 'Results/predict/in/Over5Years/IMP')
os.makedirs(save_dir, exist_ok=True)

tgt_dir = tgt_dir_lst[0]
#tgt_dir_lst = tgt_dir_lst[:1]

for tgt_dir in tqdm(tgt_dir_lst):
    try:
        tgt = os.path.basename(tgt_dir)
        tgt = tgt.replace('IMP_', '')
        tgt = tgt.replace('.csv', '')
        tgt_name = tgt_dict.loc[tgt_dict.NAME == tgt].LONGNAME.iloc[0]
        output_img = os.path.join(save_dir, f'{tgt}.pdf')
        tgt_pred_df = pd.read_csv(os.path.join(root_path,Evaluation_file,f'../IMP_{tgt}.csv'))
        tgt_pred_df = tgt_pred_df.iloc[:30, :]
        fig, ax = plt.subplots(figsize=(6, 3))
        plt.rcParams["font.family"] = "Arial"

        palette = sns.color_palette("viridis", n_colors=len(tgt_pred_df))
        palette.reverse()

        # 使用 hue 参数解决警告
        sns.barplot(ax=ax, x="Pro_code", y="TotalGain_cv", palette=palette,
                    data=tgt_pred_df.sort_values(by="TotalGain_cv", ascending=False), hue="Pro_code", legend=False)

        y_imp_up_lim = round(tgt_pred_df['TotalGain_cv'].max() + 0.005, 2)
        ax.set_ylim([0, y_imp_up_lim])
        ax.tick_params(axis='y', labelsize=7)

        # 设置固定刻度
        ax.set_xticks(range(len(tgt_pred_df)))  # 设置X轴的刻度位置
        ax.set_xticklabels(tgt_pred_df['Pro_code'], rotation=90, fontsize=6, horizontalalignment='right')

        ax.set_ylabel('Importance', weight='bold', fontsize=9)
        ax.set_xlabel('')
        ax.grid(which='minor', alpha=0.2, linestyle=':')
        ax.grid(which='major', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        if len(tgt_name) < 45:
            plt.title(tgt_name, fontsize=15, weight='bold', family='Arial')
        elif (len(tgt_name) >= 45) & (len(tgt_name) < 60):
            plt.title(tgt_name, fontsize=10, weight='bold', family='Arial')
        else:
            plt.title(tgt_name, fontsize=11, weight='bold', family='Arial')

        plt.grid(which='major', alpha=0.3, linestyle='--', linewidth=0.5, dashes=(4, 4))

        plt.tight_layout()
        plt.savefig(output_img)
        plt.close('all')
    except Exception as e:
        print(f"❌Error processing {tgt}: {e}")
        traceback.print_exc()
        # bad_target.append(tgt_dir)
        with open(os.path.join(save_dir, f'error_{tgt}.txt'), 'a') as f:
            f.write(f"{tgt}: {e}\n")
        continue