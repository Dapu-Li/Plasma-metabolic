import glob
import re
import os
import traceback

from tqdm import tqdm
import warnings
from sklearn.metrics import roc_curve
import pandas as pd
warnings.filterwarnings('error')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42

def sort_nicely(l):
    convert = lambda text: int(text) if text.isdigit() else text
    alphanum_key = lambda key: [ convert(c.replace("_","")) for c in re.split('([0-9]+)', key) ]
    l.sort( key=alphanum_key )
    return l

mywidth = 2.5
col1, col2, col3 = '#81B29A', '#F2CC8F', '#E07A5F'
y_pred_col1, y_pred_col2, y_pred_col3 = 'y_pred_pro', 'y_pred_cov', 'y_pred_pro_cov'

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


Evaluation_file = 'Results/predict/in/5Years/Evaluation'
tgt_dir_lst = sort_nicely(glob.glob(os.path.join(root_path, 'Results/predict/in/5Years/PRED_*.csv')))
tgt_dict = pd.read_csv(os.path.join(root_path, 'data/disease/disease_code_total_revise.csv'))
disease_code_need = tgt_dict[tgt_dict['Case_in'].notna()]
#tgt_dir_lst = disease_code_need.NAME.tolist()


save_dir = os.path.join(root_path, 'Results/predict/in/5Years/ROC')
os.makedirs(save_dir, exist_ok=True)

tgt_dir = tgt_dir_lst[0]
#tgt_dir_lst = tgt_dir_lst[:1]

for tgt_dir in tqdm(tgt_dir_lst):
    tgt = os.path.basename(tgt_dir)
    tgt = tgt.replace('PRED_', '')
    tgt = tgt.replace('.csv', '')
    output_img = (os.path.join(save_dir, f'{tgt}.pdf'))
    # if os.path.exists(output_img):
    #     print(f"✅ {output_img} 已存在，跳过处理。")
    #     continue
    try:
        tgt_name = tgt_dict.loc[tgt_dict.NAME == tgt].LONGNAME.iloc[0]
        eval_df = pd.read_csv(os.path.join(root_path, Evaluation_file, f'{tgt}.csv'))
        legend1 = 'Metabolite     : ' + eval_df.AUC.iloc[0]
        legend2 = 'Demographic: ' + eval_df.AUC.iloc[1]
        legend3 = 'Together       : ' + eval_df.AUC.iloc[2]
        tgt_pred_df = pd.read_csv(os.path.join(root_path,Evaluation_file,f'../PRED_{tgt}.csv'))
        fig, ax = plt.subplots(figsize = (6, 6))
        plt.rcParams["font.family"] = "Arial"
        ################################### 1  #########################################
        fpr, tpr, _ = roc_curve(tgt_pred_df.target_y, tgt_pred_df[y_pred_col1])
        plt.plot(fpr, tpr, col1, linewidth=mywidth, label=legend1)
        ################################### 2  #########################################
        fpr, tpr, _ = roc_curve(tgt_pred_df.target_y, tgt_pred_df[y_pred_col2])
        plt.plot(fpr, tpr, col2, linewidth=mywidth, label=legend2)
        ################################### 3  #########################################
        fpr, tpr, _ = roc_curve(tgt_pred_df.target_y, tgt_pred_df[y_pred_col3])
        plt.plot(fpr, tpr, col3, linewidth=mywidth, label=legend3)
        plt.plot([0, 1], [0, 1], color='#A78A7F', linestyle='--', linewidth=2, dashes=(4, 4))
        plt.xlim([-0.0, 1.0])
        plt.ylim([-0.0, 1.0])
        plt.ylabel('True Positive Rate', fontsize=10, family='Arial',weight='bold')
        plt.xlabel('False Positive Rate', fontsize=10, family='Arial',weight='bold')
        if len(tgt_name)<45:
            plt.title(tgt_name, fontsize = 16, weight='bold', family='Arial')
        elif (len(tgt_name)>=45)&(len(tgt_name)<60):
            plt.title(tgt_name, fontsize = 12, weight='bold', family='Arial')
        else:
            plt.title(tgt_name, fontsize = 8, weight='bold', family='Arial')
        plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], fontsize=10, family='Arial')
        plt.xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], fontsize=10, family='Arial')
        plt.grid(which='minor', alpha=0.2, linestyle=':')
        plt.grid(which='major', alpha=0.5, linestyle='--', linewidth=1, dashes=(4, 4))
        # plt.legend(loc=4, fontsize=18, labelspacing=1.5, facecolor='white')

        plt.legend(
            loc=4,
            fontsize=10,
            labelspacing=0.75,  # 图例项之间的垂直间距
            frameon=True,  # 显示边框
            facecolor='#E6E6FA',  # 设置背景颜色
            edgecolor='#E6E6FA',  # 设置边框颜色（可选）
            framealpha=0.78  # 不透明度，1.0为不透明
        )

        # ax.spines['bottom'].set_color('white')
        # ax.spines['left'].set_color('white')
        ax.spines['top'].set_color('#757575')
        ax.spines['top'].set_linewidth(2)

        ax.spines['right'].set_color('#757575')
        ax.spines['right'].set_linewidth(2)

        # ax.spines['top'].set_visible(False)  # 隐藏上边框
        # ax.spines['right'].set_visible(False)  # 隐藏右边框
        ax.spines['bottom'].set_linewidth(2)  # x轴
        ax.spines['bottom'].set_color('#757575')
        ax.spines['left'].set_linewidth(2)  # y轴
        ax.spines['left'].set_color('#757575')
        plt.tight_layout()
        plt.savefig(output_img, bbox_inches='tight',dpi=50)
        plt.close('all')

    except Exception as e:
        print(f"❌Error processing {tgt}: {e}")
        traceback.print_exc()
        #bad_target.append(tgt_dir)
        with open(os.path.join(save_dir, f'error_{tgt}.txt'), 'a') as f:
            f.write(f"{tgt}: {e}\n")
        continue

