import gc
import time
import numpy as np
import pandas as pd
import pyreadr
import os
from joblib import Parallel, delayed
import statsmodels.api as sm
from mne.stats import bonferroni_correction
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.multitest import multipletests
import traceback
from statsmodels.miscmodels.ordinal_model import OrderedModel

#root_path = '/Users/vievie/Desktop/metabolic_all'
#root_path = '/mnt/c/Users/Administrator/Desktop/metabolic_all'
root_path = "C:/Users/Administrator/Desktop/metabolic_all"
data_folder = "data"
dd1 = pyreadr.read_r(os.path.join(root_path, data_folder, 'metabolism/metabolism0.RData'))
dd2 = pyreadr.read_r(os.path.join(root_path, data_folder, 'cov/cov_metabolic.RData'))
dd3 = pyreadr.read_r(os.path.join(root_path, data_folder, 'health_traits/brain_structure.RData'))
dd4 = pyreadr.read_r(os.path.join(root_path, data_folder, 'health_traits/traits_770.RData'))
metabolism = dd1['metabolism']
pro_code = dd1['pro_code']
cov = dd2['cov_clean']
traits = dd3['bs']
traits1 = dd4['traits_770']
traits = pd.merge(traits, traits1, on='id', how='left')
traits_code = pd.read_csv(os.path.join(root_path, data_folder, 'health_traits/traits_code_revise_over.csv'))
del dd1, dd2, dd3, dd4

pro_lst = metabolism.columns[1:].tolist()

## liner
traits_code = traits_code[traits_code['Sex_specific'].isna()]
Ordered_traits = traits_code[traits_code['Variable.Type'] == 'Ordered categorical']
Ordered_traits = Ordered_traits['Code'].tolist()

#cov_lst = ['age', 'sex', 'Ethnic_group', 'edu3','Towns','BMI','smoke', 'season', 'fasting_time', 'sample_to_measurement', 'Spectrometer']
cov_lst_no_sex = ['age', 'Ethnic_group', 'edu3','Towns','BMI','smoke', 'season', 'fasting_time', 'sample_to_measurement', 'Spectrometer']
# cols_label = ['sex', 'Ethnic_group', 'edu3', 'smoke', 'season', 'Spectrometer']
cols_label = ['Ethnic_group', 'edu3', 'smoke', 'season', 'Spectrometer']
cov[cols_label] = cov[cols_label].apply(LabelEncoder().fit_transform)

df = pd.merge(metabolism, cov, on='id', how='left')
df = pd.merge(df, traits, on='id', how='left')
df.sex.value_counts()
df = df[df['sex'] == 'Female']
del metabolism, cov, traits

df = df.apply(pd.to_numeric, errors='coerce')

def results_summary_ord(tgt_out_df):
    coeff_out_lst, p_out_lst = [], []
    for i in range(len(tgt_out_df)):
        coeff = f'{tgt_out_df.coeff.iloc[i]:.3f}'
        lbd = f'{tgt_out_df.lbd.iloc[i]:.3f}'
        ubd = f'{tgt_out_df.ubd.iloc[i]:.3f}'
        coeff_out_lst.append(coeff + ' [' + lbd + ',' + ubd + ']')
        if tgt_out_df.pval_bfi.iloc[i] < 0.001:
            p_out_lst.append('***')
        elif tgt_out_df.pval_bfi.iloc[i] < 0.01:
            p_out_lst.append('**')
        elif tgt_out_df.pval_bfi.iloc[i] < 0.05:
            p_out_lst.append('*')
        else:
            p_out_lst.append('')
    return (coeff_out_lst, p_out_lst)

def process_ord(pro, target, cov_needed):

    try:
        tmp_df = df[['id'] + cov_needed + [target, pro]].copy()
        tmp_df.rename(columns={pro: 'x_pro', target: 'target_y'}, inplace=True)
        tmp_df.dropna(subset=['target_y', 'x_pro'], inplace=True)
        tmp_df.reset_index(drop=True, inplace=True)

        nb_all = len(tmp_df)
        mean_target = np.round(tmp_df['target_y'].mean(), 3)
        std_target = np.round(tmp_df['target_y'].std(), 3)
        min = np.round(tmp_df['target_y'].min(), 3)
        max = np.round(tmp_df['target_y'].max(), 3)
        nb_catagory = len(tmp_df['target_y'].unique())
        # 随机选10%
        tmp_df = tmp_df.sample(frac=0.1, random_state=1)
        Y = tmp_df['target_y']
        X = tmp_df[cov_needed + ['x_pro']]

        X = X.apply(pd.to_numeric, errors='coerce')
        Y = pd.to_numeric(Y, errors='coerce')

        # Ordered logistic regression
        #time1 = time.time()
        model = OrderedModel(Y, X, distr='logit')
        res = model.fit(method='bfgs', disp=False)
        #time2 = time.time()
        #print(res.summary())
        #print(f"Time taken for {pro} (target: {target}): {time2 - time1:.2f} seconds")

        coeff = np.round(res.params['x_pro'], 5)
        pval = res.pvalues['x_pro']
        ci_mod = res.conf_int(alpha=0.05)
        lbd = np.round(ci_mod.loc['x_pro'][0], 5)
        ubd = np.round(ci_mod.loc['x_pro'][1], 5)

        return [pro, nb_all, mean_target, std_target, coeff, lbd, ubd, pval, min, max, nb_catagory]


    except Exception as e:
        print(f"Error processing {pro} (target: {target}): {e}")
        return [pro, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]


# target_name = Binary_traits[0]
# tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process)(pro, target_name) for pro in pro_lst[:5])

nb_cpus = 10
save_dir = os.path.join(root_path, 'Results/Subgroup/traits_women')
os.makedirs(save_dir, exist_ok=True)

#Ordered_traits = Ordered_traits[:3]
# target_name = Binary_traits[1]
# df只选择男性
df = df
cov_needed = cov_lst_no_sex
bad_tgt_lst = []

import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter("ignore", ConvergenceWarning)
Ordered_traits = ['X2405']
target_name = 'X2405'
for target_name in tqdm(Ordered_traits):

    save_path = os.path.join(save_dir, f'ORD_{target_name}.csv')
    if os.path.exists(save_path):
        print(f"✔️Already processed {target_name}, skipping.")
        continue

    print(f"Processing target: {target_name}")
    time_start = time.time()
    try:
        #match_row = traits_code.loc[traits_code.Code == target_name]
        #if len(match_row) == 0:
        #    raise ValueError(f"No match for {target_name} in traits_code")

        #sex_specific = match_row.Sex_specific.values[0]
        #cov_needed = cov_lst if sex_specific == '' else cov_lst_no_sex
        ##cov_needed = cov_lst if sex_specific in (None, '') or pd.isna(sex_specific) else cov_lst_no_sex

        dd = df[['id'] + cov_needed + [target_name]].copy()
        dd.rename(columns={target_name: 'target_y'}, inplace=True)
        dd.dropna(subset=['target_y'], inplace=True)
        dd.reset_index(drop=True, inplace=True)
        sample = len(dd)
        if sample < 1000:
            print(f"❌Sample size for {target_name} is less than 1000, skipping.")
            bad_tgt_lst.append(target_name)
            with open(os.path.join(save_dir, f'nb_O_{target_name}.txt'), 'a') as f:
                f.write(f"{target_name}: {sample}\n")
            continue

        else:
            # Run the parallelized processing for each 'pro'
            tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process_ord)(pro, target_name, cov_needed) for pro in
                                                  tqdm(pro_lst, desc=target_name, leave=False))

            # Convert output to DataFrame
            tgt_out_df = pd.DataFrame(tgt_out_df,columns=['Pro_code', 'nb_individuals', 'mean_target', 'std_target', 'coeff',
                                               'lbd', 'ubd', 'pval', 'min', 'max', 'nb_catagory'])

            # Apply multiple testing correction
            tgt_out_df['pval'] = tgt_out_df['pval'].fillna(1)
            _, p_f_bfi = bonferroni_correction(tgt_out_df.pval, alpha=0.05)
            _, p_fdr, _, _ = multipletests(tgt_out_df.pval, method='fdr_bh')
            tgt_out_df['pval_bfi'] = p_f_bfi
            tgt_out_df['pval_fdr'] = p_fdr
            tgt_out_df.loc[tgt_out_df['pval_bfi'] >= 1, 'pval_bfi'] = 1

            # Format results
            tgt_out_df['coeff_output'], tgt_out_df['pval_significant'] = results_summary_ord(tgt_out_df)

            # Save to CSV
            tgt_out_df = tgt_out_df[['Pro_code', 'nb_individuals', 'mean_target', 'std_target', 'min', 'max', 'nb_catagory',
                 'coeff', 'lbd', 'ubd', 'pval', 'pval_bfi', 'pval_fdr', 'coeff_output', 'pval_significant']]
            tgt_out_df.rename(columns={'coeff': 'Coefficient'}, inplace=True)
            tgt_out_df.to_csv(save_path, index=False)



    except Exception as e:
        print(f"❌Error processing {target_name}: {e}")
        traceback.print_exc()
        bad_tgt_lst.append(target_name)
        with open(os.path.join(save_dir, f'error_{target_name}.txt'), 'a') as f:
            f.write(f"{target_name}: {e}\n")
        continue


    gc.collect()  # ✅ 主动释放内存
    time_end = time.time()
    print(f"✔️ Finished {target_name} in {time_end - time_start:.2f} seconds.")

bad_tgt_df = pd.DataFrame({'Disease_code': bad_tgt_lst})
bad_tgt_df.to_csv(os.path.join(save_dir, 'AAA_bad_target.csv'), index=False)







