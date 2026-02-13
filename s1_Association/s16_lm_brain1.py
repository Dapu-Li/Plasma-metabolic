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

root_path = "C:/Users/Administrator/Desktop/metabolic_all"
#root_path = '/mnt/c/Users/Administrator/Desktop/metabolic_all'
data_folder = "data"
dd1 = pyreadr.read_r(os.path.join(root_path, data_folder, 'metabolism/metabolism0.RData'))
dd2 = pyreadr.read_r(os.path.join(root_path, data_folder, 'cov/cov_metabolic.RData'))
dd4 = pyreadr.read_r(os.path.join(root_path, data_folder, 'health_traits/traits_770.RData'))
metabolism = dd1['metabolism']
pro_code = dd1['pro_code']
cov = dd2['cov_clean']
traits = pd.read_csv(os.path.join(root_path, data_folder, 'health_traits/Brain_structure_newcol_lzs.csv'))
traits1 = dd4['traits_770']
traits_code = pd.read_csv(os.path.join(root_path, data_folder, 'health_traits/traits_code_NC.csv'))
traits_code = traits_code[traits_code['Root'] == 'Brain structure']

del dd1, dd2,dd4
del traits1

pro_lst = metabolism.columns[1:].tolist()

## liner
Cont_traits = traits_code[traits_code['Variable.Type'] == 'Continuous']
Cont_traits = Cont_traits['Code'].tolist()

#cov_lst = ['age', 'sex', 'Ethnic_group', 'edu3','Towns','BMI','smoke', 'season', 'fasting_time', 'sample_to_measurement', 'Spectrometer']
cov_lst_no_sex = ['age', 'Ethnic_group', 'edu3','Towns','BMI','smoke', 'season', 'fasting_time', 'sample_to_measurement', 'Spectrometer']
cols_label = ['sex', 'Ethnic_group', 'edu3', 'smoke', 'season', 'Spectrometer']
cov[cols_label] = cov[cols_label].apply(LabelEncoder().fit_transform)

df = pd.merge(metabolism, cov, on='id', how='left')
df = pd.merge(df, traits, on='id', how='left')
del metabolism, cov, traits

df = df.apply(pd.to_numeric, errors='coerce')

def results_summary_cont(tgt_out_df):
    beta_out_lst, p_out_lst = [], []
    for i in range(len(tgt_out_df)):
        beta = f'{tgt_out_df.beta.iloc[i]:.3f}'
        lbd = f'{tgt_out_df.beta_lbd.iloc[i]:.3f}'
        ubd = f'{tgt_out_df.beta_ubd.iloc[i]:.3f}'
        beta_out_lst.append(beta + ' [' + lbd + ',' + ubd + ']')
        if tgt_out_df.pval_bfi.iloc[i] < 0.001:
            p_out_lst.append('***')
        elif tgt_out_df.pval_bfi.iloc[i] < 0.01:
            p_out_lst.append('**')
        elif tgt_out_df.pval_bfi.iloc[i] < 0.05:
            p_out_lst.append('*')
        else:
            p_out_lst.append('')
    return (beta_out_lst, p_out_lst)

def process_cont(pro, target, cov_needed):
    try:
        tmp_df = df[['id'] + cov_needed + [target, pro]].copy()
        tmp_df.rename(columns={pro: 'x_pro', target: 'target_y'}, inplace=True)
        tmp_df.dropna(subset=['target_y'], inplace=True)
        tmp_df.reset_index(drop=True, inplace=True)

        nb_all = len(tmp_df)
        mean_target = np.round(tmp_df['target_y'].mean(), 3)
        std_target = np.round(tmp_df['target_y'].std(), 3)

        Y = tmp_df['target_y']
        X = tmp_df[cov_needed + ['x_pro']]
        lin_mod = sm.OLS(Y, sm.add_constant(X)).fit()

        beta = np.round(lin_mod.params['x_pro'], 5)
        pval = lin_mod.pvalues['x_pro']
        ci_mod = lin_mod.conf_int(alpha=0.05)
        lbd = np.round(ci_mod.loc['x_pro'][0], 5)
        ubd = np.round(ci_mod.loc['x_pro'][1], 5)

        return [pro, nb_all, mean_target, std_target, beta, lbd, ubd, pval]

    except Exception as e:
        print(f"Error processing {pro} (target: {target}): {e}")
        return [pro, nb_all if 'nb_all' in locals() else 0,
                mean_target if 'mean_target' in locals() else np.nan,
                std_target if 'std_target' in locals() else np.nan,
                np.nan, np.nan, np.nan, np.nan]


# target_name = Binary_traits[0]
# tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process)(pro, target_name) for pro in pro_lst[:5])

nb_cpus = 20
save_dir = os.path.join(root_path, 'Results/Subgroup/traits')
os.makedirs(save_dir, exist_ok=True)

#Cont_traits = Cont_traits[:3]
# target_name = Binary_traits[1]
cov_needed = cov_lst_no_sex
bad_tgt_lst = []
len(Cont_traits)
for target_name in tqdm(Cont_traits):
    print(f"Processing target: {target_name}")
    time_start = time.time()
    try:
        #match_row = traits_code.loc[traits_code.Code == target_name]
        #if len(match_row) == 0:
        #    raise ValueError(f"No match for {target_name} in traits_code")

        #sex_specific = match_row.Sex_specific.values[0]
        #cov_needed = cov_lst if sex_specific == '' else cov_lst_no_sex
        ##cov_needed = cov_lst if sex_specific in (None, '') or pd.isna(sex_specific) else cov_lst_no_sex

        tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process_cont)(pro, target_name, cov_needed) for pro in tqdm(pro_lst, desc=target_name, leave=False))
        tgt_out_df = pd.DataFrame(tgt_out_df, columns=['Pro_code', 'nb_individuals', 'mean_target', 'std_target', 'beta', 'beta_lbd', 'beta_ubd', 'pval'])

        tgt_out_df['pval'] = tgt_out_df['pval'].fillna(1)
        _, p_f_bfi = bonferroni_correction(tgt_out_df.pval, alpha=0.05)
        _, p_fdr, _, _ = multipletests(tgt_out_df.pval, method='fdr_bh')
        tgt_out_df['pval_bfi'] = p_f_bfi
        tgt_out_df['pval_fdr'] = p_fdr
        tgt_out_df.loc[tgt_out_df['pval_bfi'] >= 1, 'pval_bfi'] = 1
        tgt_out_df['beta_output'], tgt_out_df['pval_significant'] = results_summary_cont(tgt_out_df)

        tgt_out_df = tgt_out_df[['Pro_code', 'nb_individuals', 'mean_target', 'std_target', 'beta', 'beta_lbd',
                                 'beta_ubd', 'pval', 'pval_bfi','pval_fdr', 'beta_output', 'pval_significant']]
        tgt_out_df.to_csv(os.path.join(save_dir, f'LN_{target_name}.csv'), index=False)


    except Exception as e:
        print(f"Error processing {target_name}: {e}")
        traceback.print_exc()
        bad_tgt_lst.append(target_name)
        with open(os.path.join(save_dir, f'error_{target_name}.txt'), 'a') as f:
            f.write(f"{target_name}: {e}\n")
        continue


    time_end = time.time()
    print(f"Time taken for {target_name}: {time_end - time_start:.2f} seconds")







