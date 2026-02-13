import time
import numpy as np
import pandas as pd
import pyreadr
import os
from joblib import Parallel, delayed
import statsmodels.api as sm
from lifelines import CoxPHFitter
from mne.stats import bonferroni_correction
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.multitest import multipletests
import traceback

root_path = "/"
data_folder = "data"
dd1 = pyreadr.read_r(os.path.join(root_path, data_folder, 'metabolism/metabolism0.RData'))
dd2 = pyreadr.read_r(os.path.join(root_path, data_folder, 'cov/cov_metabolic.RData'))
dd3 = pyreadr.read_r(os.path.join(root_path, data_folder, 'disease/d_in_total.RData'))
dd4 = pyreadr.read_r(os.path.join(root_path, data_folder, 'disease/out_df_in.RData'))
disease_code = pd.read_csv(os.path.join(root_path, data_folder, 'disease/disease_code_in.csv'))

metabolism = dd1['metabolism']
pro_code = dd1['pro_code']
cov = dd2['cov_clean']
disease_df = dd3['d_in_total']
# disease_df的前三列
#disease_df = disease_df.iloc[:, :3]
out_df_ba = dd4['out_df_in']
del dd1, dd2, dd3, dd4

pro_lst = metabolism.columns[1:].tolist()
disease_lst = disease_df.iloc[:, 1::2].columns.tolist()

cov_lst = ['age', 'sex', 'Ethnic_group', 'edu3','Towns','BMI','smoke', 'season', 'fasting_time', 'sample_to_measurement', 'Spectrometer']
cov_lst_no_sex = ['age', 'Ethnic_group', 'edu3','Towns','BMI','smoke', 'season', 'fasting_time', 'sample_to_measurement', 'Spectrometer']
cols_label = ['sex', 'Ethnic_group', 'edu3', 'smoke', 'season', 'Spectrometer']
cov[cols_label] = cov[cols_label].apply(LabelEncoder().fit_transform)

df = pd.merge(metabolism, cov, on='id', how='left')
df = df.apply(pd.to_numeric, errors='coerce')
df = pd.merge(df, disease_df, on='id', how='left')
del metabolism, cov, disease_df

def results_summary(tgt_out_df):
    oratio_out_lst, p_out_lst = [], []
    for i in range(len(tgt_out_df)):
        oratio = f'{tgt_out_df.oratio.iloc[i]:.2f}'
        lbd = f'{tgt_out_df.or_lbd.iloc[i]:.2f}'
        ubd = f'{tgt_out_df.or_ubd.iloc[i]:.2f}'
        oratio_out_lst.append(oratio + ' [' + lbd + '-' + ubd + ']')
        if tgt_out_df.pval_bfi.iloc[i] < 0.001:
            p_out_lst.append('***')
        elif tgt_out_df.pval_bfi.iloc[i] < 0.01:
            p_out_lst.append('**')
        elif tgt_out_df.pval_bfi.iloc[i] < 0.05:
            p_out_lst.append('*')
        else:
            p_out_lst.append('')
    return (oratio_out_lst, p_out_lst)


pro = pro_lst[1]
target = disease_lst[0]
cov_needed = cov_lst_no_sex

def process(pro, target, cov_needed):
    try:
        duration_col = target + '_durations'
        tmp_df = df[['id'] + cov_needed + [target, pro, duration_col]].copy()
        tmp_df.rename(columns={pro: 'x_pro', target: 'event', duration_col: 'duration'}, inplace=True)
        tmp_df.dropna(subset=['event', 'duration'], inplace=True)
        tmp_df.reset_index(drop=True, inplace=True)

        nb_all = len(tmp_df)
        nb_case = tmp_df['event'].sum()
        prop_case = np.round(nb_case / nb_all * 100, 3) if nb_all > 0 else 0

        # if nb_case > 1000:
        #     tmp_df = tmp_df.sample(frac=0.01, random_state=1)
        # else:
        #     tmp_df0 = tmp_df[tmp_df['event'] == 0]
        #     tmp_df1 = tmp_df[tmp_df['event'] == 1]
        #     tmp_df0 = tmp_df0.sample(frac=0.01, random_state=1)
        #     tmp_df = pd.concat([tmp_df0, tmp_df1], axis=0)
        # tmp_df.reset_index(drop=True, inplace=True)

        X = tmp_df[cov_needed + ['x_pro']]
        df_model = pd.concat([tmp_df[['duration', 'event']], X], axis=1)
        df_model = df_model.apply(pd.to_numeric, errors='coerce')

        tmpout = []
        i = 1e-7
        max_penalizer = 1e3

        while len(tmpout) == 0 and i <= max_penalizer:
            try:
                cph = CoxPHFitter(penalizer=i)
                cph.fit(df_model, duration_col='duration', event_col='event', show_progress=False)

                hr = np.round(cph.hazard_ratios_['x_pro'], 5)
                ci = np.exp(cph.confidence_intervals_)
                lbd = np.round(ci.loc['x_pro'].iloc[0], 5)
                ubd = np.round(ci.loc['x_pro'].iloc[1], 5)
                pval = cph.summary.loc['x_pro', 'p']

                tmpout = [pro, nb_all, nb_case, prop_case, hr, lbd, ubd, pval]
            except:
                i *= 10
                continue

        # 如果始终失败，输出NaN
        if len(tmpout) == 0:
            tmpout = [pro, nb_all, nb_case, prop_case, np.nan, np.nan, np.nan, np.nan]
        return tmpout
    except Exception as e:
        print(f"Error in processing {pro}: {e}")
        return [pro, 0, 0, 0, np.nan, np.nan, np.nan, np.nan]

# target_name = Binary_traits[0]
# tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process)(pro, target_name) for pro in pro_lst[:5])

# for cpus in [8, 12, 16, 20]:
#     start = time.time()
#     Parallel(n_jobs=cpus)(delayed(process)(pro, Binary_traits[0]) for pro in pro_lst[:16])
#     print(f"{cpus} CPUs used: {time.time() - start:.2f} seconds")


nb_cpus = 20
save_dir = os.path.join(root_path, 'Results/association/disease/in')
os.makedirs(save_dir, exist_ok=True)

# disease_lst1 = disease_lst[258:259]
#target_name = disease_lst[0]
disease_lst1 = disease_lst
# target_name = 'C3_TESTIS'
bad_target = []

for target_name in tqdm(disease_lst1):
    print(f"Processing target: {target_name}")
    time_start = time.time()
    try:
        match_row = disease_code.loc[disease_code.NAME == target_name]
        if len(match_row) == 0:
            raise ValueError(f"No match for {target_name} in traits_code")

        sex_specific = match_row.SEX.values[0]
        cov_needed = cov_lst_no_sex if (sex_specific == 1 or sex_specific == 2) else cov_lst

        tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process)(pro, target_name, cov_needed) for pro in tqdm(pro_lst, desc=target_name, leave=False))
        tgt_out_df = pd.DataFrame(tgt_out_df, columns=['Pro_code', 'nb_individuals', 'nb_case', 'prop_case(%)', 'oratio', 'or_lbd', 'or_ubd', 'pval'])
        _, p_f_bfi = bonferroni_correction(tgt_out_df.pval.fillna(1), alpha=0.05)
        _, p_fdr, _, _ = multipletests(tgt_out_df.pval.fillna(1), method='fdr_bh')
        tgt_out_df['pval_bfi'] = p_f_bfi
        tgt_out_df['pval_fdr'] = p_fdr
        tgt_out_df.loc[tgt_out_df['pval_bfi'] >= 1, 'pval_bfi'] = 1
        tgt_out_df['or_output'], tgt_out_df['pval_significant'] = results_summary(tgt_out_df)
        tgt_out_df = tgt_out_df[['Pro_code', 'nb_individuals', 'nb_case', 'prop_case(%)', 'oratio', 'or_lbd',
                                 'or_ubd', 'pval', 'pval_bfi','pval_fdr', 'or_output', 'pval_significant']]
        tgt_out_df.rename(columns={'oratio': 'HR'}, inplace=True)
        tgt_out_df.to_csv(os.path.join(save_dir, f'COX_{target_name}.csv'), index=False)
    except Exception as e:
        print(f"Error processing {target_name}: {e}")
        traceback.print_exc()
        bad_target += [target_name]
        continue
    time_end = time.time()
    print(f"Time taken for {target_name}: {time_end - time_start:.2f} seconds")

bad_target_df = pd.DataFrame(bad_target, columns=['bad_target'])
bad_target_df.to_csv(os.path.join(save_dir, 'AAA_bad_target.csv'), index=False)


