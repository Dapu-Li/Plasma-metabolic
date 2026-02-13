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
Binary_traits = traits_code[traits_code['Variable.Type'] == 'Binary']
Binary_traits = Binary_traits['Code'].tolist()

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


def process_lg(pro, target, cov_needed):
    try:
        tmp_df = df[['id'] + cov_needed + [target, pro]].copy()
        tmp_df.rename(columns={pro: 'x_pro', target: 'target_y'}, inplace=True)
        tmp_df.dropna(subset=['target_y'], inplace=True)
        tmp_df.reset_index(drop=True, inplace=True)

        nb_all = len(tmp_df)
        nb_case = tmp_df['target_y'].sum()
        prop_case = np.round(nb_case / nb_all * 100, 3) if nb_all > 0 else 0

        Y = tmp_df['target_y']
        X = tmp_df[cov_needed + ['x_pro']]
        log_mod = sm.Logit(Y, sm.add_constant(X)).fit(disp=False)

        oratio = np.round(np.exp(log_mod.params['x_pro']), 5)
        pval = log_mod.pvalues['x_pro']
        ci_mod = log_mod.conf_int(alpha=0.05)
        lbd = np.round(np.exp(ci_mod.loc['x_pro'][0]), 5)
        ubd = np.round(np.exp(ci_mod.loc['x_pro'][1]), 5)

        return [pro, nb_all, nb_case, prop_case, oratio, lbd, ubd, pval]

    except Exception as e:
        print(f"Error processing {pro} (target: {target}): {e}")
        return [pro, nb_all if 'nb_all' in locals() else 0,
                nb_case if 'nb_case' in locals() else 0,
                prop_case if 'prop_case' in locals() else 0,
                np.nan, np.nan, np.nan, np.nan]

# target_name = Binary_traits[0]
# tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process)(pro, target_name) for pro in pro_lst[:5])

nb_cpus = 20
save_dir = os.path.join(root_path, 'Results/Subgroup/traits_women')
os.makedirs(save_dir, exist_ok=True)

#Binary_traits = Binary_traits[:3]
# target_name = Binary_traits[1]
# df只选择男性
df = df
cov_needed = cov_lst_no_sex
bad_tgt_lst = []


for target_name in tqdm(Binary_traits):

    save_path = os.path.join(save_dir, f'LG_{target_name}.csv')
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
        nb_case = dd['target_y'].value_counts().get(1, 0)
        nb_control = dd['target_y'].value_counts().get(0, 0)

        if sample < 1000:
            print(f"❌Sample size for {target_name} is less than 1000, skipping.")
            bad_tgt_lst.append(target_name)
            with open(os.path.join(save_dir, f'nb_{target_name}.txt'), 'a') as f:
                f.write(f"{target_name}: {sample}\n")
            continue
        elif nb_case < 100 or nb_control < 100:
            print(f"❌Sample size for {target_name} is less than 100 for either case or control, skipping.")
            bad_tgt_lst.append(target_name)
            with open(os.path.join(save_dir, f'nb_{target_name}.txt'), 'a') as f:
                f.write(f"{target_name}: Sample size {sample}, Cases {nb_case}, Controls {nb_control}\n")
            continue

        else:
            tgt_out_df = Parallel(n_jobs=nb_cpus)(delayed(process_lg)(pro, target_name, cov_needed) for pro in tqdm(pro_lst, desc=target_name, leave=False))
            # tgt_out_df = pd.DataFrame(tgt_out_df, columns=['Pro_code', 'nb_all', 'nb_case', 'prop_case', 'oratio', 'lbd', 'ubd', 'pval'])
            tgt_out_df = pd.DataFrame(tgt_out_df,columns=['Pro_code', 'nb_individuals', 'nb_case', 'prop_case(%)', 'oratio','or_lbd', 'or_ubd', 'pval'])

            tgt_out_df['pval'] = tgt_out_df['pval'].fillna(1)
            _, p_f_bfi = bonferroni_correction(tgt_out_df.pval, alpha=0.05)
            _, p_fdr, _, _ = multipletests(tgt_out_df.pval, method='fdr_bh')
            tgt_out_df['pval_bfi'] = p_f_bfi
            tgt_out_df['pval_fdr'] = p_fdr
            tgt_out_df.loc[tgt_out_df['pval_bfi'] >= 1, 'pval_bfi'] = 1

            tgt_out_df['or_output'], tgt_out_df['pval_significant'] = results_summary(tgt_out_df)
            tgt_out_df = tgt_out_df[['Pro_code', 'nb_individuals', 'nb_case', 'prop_case(%)', 'oratio', 'or_lbd',
                                     'or_ubd', 'pval', 'pval_bfi', 'pval_fdr', 'or_output', 'pval_significant']]
            tgt_out_df.rename(columns={'oratio': 'or'}, inplace=True)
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







