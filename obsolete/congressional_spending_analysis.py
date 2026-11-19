import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
import scipy.stats as stats
import warnings
from pathlib import Path

# =========================================================
# GLOBAL CONTROL FLAGS & CONFIGURATION
# =========================================================
GENERAL_ELECTION_ONLY = True
MIN_SPENDING_THRESHOLD = 5000
REDISTRICTING_YEARS = {2002, 2012, 2022}

# Set to True to re-process historical files
FORCE_RECALCULATE_HISTORICAL = False

BASE_DIR = Path(__file__).resolve().parent
hist_house_path = os.path.join(BASE_DIR, 'historical_data', '1976-2024-house.tab')
hist_senate_path = os.path.join(BASE_DIR, 'historical_data', '1976-2024-senate-state.csv')

output_fig_dir = os.path.join(BASE_DIR, 'output_figures')
cache_dir = os.path.join(BASE_DIR, 'processed_cache')
os.makedirs(output_fig_dir, exist_ok=True)
os.makedirs(cache_dir, exist_ok=True)

cache_df_all_path = os.path.join(cache_dir, 'cached_df_all_1998_2024.csv')
cache_df_macro_path = os.path.join(cache_dir, 'cached_df_macro_1998_2024.csv')
cache_df_macro_chamber_path = os.path.join(
    cache_dir, 'cached_df_macro_chamber_1998_2024.csv'
)

NON_VOTING_DELEGATE_MEMBERS = ['AS', 'GU', 'MP', 'PR', 'VI', 'DC']

warnings.filterwarnings('ignore', category=FutureWarning)

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def assign_P_value(pty_str):
    """Assigns P = 1.0 (Dem), P = 0.0 (Rep), P = 0.5 (Neutral/Other)."""
    if pd.isna(pty_str):
        return 0.5
    pty = str(pty_str).upper().strip()
    if pty in ['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL']:
        return 1.0
    elif pty in ['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP']:
        return 0.0
    else:
        return 0.5

def multi_layer_sanity_filter(df, min_spending_threshold):
    filter_results = []
    for idx, row in df.iterrows():
        reasons = []
        off = str(row['office_letter'])
        cand_id = str(row['cand_id'])
        
        if off == 'S':
            clean_dist = 0
        else:
            try:
                clean_dist = int(float(row['cand_office_district']))
            except (ValueError, TypeError):
                clean_dist = 0
                reasons.append("Unparseable/Missing District Number")

        if row['ttl_receipts'] <= 0 and row['ttl_disb'] > 0:
            reasons.append("Zero Receipts despite Direct Disbursements")
            
        if 0 < row['ttl_disb'] < min_spending_threshold:
            reasons.append(f"Low Spending (< ${min_spending_threshold:,})")

        filter_results.append({
            'cand_id': row['cand_id'],
            'clean_district': clean_dist,
            'is_valid': len(reasons) == 0,
            'reasons': "; ".join(reasons) if reasons else "Valid"
        })
        
    return pd.DataFrame(filter_results)

def compute_macro_stats(fec_yr_df, yr):
    """Generates standardized macro trend aggregations for a single election year."""
    if fec_yr_df.empty: return None
    
    # 1. Standardize and clean party strings
    pty_clean = fec_yr_df['cand_pty_aff'].astype(str).str.strip().str.upper()
    
    dem_variants = ['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL', 'DEMOCRATIC-FARMER-LABOR']
    rep_variants = ['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP']
    
    is_dem = pty_clean.isin(dem_variants)
    is_rep = pty_clean.isin(rep_variants)
    is_ind = ~(is_dem | is_rep)
    
    incs = fec_yr_df[fec_yr_df['cand_ici'].astype(str).str.upper() == 'I'].copy()
    chals = fec_yr_df[fec_yr_df['cand_ici'].astype(str).str.upper() == 'C'].copy()
    tot_incs = len(incs)
    
    if tot_incs == 0:
        return None

    incs_pty = incs['cand_pty_aff'].astype(str).str.strip().str.upper()
    dem_incs = incs_pty.isin(dem_variants).sum()
    rep_incs = incs_pty.isin(rep_variants).sum()
    ind_incs = tot_incs - (dem_incs + rep_incs)

    # Calculate winner shares if head-to-head race records are available for the year
    inc_win_pct, chal_win_pct = np.nan, np.nan
    dem_win_pct, rep_win_pct, ind_win_pct = np.nan, np.nan, np.nan

    df_h2h_yr = df_all[df_all['year'] == yr]

    if df_h2h_yr is not None and not df_h2h_yr.empty:
        # Assuming CV > 50 indicates a challenger win in two-party races
        total_races = len(df_h2h_yr.dropna(subset=['CV']))
        if total_races > 0:
            chal_wins = (df_h2h_yr['CV'] > 50).sum()
            inc_wins = total_races - chal_wins
            
            inc_win_pct = (inc_wins / total_races) * 100
            chal_win_pct = (chal_wins / total_races) * 100

            dem_wins = ((df_h2h_yr['P'] == 1.0) & (df_h2h_yr['CV'] > 50)) | ((df_h2h_yr['P'] == 0.0) & (df_h2h_yr['CV'] <= 50))
            rep_wins = ((df_h2h_yr['P'] == 0.0) & (df_h2h_yr['CV'] > 50)) | ((df_h2h_yr['P'] == 1.0) & (df_h2h_yr['CV'] <= 50))
            
            dem_win_pct = (dem_wins.sum() / total_races) * 100
            rep_win_pct = (rep_wins.sum() / total_races) * 100
            ind_win_pct = 100.0 - (dem_win_pct + rep_win_pct)
    
    return {
        'year': yr,
        'dem_incs_pct': dem_incs / tot_incs,
        'rep_incs_pct': rep_incs / tot_incs,
        'ind_incs_pct': ind_incs / tot_incs,
        'inc_exp': incs['total_expenditure'].sum(),
        'chal_exp': chals['total_expenditure'].sum(),
        'dem_exp': fec_yr_df.loc[is_dem, 'total_expenditure'].sum(),
        'rep_exp': fec_yr_df.loc[is_rep, 'total_expenditure'].sum(),
        'ind_exp': fec_yr_df.loc[is_ind, 'total_expenditure'].sum(),
        'dem_dir': fec_yr_df.loc[is_dem, 'candidate_raised_spending'].sum(),
        'dem_com': fec_yr_df.loc[is_dem, 'party_committee_spending_total'].sum(),
        'dem_ind': fec_yr_df.loc[is_dem, 'total_indirect_spending'].sum(),
        'rep_dir': fec_yr_df.loc[is_rep, 'candidate_raised_spending'].sum(),
        'rep_com': fec_yr_df.loc[is_rep, 'party_committee_spending_total'].sum(),
        'rep_ind': fec_yr_df.loc[is_rep, 'total_indirect_spending'].sum(),
        'ind_dir': fec_yr_df.loc[is_ind, 'candidate_raised_spending'].sum(),
        'ind_com': fec_yr_df.loc[is_ind, 'party_committee_spending_total'].sum(),
        'ind_ind': fec_yr_df.loc[is_ind, 'total_indirect_spending'].sum(),
        'inc_win_pct': inc_win_pct,
        'chal_win_pct': chal_win_pct,
        'dem_win_pct': dem_win_pct,
        'rep_win_pct': rep_win_pct,
        'ind_win_pct': ind_win_pct
    }

# =========================================================
# HELPER DATA LOADERS FOR SINGLE YEAR ELECTION DATA
# =========================================================
def load_year_fec_data(year, base_dir, general_only=True):
    year_str = str(year)[-2:]
    webl_path = os.path.join(base_dir, 'house_and_senate_direct', f'webl{year_str}', f'webl{year_str}.txt')
    if not os.path.exists(webl_path):
        return pd.DataFrame()
        
    webl_cols = ['cand_id', 'cand_name', 'cand_ici', 'pty_cd', 'cand_pty_aff', 
                 'ttl_receipts', 'trans_from_auth', 'ttl_disb', 'trans_to_auth', 
                 'coh_bop', 'coh_cop', 'cand_contrib', 'cand_loans', 'other_loans', 
                 'cand_loan_repay', 'other_loan_repay', 'debts_owed_by', 'ttl_indiv_contrib', 
                 'cand_office_st', 'cand_office_district', 'spec_election', 'prim_election', 
                 'run_election', 'gen_election', 'gen_election_precent', 'other_pol_cmte_contrib', 
                 'pol_pty_contrib', 'cvg_end_dt', 'indiv_refunds', 'cmte_refunds']

    df_webl = pd.read_csv(webl_path, sep="|", header=None, names=webl_cols, low_memory=False)

    df_webl['clean_disb'] = df_webl['ttl_disb'] - df_webl['trans_to_auth'].fillna(0)
    df_webl['clean_receipts'] = df_webl['ttl_receipts'] - df_webl['trans_from_auth'].fillna(0)
    df_webl['office_letter'] = df_webl['cand_id'].str[0]
    df_webl = df_webl[df_webl['office_letter'].isin(['H', 'S'])].copy()
    df_webl = df_webl[~df_webl['cand_office_st'].str.upper().isin(NON_VOTING_DELEGATE_MEMBERS)].copy()
    df_webl = df_webl[df_webl['ttl_disb'] > 0].copy()

    filter_df = multi_layer_sanity_filter(df_webl, min_spending_threshold=MIN_SPENDING_THRESHOLD)
    df_webl = df_webl.merge(filter_df, on='cand_id')
    df_webl = df_webl[df_webl['is_valid']].copy()

    office_map = {'H': '[H]', 'S': '[S]'}
    df_webl['office_code'] = df_webl['office_letter'].map(office_map)
    df_webl['office_type'] = df_webl['office_letter'].map({'H': 'House', 'S': 'Senate'})

    def get_party_label(pty):
        if pd.isna(pty): return "(I)"
        pty = str(pty).upper()
        if pty in ['DEM', 'DEMOCRATIC PARTY']: return "(D)"
        elif pty in ['REP', 'REPUBLICAN PARTY']: return "(R)"
        return "(I)"

    df_webl['cand_label'] = df_webl.apply(lambda row: f"{row['cand_name']} {get_party_label(row['cand_pty_aff'])} {row['office_code']}", axis=1)
    df_webl['race_id'] = df_webl['office_letter'] + "_" + df_webl['cand_office_st'] + "_" + df_webl['clean_district'].astype(str)

    # CANDIDATE SELECTION
    sort_col = 'ttl_disb' if 'ttl_disb' in df_webl.columns else ('ttl_receipts' if 'ttl_receipts' in df_webl.columns else None)
    if sort_col:
        df_webl_sorted = df_webl.sort_values(by=['race_id', sort_col], ascending=[True, False])
    else:
        df_webl_sorted = df_webl.copy()

    idx_dem_sorted = df_webl_sorted['cand_pty_aff'].isin(['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL'])
    idx_rep_sorted = df_webl_sorted['cand_pty_aff'].isin(['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'])

    main_dems = df_webl_sorted.loc[idx_dem_sorted].drop_duplicates(subset=['race_id'], keep='first').set_index('race_id')['cand_id'].to_dict()
    main_reps = df_webl_sorted.loc[idx_rep_sorted].drop_duplicates(subset=['race_id'], keep='first').set_index('race_id')['cand_id'].to_dict()

    comm_path = os.path.join(base_dir, 'committee_summaries', f'committee_summary_{year}.csv')
    if os.path.exists(comm_path):
        df_party = pd.read_csv(comm_path, low_memory=False)
        if 'transaction_tp' in df_party.columns:
            df_party['transaction_tp'] = df_party['transaction_tp'].astype(str).str.upper()
            if general_only and 'fec_election_tp' in df_party.columns:
                df_party_coord = df_party[(df_party['cand_id'].notna()) & (df_party['cand_id'] != '') & 
                                          (df_party['transaction_tp'] == '24C') &
                                          (df_party['fec_election_tp'].astype(str).str.strip().str.upper().str.startswith('G'))].copy()
            else:
                df_party_coord = df_party[(df_party['cand_id'].notna()) & (df_party['cand_id'] != '') & 
                                          (df_party['transaction_tp'] == '24C')].copy()
            party_contrib_agg = df_party_coord.groupby('cand_id')['transaction_amt'].sum().reset_index()
            party_contrib_agg.rename(columns={'transaction_amt': 'party_coordinated_expenditures'}, inplace=True)
        else:
            party_contrib_agg = pd.DataFrame(columns=['cand_id', 'party_coordinated_expenditures'])
    else:
        party_contrib_agg = pd.DataFrame(columns=['cand_id', 'party_coordinated_expenditures'])

    ie_path = os.path.join(base_dir, 'independent_expenditures', f'independent_expenditure_{year}.csv')
    if os.path.exists(ie_path):
        df_ie = pd.read_csv(ie_path, low_memory=False)
        if {'spe_id', 'cand_id', 'dissem_dt', 'exp_amo'}.issubset(df_ie.columns):
            df_ie = df_ie.sort_values(by=['spe_id', 'cand_id', 'dissem_dt']).drop_duplicates(subset=['spe_id', 'cand_id', 'dissem_dt', 'exp_amo'], keep='last')
        if general_only:
            ele_col = 'fec_election_tp' if 'fec_election_tp' in df_ie.columns else ('can_office_ele' if 'can_office_ele' in df_ie.columns else None)
            if ele_col and ele_col in df_ie.columns:
                df_ie = df_ie[df_ie[ele_col].astype(str).str.strip().str.upper().str.startswith('G')].copy()

        df_ie['can_office_dis_clean'] = pd.to_numeric(df_ie['can_office_dis'], errors='coerce').fillna(0).astype(int)
        if 'can_office' in df_ie.columns:
            df_ie.loc[df_ie['can_office'] == 'S', 'can_office_dis_clean'] = 0
            df_ie['race_id'] = df_ie['can_office'] + "_" + df_ie['can_office_state'] + "_" + df_ie['can_office_dis_clean'].astype(str)

        ie_agg = df_ie.groupby(['cand_id', 'sup_opp'])['exp_amo'].sum().unstack(fill_value=0).reset_index()
        if 'S' not in ie_agg.columns: ie_agg['S'] = 0
        if 'O' not in ie_agg.columns: ie_agg['O'] = 0

        opp_transfers = []
        for idx, row in df_ie[df_ie['sup_opp'] == 'O'].iterrows():
            race = row.get('race_id', '')
            target_party = row.get('cand_pty_aff', '')
            if target_party in ['DEM', 'DEMOCRATIC PARTY'] and race in main_reps:
                opp_transfers.append({'cand_id': main_reps[race], 'opp_benefit': row['exp_amo']})
            elif target_party in ['REP', 'REPUBLICAN PARTY'] and race in main_dems:
                opp_transfers.append({'cand_id': main_dems[race], 'opp_benefit': row['exp_amo']})

        df_opp_transfers = pd.DataFrame(opp_transfers)
        if not df_opp_transfers.empty:
            df_opp_transfers = df_opp_transfers.groupby('cand_id')['opp_benefit'].sum().reset_index()
        else:
            df_opp_transfers = pd.DataFrame(columns=['cand_id', 'opp_benefit'])
    else:
        ie_agg = pd.DataFrame(columns=['cand_id', 'S', 'O'])
        df_opp_transfers = pd.DataFrame(columns=['cand_id', 'opp_benefit'])

    final_df = df_webl[[
        'cand_id', 'cand_name', 'cand_label', 'cand_pty_aff', 'cand_ici', 'office_type', 
        'race_id', 'ttl_receipts', 'ttl_disb', 'trans_to_auth', 'trans_from_auth', 
        'pol_pty_contrib', 'other_pol_cmte_contrib', 'gen_election', 'prim_election',
        'cvg_end_dt'
    ]].copy()

    final_df = final_df.merge(ie_agg[['cand_id', 'S', 'O']], on='cand_id', how='left')
    final_df = final_df.merge(df_opp_transfers, on='cand_id', how='left')
    final_df = final_df.merge(party_contrib_agg, on='cand_id', how='left')

    numeric_cols = ['S', 'O', 'opp_benefit', 'party_coordinated_expenditures', 'trans_to_auth', 'trans_from_auth', 'pol_pty_contrib', 'other_pol_cmte_contrib']
    for col in numeric_cols:
        if col in final_df.columns:
            final_df[col] = pd.to_numeric(final_df[col], errors='coerce').fillna(0.0)

    if general_only:
        gen_disb = pd.to_numeric(final_df['gen_election'], errors='coerce').fillna(0)
        final_df['direct_spending'] = np.where(gen_disb > 0, gen_disb, final_df['ttl_disb'] - final_df['trans_to_auth'].fillna(0))
    else:
        final_df['direct_spending'] = final_df['ttl_disb'] - final_df['trans_to_auth'].fillna(0)

    final_df['incoming_party_pac_funding'] = final_df['trans_from_auth'].fillna(0) + final_df['pol_pty_contrib'].fillna(0) + final_df['other_pol_cmte_contrib'].fillna(0)
    final_df['candidate_raised_spending'] = (final_df['direct_spending'] - final_df['incoming_party_pac_funding']).clip(lower=0)
    final_df['party_committee_spending_total'] = final_df['incoming_party_pac_funding'] + final_df['party_coordinated_expenditures']
    final_df['independent_support'] = final_df['S']
    final_df['independent_opposition_benefit'] = final_df['opp_benefit']
    final_df['total_indirect_spending'] = final_df['independent_support'] + final_df['independent_opposition_benefit']
    
    final_df['total_expenditure'] = final_df['candidate_raised_spending'] + final_df['party_committee_spending_total'] + final_df['total_indirect_spending']
    final_df['year'] = year
    return final_df

def load_historical_file(file_path):
    try:
        df = pd.read_csv(file_path, low_memory=False)
        if len(df.columns) > 1: return df
    except Exception: pass
    try:
        return pd.read_csv(file_path, sep='\t', low_memory=False)
    except Exception:
        return pd.read_csv(file_path, sep=None, engine='python')

# =========================================================
# LOAD CACHE OR RUN HISTORICAL PROCESSING (1998-2024)
# =========================================================
print("=" * 75)
print("  MULTI-YEAR CAMPAIGN FINANCE & REGRESSION ANALYSIS (1998-2024)  ")
print("=" * 75)

if not FORCE_RECALCULATE_HISTORICAL and os.path.exists(cache_df_all_path) and os.path.exists(cache_df_macro_path):
    print("--> CHECKPOINT LOADED: Reading historical 1998-2024 dataset from cache...")
    df_all = pd.read_csv(cache_df_all_path)
    df_macro = pd.read_csv(cache_df_macro_path)
    print(f"--> Loaded {len(df_all):,} historical race observations.")
else:
    print("--> CACHE MISS/OVERRIDE: Processing historical dataset from raw files (1998-2024)...")
    
    df_hist_house = load_historical_file(hist_house_path)
    if 'stage' in df_hist_house.columns:
        df_hist_house = df_hist_house[df_hist_house['stage'].astype(str).str.upper() == 'GEN'].copy()

    district_col = 'district' if 'district' in df_hist_house.columns else ('dist' if 'dist' in df_hist_house.columns else df_hist_house.columns[7])
    df_hist_house['office_letter'] = 'H'
    df_hist_house['clean_district'] = pd.to_numeric(df_hist_house[district_col], errors='coerce').fillna(0).astype(int)
    df_hist_house['race_id'] = "H_" + df_hist_house['state_po'].astype(str).str.upper() + "_" + df_hist_house['clean_district'].astype(str)

    df_hist_senate = load_historical_file(hist_senate_path)
    if 'stage' in df_hist_senate.columns:
        df_hist_senate = df_hist_senate[df_hist_senate['stage'].astype(str).str.upper() == 'GEN'].copy()
    df_hist_senate['race_id'] = "S_" + df_hist_senate['state_po'].astype(str).str.upper() + "_0"

    hist_years = list(range(1998, 2025, 2))
    all_years_pairs = []

    # =========================================================
    # PASS 1: BUILD HEAD-TO-HEAD MATCHUP DATASET (df_all)
    # =========================================================
    for yr in hist_years:
        print(f"    [Pass 1] Processing H2H Races for Year {yr}...")
        fec_yr_df = load_year_fec_data(yr, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)
        if fec_yr_df.empty:
            continue

        hist_yr_h = df_hist_house[df_hist_house['year'] == yr].copy()
        hist_yr_dem_rep_h = hist_yr_h[hist_yr_h['party'].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'REPUBLICAN', 'DEM', 'REP'])].copy()
        
        hist_yr_s = df_hist_senate[df_hist_senate['year'] == yr].copy()
        party_col_s = 'party_detailed' if 'party_detailed' in hist_yr_s.columns else 'party'
        vote_col_s = 'candidatevotes' if 'candidatevotes' in hist_yr_s.columns else 'votes'
        hist_yr_dem_rep_s = hist_yr_s[hist_yr_s[party_col_s].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'REPUBLICAN', 'DEM', 'REP'])].copy()

        is_redistricting_yr = yr in REDISTRICTING_YEARS
        hist_prev_h = df_hist_house[df_hist_house['year'] == (yr - 2)].copy()
        prev_party_shares = {}
        
        if not is_redistricting_yr and not hist_prev_h.empty:
            prev_dem_rep = hist_prev_h[hist_prev_h['party'].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'REPUBLICAN', 'DEM', 'REP'])].copy()
            for r_id, r_grp in prev_dem_rep.groupby('race_id'):
                tot_v = r_grp['candidatevotes'].sum()
                if tot_v > 0:
                    dem_v = r_grp[r_grp['party'].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'DEM'])]['candidatevotes'].sum()
                    rep_v = r_grp[r_grp['party'].astype(str).str.upper().isin(['REPUBLICAN', 'REP'])]['candidatevotes'].sum()
                    prev_party_shares[r_id] = {'DEM': (dem_v / tot_v) * 100, 'REP': (rep_v / tot_v) * 100}

        for race_id, group in fec_yr_df.groupby('race_id'):
            chamber = 'H' if race_id.startswith('H_') else 'S'
            incumbents = group[group['cand_ici'].astype(str).str.upper() == 'I']
            challengers = group[group['cand_ici'].astype(str).str.upper() == 'C']
            
            if not incumbents.empty and not challengers.empty:
                inc = incumbents.nlargest(1, 'total_expenditure').iloc[0]
                chal = challengers.nlargest(1, 'total_expenditure').iloc[0]
                
                P = assign_P_value(chal['cand_pty_aff'])
                chal_party_code = 'DEM' if P == 1.0 else ('REP' if P == 0.0 else 'IND/OTH')

                if chamber == 'H':
                    hist_race = hist_yr_dem_rep_h[hist_yr_dem_rep_h['race_id'] == race_id]
                    tot_votes = hist_race['candidatevotes'].sum()
                    if tot_votes > 0:
                        chal_party_rows = hist_race[hist_race['party'].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'DEM'] if P == 1.0 else ['REPUBLICAN', 'REP'])]
                        chal_votes = chal_party_rows['candidatevotes'].sum() if not chal_party_rows.empty else 0
                        CV = (chal_votes / tot_votes) * 100
                    else:
                        CV = np.nan
                    
                    CPS = prev_party_shares[race_id].get(chal_party_code, np.nan) if not is_redistricting_yr and race_id in prev_party_shares else np.nan
                    inc_name_clean = str(inc['cand_name']).strip().upper()
                    prev_inc_match = hist_prev_h[(hist_prev_h['race_id'] == race_id) & (hist_prev_h['candidate'].astype(str).str.upper().str.contains(inc_name_clean[:5], na=False))] if not hist_prev_h.empty else pd.DataFrame()
                    IP = 1 if not prev_inc_match.empty else 0
                    
                    yrs_count, curr_yr = 0, yr - 2
                    while True:
                        hist_check = df_hist_house[(df_hist_house['year'] == curr_yr) & (df_hist_house['race_id'] == race_id)]
                        inc_win = hist_check[(hist_check['candidate'].astype(str).str.upper().str.contains(inc_name_clean[:5], na=False))]
                        if not inc_win.empty:
                            yrs_count += 2
                            curr_yr -= 2
                        else: break
                    YRS = yrs_count

                else:
                    hist_race = hist_yr_dem_rep_s[hist_yr_dem_rep_s['race_id'] == race_id]
                    tot_votes = hist_race[vote_col_s].sum()
                    if tot_votes > 0:
                        chal_party_rows = hist_race[hist_race[party_col_s].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'DEM'] if P == 1.0 else ['REPUBLICAN', 'REP'])]
                        chal_votes = chal_party_rows[vote_col_s].sum() if not chal_party_rows.empty else 0
                        CV = (chal_votes / tot_votes) * 100
                    else:
                        CV = np.nan
                    CPS, IP, YRS = np.nan, np.nan, np.nan
                    
                CE = chal['total_expenditure'] / 1000.0
                IE = inc['total_expenditure'] / 1000.0

                all_years_pairs.append({
                    'year': yr, 'race_id': race_id, 'chamber': chamber, 'CV': CV, 'CE': CE, 'IE': IE, 
                    'P': P, 'CPS': CPS, 'IP': IP, 'YRS': YRS, 
                    'lnCE': np.log(max(chal['total_expenditure'], 1.0)), 'lnIE': np.log(max(inc['total_expenditure'], 1.0))
                })

    df_all = pd.DataFrame(all_years_pairs)

    # =========================================================
    # PASS 2: BUILD MACRO TREND AGGREGATIONS (df_macro)
    # =========================================================
    macro_data = []
    for yr in hist_years:
        print(f"    [Pass 2] Computing Macro Win Rates for Year {yr}...")
        fec_yr_df = load_year_fec_data(yr, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)
        if fec_yr_df.empty:
            continue
            
        df_h2h_yr = df_all[df_all['year'] == yr]
        macro_stat = compute_macro_stats(fec_yr_df, yr)
        if macro_stat: 
            macro_data.append(macro_stat)

    df_macro = pd.DataFrame(macro_data)

    # SAVE COMPLETED CHECKPOINTS
    df_all.to_csv(cache_df_all_path, index=False)
    df_macro.to_csv(cache_df_macro_path, index=False)
    print("--> CHECKPOINT CREATED: Saved 1998-2024 processed data and win percentages to cache directory.")

if (
    not FORCE_RECALCULATE_HISTORICAL
    and os.path.exists(cache_df_macro_chamber_path)
):
    df_macro_chamber = pd.read_csv(cache_df_macro_chamber_path)
else:
    macro_chamber_data = []
    for yr in range(1998, 2025, 2):
        fec_yr_df = load_year_fec_data(
            yr, BASE_DIR, general_only=GENERAL_ELECTION_ONLY
        )
        for chamber, office_type in [('House', 'House'), ('Senate', 'Senate')]:
            chamber_stats = compute_macro_stats(
                fec_yr_df[fec_yr_df['office_type'] == office_type], yr
            )
            if chamber_stats:
                chamber_stats['chamber'] = chamber
                macro_chamber_data.append(chamber_stats)
    df_macro_chamber = pd.DataFrame(macro_chamber_data)
    df_macro_chamber.to_csv(cache_df_macro_chamber_path, index=False)

# =========================================================
# RUN REGRESSIONS & GENERATE TABLES
# =========================================================
print("\n" + "=" * 75)
print(" RUNNING REGRESSIONS & SAVING CSV TABLES ")
print("=" * 75)

reg_years = [y for y in range(1998, 2025, 2) if y in df_all['year'].unique()]
model1_res, model2_res, model3_res = [], [], []
csv_table_data = []
coefs_m1, coefs_m3 = [], []
rmses_m1, rmses_m3 = [], []

# --- INJECT JACOBSON 1972/1974 REFERENCE DATA ---
# Table 1: House CV OLS (Model 1)
model1_res.extend([
    {'year': 1972, 'variable': 'CE', 'std_coef': .51, 'std_ci_lower': .51, 'std_ci_upper': .51},
    {'year': 1972, 'variable': 'IE', 'std_coef': -.01, 'std_ci_lower': -.01, 'std_ci_upper': -.01},
    {'year': 1972, 'variable': 'P', 'std_coef': -.03, 'std_ci_lower': -.03, 'std_ci_upper': -.03},
    {'year': 1972, 'variable': 'CPS', 'std_coef': .33, 'std_ci_lower': .33, 'std_ci_upper': .33},
    {'year': 1974, 'variable': 'CE', 'std_coef': .48, 'std_ci_lower': .48, 'std_ci_upper': .48},
    {'year': 1974, 'variable': 'IE', 'std_coef': -.11, 'std_ci_lower': -.11, 'std_ci_upper': -.11},
    {'year': 1974, 'variable': 'P', 'std_coef': .42, 'std_ci_lower': .42, 'std_ci_upper': .42},
    {'year': 1974, 'variable': 'CPS', 'std_coef': .28, 'std_ci_lower': .28, 'std_ci_upper': .28},
])
csv_table_data.extend([
    {'Year': 1972, 'N': 296, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'Intercept (a)', 'Coefficient': 20.7, 't_ratio': np.nan, 'Std_Coefficient': np.nan, 'R_squared': .49},
    {'Year': 1972, 'N': 296, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'CE', 'Coefficient': .112, 't_ratio': 9.42, 'Std_Coefficient': .51, 'R_squared': .49},
    {'Year': 1972, 'N': 296, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'IE', 'Coefficient': -.002, 't_ratio': -.14, 'Std_Coefficient': -.01, 'R_squared': .49},
    {'Year': 1972, 'N': 296, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'P', 'Coefficient': -.47, 't_ratio': -.61, 'Std_Coefficient': -.03, 'R_squared': .49},
    {'Year': 1972, 'N': 296, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'CPS', 'Coefficient': .299, 't_ratio': 6.94, 'Std_Coefficient': .33, 'R_squared': .49},
    {'Year': 1974, 'N': 319, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'Intercept (a)', 'Coefficient': 15.6, 't_ratio': np.nan, 'Std_Coefficient': np.nan, 'R_squared': .65},
    {'Year': 1974, 'N': 319, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'CE', 'Coefficient': .121, 't_ratio': 10.45, 'Std_Coefficient': .48, 'R_squared': .65},
    {'Year': 1974, 'N': 319, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'IE', 'Coefficient': -.028, 't_ratio': -2.34, 'Std_Coefficient': -.11, 'R_squared': .65},
    {'Year': 1974, 'N': 319, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'P', 'Coefficient': 9.78, 't_ratio': 11.19, 'Std_Coefficient': .42, 'R_squared': .65},
    {'Year': 1974, 'N': 319, 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'CPS', 'Coefficient': .351, 't_ratio': 7.75, 'Std_Coefficient': .28, 'R_squared': .65},
])

# Table 2: House IE OLS (Model 2)
model2_res.extend([
    {'year': 1972, 'variable': 'CE', 'std_coef': .54, 'std_ci_lower': .54, 'std_ci_upper': .54},
    {'year': 1972, 'variable': 'P', 'std_coef': .04, 'std_ci_lower': .04, 'std_ci_upper': .04},
    {'year': 1972, 'variable': 'CPS', 'std_coef': .06, 'std_ci_lower': .06, 'std_ci_upper': .06},
    {'year': 1972, 'variable': 'IP', 'std_coef': .13, 'std_ci_lower': .13, 'std_ci_upper': .13},
    {'year': 1972, 'variable': 'YRS', 'std_coef': -.15, 'std_ci_lower': -.15, 'std_ci_upper': -.15},
    {'year': 1974, 'variable': 'CE', 'std_coef': .51, 'std_ci_lower': .51, 'std_ci_upper': .51},
    {'year': 1974, 'variable': 'P', 'std_coef': .14, 'std_ci_lower': .14, 'std_ci_upper': .14},
    {'year': 1974, 'variable': 'CPS', 'std_coef': .14, 'std_ci_lower': .14, 'std_ci_upper': .14},
    {'year': 1974, 'variable': 'IP', 'std_coef': .00, 'std_ci_lower': .00, 'std_ci_upper': .00},
    {'year': 1974, 'variable': 'YRS', 'std_coef': -.01, 'std_ci_lower': -.01, 'std_ci_upper': -.01},
])
csv_table_data.extend([
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'Intercept (a)', 'Coefficient': 28.08, 't_ratio': np.nan, 'Std_Coefficient': np.nan, 'R_squared': .39},
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'CE', 'Coefficient': .522, 't_ratio': 10.33, 'Std_Coefficient': .54, 'R_squared': .39},
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'P', 'Coefficient': 3.31, 't_ratio': .87, 'Std_Coefficient': .04, 'R_squared': .39},
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'CPS', 'Coefficient': .224, 't_ratio': 1.05, 'Std_Coefficient': .06, 'R_squared': .39},
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'IP', 'Coefficient': 10.50, 't_ratio': 2.69, 'Std_Coefficient': .13, 'R_squared': .39},
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'YRS', 'Coefficient': -.789, 't_ratio': -2.69, 'Std_Coefficient': -.15, 'R_squared': .39},
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'PO', 'Coefficient': 3.10, 't_ratio': .69, 'Std_Coefficient': .03, 'R_squared': .39},
    {'Year': 1972, 'N': 296, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'L', 'Coefficient': .89, 't_ratio': .14, 'Std_Coefficient': .01, 'R_squared': .39},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'Intercept (a)', 'Coefficient': 14.11, 't_ratio': np.nan, 'Std_Coefficient': np.nan, 'R_squared': .47},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'CE', 'Coefficient': .495, 't_ratio': 10.30, 'Std_Coefficient': .51, 'R_squared': .47},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'P', 'Coefficient': 12.69, 't_ratio': 2.88, 'Std_Coefficient': .14, 'R_squared': .47},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'CPS', 'Coefficient': .673, 't_ratio': 3.05, 'Std_Coefficient': .14, 'R_squared': .47},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'IP', 'Coefficient': .10, 't_ratio': .02, 'Std_Coefficient': .00, 'R_squared': .47},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'YRS', 'Coefficient': -.035, 't_ratio': -.11, 'Std_Coefficient': -.01, 'R_squared': .47},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'PO', 'Coefficient': 6.79, 't_ratio': 1.45, 'Std_Coefficient': .07, 'R_squared': .47},
    {'Year': 1974, 'N': 319, 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'L', 'Coefficient': -12.50, 't_ratio': -2.00, 'Std_Coefficient': -.10, 'R_squared': .47},
])

# Table 7: Senate CV Semilog (Model 3)
model3_res.extend([
    {'year': 1972, 'variable': 'lnCE', 'std_coef': .78, 'std_ci_lower': .78, 'std_ci_upper': .78},
    {'year': 1972, 'variable': 'lnIE', 'std_coef': -.49, 'std_ci_lower': -.49, 'std_ci_upper': -.49},
    {'year': 1972, 'variable': 'P', 'std_coef': .14, 'std_ci_lower': .14, 'std_ci_upper': .14},
    {'year': 1974, 'variable': 'lnCE', 'std_coef': .78, 'std_ci_lower': .78, 'std_ci_upper': .78},
    {'year': 1974, 'variable': 'lnIE', 'std_coef': -.20, 'std_ci_lower': -.20, 'std_ci_upper': -.20},
    {'year': 1974, 'variable': 'P', 'std_coef': .55, 'std_ci_lower': .55, 'std_ci_upper': .55},
])
csv_table_data.extend([
    {'Year': 1972, 'N': 25, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'Intercept (a)', 'Coefficient': 41.8, 't_ratio': np.nan, 'Std_Coefficient': np.nan, 'R_squared': .47},
    {'Year': 1972, 'N': 25, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'lnCE', 'Coefficient': 5.55, 't_ratio': 4.15, 'Std_Coefficient': .78, 'R_squared': .47},
    {'Year': 1972, 'N': 25, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'lnIE', 'Coefficient': -4.81, 't_ratio': -2.77, 'Std_Coefficient': -.49, 'R_squared': .47},
    {'Year': 1972, 'N': 25, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'P', 'Coefficient': 2.49, 't_ratio': .81, 'Std_Coefficient': .14, 'R_squared': .47},
    {'Year': 1974, 'N': 22, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'Intercept (a)', 'Coefficient': 35.4, 't_ratio': np.nan, 'Std_Coefficient': np.nan, 'R_squared': .81},
    {'Year': 1974, 'N': 22, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'lnCE', 'Coefficient': 3.77, 't_ratio': 3.69, 'Std_Coefficient': .78, 'R_squared': .81},
    {'Year': 1974, 'N': 22, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'lnIE', 'Coefficient': -1.39, 't_ratio': -.98, 'Std_Coefficient': -.20, 'R_squared': .81},
    {'Year': 1974, 'N': 22, 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'P', 'Coefficient': 8.26, 't_ratio': 5.18, 'Std_Coefficient': .55, 'R_squared': .81},
])

def add_jacobson_confidence_intervals(coefficient_rows, model_name, predictor_count):
    """Approximate 95% standardized-coefficient CIs from Jacobson's rounded tables."""
    for coefficient in coefficient_rows:
        if coefficient['year'] >= 1998:
            continue
        table_row = next(
            row for row in csv_table_data
            if row['Year'] == coefficient['year']
            and row['Model'] == model_name
            and row['Variable'] == coefficient['variable']
        )
        degrees_freedom = table_row['N'] - predictor_count - 1
        critical_value = stats.t.ppf(0.975, degrees_freedom)
        std_coef = coefficient['std_coef']
        t_ratio = table_row['t_ratio']

        if std_coef == 0:
            rounding_bound = 0.005
            min_abs_t = max(abs(t_ratio) - 0.005, 0.005)
            margin = (
                critical_value * rounding_bound / min_abs_t
                + rounding_bound
            )
        else:
            margin = critical_value * abs(std_coef / t_ratio)

        coefficient['std_ci_lower'] = std_coef - margin
        coefficient['std_ci_upper'] = std_coef + margin


add_jacobson_confidence_intervals(
    model1_res, 'Model 1 (CV OLS - House)', predictor_count=4
)
add_jacobson_confidence_intervals(
    model2_res, 'Model 2 (IE OLS - House)', predictor_count=7
)
add_jacobson_confidence_intervals(
    model3_res, 'Model 3 (CV Semilog - Senate)', predictor_count=3
)

# --- MODERN DATA REGRESSION LOOP ---
for y in reg_years:
    # Model 1: CV OLS (HOUSE ONLY)
    model1_variables = ['CE', 'IE', 'P']
    if y not in REDISTRICTING_YEARS:
        model1_variables.append('CPS')
    sub = df_all[(df_all['year'] == y) & (df_all['chamber'] == 'H')].dropna(
        subset=['CV', *model1_variables]
    ).copy()
    if len(sub) > 20:
        m1 = smf.ols(
            f"CV ~ {' + '.join(model1_variables)}", data=sub
        ).fit()
        rmses_m1.append(np.sqrt(m1.mse_resid))
        
        m1_dict = m1.params.to_dict()
        m1_dict['year'] = y
        coefs_m1.append(m1_dict)

        csv_table_data.append({
            'Year': y, 'N': len(sub), 'Model': 'Model 1 (CV OLS - House)', 'Variable': 'Intercept (a)',
            'Coefficient': round(m1.params['Intercept'], 3),
            't_ratio': round(m1.tvalues['Intercept'], 2),
            'Std_Coefficient': np.nan, 'R_squared': round(m1.rsquared, 3)
        })
        
        for var in model1_variables:
            std_coef = m1.params[var] * (sub[var].std() / sub['CV'].std())
            model1_res.append({
                'year': y, 'variable': var, 'std_coef': std_coef, 
                'std_ci_lower': m1.conf_int().loc[var, 0] * (sub[var].std() / sub['CV'].std()), 
                'std_ci_upper': m1.conf_int().loc[var, 1] * (sub[var].std() / sub['CV'].std())
            })
            csv_table_data.append({
                'Year': y, 'N': len(sub), 'Model': 'Model 1 (CV OLS - House)', 'Variable': var,
                'Coefficient': round(m1.params[var], 3),
                't_ratio': round(m1.tvalues[var], 2),
                'Std_Coefficient': round(std_coef, 3), 'R_squared': round(m1.rsquared, 3)
            })

    # Model 2: IE OLS (HOUSE ONLY)
    model2_variables = ['CE', 'P', 'IP', 'YRS']
    if y not in REDISTRICTING_YEARS:
        model2_variables.insert(2, 'CPS')
    sub2 = df_all[(df_all['year'] == y) & (df_all['chamber'] == 'H')].dropna(
        subset=['IE', *model2_variables]
    ).copy()
    if len(sub2) > 20:
        m2 = smf.ols(
            f"IE ~ {' + '.join(model2_variables)}", data=sub2
        ).fit()
        csv_table_data.append({
            'Year': y, 'N': len(sub2), 'Model': 'Model 2 (IE OLS - House)', 'Variable': 'Intercept (a)',
            'Coefficient': round(m2.params['Intercept'], 3),
            't_ratio': round(m2.tvalues['Intercept'], 2),
            'Std_Coefficient': np.nan, 'R_squared': round(m2.rsquared, 3)
        })
        for var in model2_variables:
            std_c = m2.params[var] * (sub2[var].std() / sub2['IE'].std())
            model2_res.append({
                'year': y, 'variable': var, 'std_coef': std_c, 
                'std_ci_lower': m2.conf_int().loc[var, 0] * (sub2[var].std() / sub2['IE'].std()), 
                'std_ci_upper': m2.conf_int().loc[var, 1] * (sub2[var].std() / sub2['IE'].std())
            })
            csv_table_data.append({
                'Year': y, 'N': len(sub2), 'Model': 'Model 2 (IE OLS - House)', 'Variable': var,
                'Coefficient': round(m2.params[var], 3),
                't_ratio': round(m2.tvalues[var], 2),
                'Std_Coefficient': round(std_c, 3), 'R_squared': round(m2.rsquared, 3)
            })

    # Model 3: CV Semilog (SENATE ONLY: CV ~ lnCE + lnIE + P)
    sub3 = df_all[(df_all['year'] == y) & (df_all['chamber'] == 'S')].dropna(subset=['CV', 'lnCE', 'lnIE', 'P']).copy()
    if len(sub3) > 10:
        m3 = smf.ols("CV ~ lnCE + lnIE + P", data=sub3).fit()
        rmses_m3.append(np.sqrt(m3.mse_resid))
        
        m3_dict = m3.params.to_dict()
        m3_dict['year'] = y
        coefs_m3.append(m3_dict)

        csv_table_data.append({
            'Year': y, 'N': len(sub3), 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': 'Intercept (a)',
            'Coefficient': round(m3.params['Intercept'], 3),
            't_ratio': round(m3.tvalues['Intercept'], 2),
            'Std_Coefficient': np.nan, 'R_squared': round(m3.rsquared, 3)
        })
        for var in ['lnCE', 'lnIE', 'P']:
            std_c = m3.params[var] * (sub3[var].std() / sub3['CV'].std())
            model3_res.append({
                'year': y, 'variable': var, 'std_coef': std_c,
                'std_ci_lower': m3.conf_int().loc[var, 0] * (sub3[var].std() / sub3['CV'].std()),
                'std_ci_upper': m3.conf_int().loc[var, 1] * (sub3[var].std() / sub3['CV'].std())
            })
            csv_table_data.append({
                'Year': y, 'N': len(sub3), 'Model': 'Model 3 (CV Semilog - Senate)', 'Variable': var,
                'Coefficient': round(m3.params[var], 3),
                't_ratio': round(m3.tvalues[var], 2),
                'Std_Coefficient': round(std_c, 3), 'R_squared': round(m3.rsquared, 3)
            })

df_csv_output = pd.DataFrame(csv_table_data)
df_csv_output.to_csv(os.path.join(output_fig_dir, "regression_tables_formatted.csv"), index=False)

df_coefs_m1 = pd.DataFrame(coefs_m1)
df_coefs_m3 = pd.DataFrame(coefs_m3)
df_coefs_m1.to_csv(os.path.join(output_fig_dir, "ols_cv_coefficients.csv"), index=False)
df_coefs_m3.to_csv(os.path.join(output_fig_dir, "semilog_cv_coefficients_senate.csv"), index=False)

print("--> Saved all regression coefficient tables to CSVs.")

# =========================================================
# PLOTTING FUNCTIONS
# =========================================================
def plot_model_time_series(df_res, model_title, filename, vars_to_plot):
    if df_res.empty: return
    fig, axes = plt.subplots(len(vars_to_plot), 1, figsize=(10, 3 * len(vars_to_plot)), sharex=True)
    if len(vars_to_plot) == 1: axes = [axes]
        
    for ax, var in zip(axes, vars_to_plot):
        vdf = df_res[df_res['variable'] == var].sort_values(by='year')
        hist_mask = vdf['year'] <= 1974
        mod_mask = vdf['year'] >= 1998
        
        # Plot 1970s Jacobson Reference Data
        if hist_mask.any():
            reference_df = vdf.loc[hist_mask]
            ax.errorbar(
                reference_df['year'],
                reference_df['std_coef'],
                yerr=np.vstack((
                    reference_df['std_coef'] - reference_df['std_ci_lower'],
                    reference_df['std_ci_upper'] - reference_df['std_coef'],
                )),
                fmt='D',
                color='#ff7f0e',
                ecolor='#ff7f0e',
                capsize=3,
                linestyle='None',
                label="Jacobson ('72-'74)"
            )
            
        # Plot each FEC coefficient and its year-specific 95% confidence interval.
        if mod_mask.any():
            fec_df = vdf.loc[mod_mask]
            for is_redistricting, year_df in (
                (False, fec_df[~fec_df['year'].isin(REDISTRICTING_YEARS)]),
                (True, fec_df[fec_df['year'].isin(REDISTRICTING_YEARS)]),
            ):
                if year_df.empty:
                    continue
                ax.errorbar(
                    year_df['year'],
                    year_df['std_coef'],
                    yerr=np.vstack((
                        year_df['std_coef'] - year_df['std_ci_lower'],
                        year_df['std_ci_upper'] - year_df['std_coef'],
                    )),
                    fmt='o',
                    color='#1f77b4',
                    ecolor='#1f77b4',
                    capsize=3,
                    linestyle='None',
                    alpha=0.35 if is_redistricting else 1.0,
                    label=(
                        'Redistricting year (CPS omitted)'
                        if is_redistricting
                        else 'F.E.C. estimate (95% CI)'
                    ),
                )

        ax.axhline(0, color='red', linestyle='--', alpha=0.7)
        ax.set_title(f'Effect of {var} Over Time (Standardized)')
        ax.set_ylabel('Std. Coefficient (\u03B2)')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='lower right')
        ax.set_ylim(-1, 1)
        if (df_macro['year'] > 2024).any():
            ax.axvline(2024, color='black', linestyle='--', alpha=0.5)
            plt.text(2024.2, -1, '2026\nPartial\nData', fontsize=9, alpha=0.8)
        
    plt.xlabel('Election Year')
    fig.suptitle(model_title, fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(output_fig_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

plot_model_time_series(pd.DataFrame(model1_res), "House Challenger Vote Share (CV) OLS Standardized Coefficients", "model1_standardized.png", ['CE', 'IE', 'P', 'CPS'])
plot_model_time_series(pd.DataFrame(model2_res), "House Incumbent Expenditure (IE) OLS Standardized Coefficients", "model2_standardized.png", ['CE', 'P', 'CPS', 'IP', 'YRS'])
plot_model_time_series(pd.DataFrame(model3_res), "Senate Challenger Vote Share (CV) Semilog Standardized Coefficients", "model3_standardized_senate.png", ['lnCE', 'lnIE', 'P'])


def plot_macro_trends(df_macro, title_scope='Congressional', filename_prefix='macro_'):
    
    def plot_trend(ax_or_plt, x, y, color, label, marker='o', linestyle='-', alpha=1.0, linewidth=1.5):
        hist_mask = x <= 2024
        curr_mask = x > 2024
        
        ax_or_plt.plot(x, y, color=color, linestyle=linestyle, label=label, alpha=alpha, linewidth=linewidth)
        if hist_mask.any():
            ax_or_plt.plot(x[hist_mask], y[hist_mask], color=color, marker=marker, linestyle='None', alpha=alpha)
        if curr_mask.any():
            ax_or_plt.plot(x[curr_mask], y[curr_mask], color=color, marker=marker, markerfacecolor='white', markeredgewidth=1.5, linestyle='None', alpha=alpha)

    # Figure 1: Incumbents Up for Election by Party Stackplot
    plt.figure(figsize=(10, 6))
    plt.stackplot(df_macro['year'], df_macro['dem_incs_pct']*100, df_macro['rep_incs_pct']*100, df_macro['ind_incs_pct']*100, 
                  labels=['Democrat', 'Republican', 'Other'], colors=['#1f77b4', '#d62728', '#2ca02c'], alpha=0.8)
    
    if (df_macro['year'] > 2024).any():
        plt.axvline(2024, color='black', linestyle='--', alpha=0.5)
        plt.text(2024.2, 5, '2026\nPartial\nData', fontsize=9, alpha=0.8)
        plt.title(f'Percentage of {title_scope} Incumbents Up for Election by Party (1998-2026)', fontweight='bold')
    else:
        plt.title(f'Percentage of {title_scope} Incumbents Up for Election by Party (1998-2024)', fontweight='bold')

    plt.gca().yaxis.set_major_locator(plt.MultipleLocator(10))
    plt.ylabel('Percentage (%)')
    plt.ylim(0, 100)
    plt.xlabel('Election Year')
    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.savefig(os.path.join(output_fig_dir, f'{filename_prefix}incumbents_by_party.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 2: Incumbents vs Challengers Expenditure & Win %
    plt.figure(figsize=(11, 6))
    total_ici = df_macro['inc_exp'] + df_macro['chal_exp']
    inc_exp_pct = (df_macro['inc_exp'] / total_ici) * 100
    chal_exp_pct = (df_macro['chal_exp'] / total_ici) * 100

    # Expenditure Shares (Dashed Lines)
    plot_trend(plt, df_macro['year'], inc_exp_pct, 'purple', 'Incumbent Expenditure Share (%)', linestyle='--')
    plot_trend(plt, df_macro['year'], chal_exp_pct, 'orange', 'Challenger Expenditure Share (%)', linestyle='--')

    # Winner Percentages (Solid Lines)
    if 'inc_win_pct' in df_macro.columns and df_macro['inc_win_pct'].notna().any():
        plot_trend(plt, df_macro['year'], df_macro['inc_win_pct'], 'purple', 'Incumbent Win Rate (%)', linestyle='-')
        plot_trend(plt, df_macro['year'], df_macro['chal_win_pct'], 'orange', 'Challenger Win Rate (%)', linestyle='-')

    plt.title(f'Share of {title_scope} Campaign Expenditures and Win Rates: Incumbents vs Challengers', fontweight='bold')
    plt.ylabel('Percentage (%)')
    plt.ylim(0, 100)
    plt.xlabel('Election Year')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=True)
    plt.grid(True, linestyle=':', alpha=0.6)

    if (df_macro['year'] > 2024).any():
        plt.axvline(2024, color='black', linestyle='--', alpha=0.5)
        plt.text(2024.2, 5, '2026\nPartial\nData', fontsize=9, alpha=0.8)

    plt.savefig(os.path.join(output_fig_dir, f'{filename_prefix}expenditure_inc_vs_chal.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 3: Expenditures by Party and Win %
    plt.figure(figsize=(11, 6))
    total_party = df_macro['dem_exp'] + df_macro['rep_exp'] + df_macro['ind_exp']
    dem_exp_pct = (df_macro['dem_exp'] / total_party) * 100
    rep_exp_pct = (df_macro['rep_exp'] / total_party) * 100
    ind_exp_pct = (df_macro['ind_exp'] / total_party) * 100

    # Expenditure Shares (Dashed Lines)
    plot_trend(plt, df_macro['year'], dem_exp_pct, 'blue', 'Democrat Expenditure Share (%)', linestyle='--')
    plot_trend(plt, df_macro['year'], rep_exp_pct, 'red', 'Republican Expenditure Share (%)', linestyle='--')
    plot_trend(plt, df_macro['year'], ind_exp_pct, 'green', 'Other Expenditure Share (%)', linestyle='--')

    # Winner Percentages (Solid Lines)
    if 'dem_win_pct' in df_macro.columns and df_macro['dem_win_pct'].notna().any():
        plot_trend(plt, df_macro['year'], df_macro['dem_win_pct'], 'blue', 'Democrat Win Rate (%)', linestyle='-')
        plot_trend(plt, df_macro['year'], df_macro['rep_win_pct'], 'red', 'Republican Win Rate (%)', linestyle='-')
        plot_trend(plt, df_macro['year'], df_macro['ind_win_pct'], 'green', 'Other Win Rate (%)', linestyle='-')

    plt.title(f'Share of {title_scope} Campaign Expenditures and Win Rates by Party', fontweight='bold')
    plt.ylabel('Percentage (%)')
    plt.ylim(0, 100)
    plt.xlabel('Election Year')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=True)
    plt.grid(True, linestyle=':', alpha=0.6)

    if (df_macro['year'] > 2024).any():
        plt.axvline(2024, color='black', linestyle='--', alpha=0.5)
        plt.text(2024.2, 5, '2026\nPartial\nData', fontsize=9, alpha=0.8)

    plt.savefig(os.path.join(output_fig_dir, f'{filename_prefix}expenditure_by_party.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 4: Subplots for Spend Breakdown
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    parties = [('Democrats', 'dem_dir', 'dem_com', 'dem_ind', 'blue'),
               ('Republicans', 'rep_dir', 'rep_com', 'rep_ind', 'red'),
               ('Other', 'ind_dir', 'ind_com', 'ind_ind', 'green')]
    for ax, (title, dir_col, com_col, ind_col, color) in zip(axes, parties):
        tot = (df_macro[dir_col] + df_macro[com_col] + df_macro[ind_col]).replace(0, 1)
        plot_trend(ax, df_macro['year'], (df_macro[dir_col]/tot)*100, color, 'Direct Spending', marker='o', linestyle='-')
        plot_trend(ax, df_macro['year'], (df_macro[com_col]/tot)*100, color, 'Committee Transfers', marker='s', linestyle='--', alpha=0.7)
        plot_trend(ax, df_macro['year'], (df_macro[ind_col]/tot)*100, 'black', 'Independent Expenditures', marker='^', linestyle=':')
        ax.set_title(f'{title}: Spending Type Breakdown', fontweight='bold')
        ax.set_ylabel('% of Total Party Spend')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend()
        ax.set_ylim(0, 100)
        if (df_macro['year'] > 2024).any():
            ax.axvline(2024, color='black', linestyle='--', alpha=0.5)
            plt.text(2024.2, 5, '2026\nPartial\nData', fontsize=9, alpha=0.8)
    
    plt.xlabel('Election Year')
    plt.tight_layout()
    plt.savefig(os.path.join(output_fig_dir, f'{filename_prefix}spend_types_by_party.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 5: Absolute Expenditures by Party
    plt.figure(figsize=(10, 6))
    plot_trend(plt, df_macro['year'], df_macro['dem_exp'] / 1e6, 'blue', 'Democrats', linewidth=2.0)
    plot_trend(plt, df_macro['year'], df_macro['rep_exp'] / 1e6, 'red', 'Republicans', linewidth=2.0)
    plot_trend(plt, df_macro['year'], df_macro['ind_exp'] / 1e6, 'green', 'Other', linewidth=2.0)
    plt.title(f'Total {title_scope} Campaign Expenditures by Party', fontweight='bold')
    plt.ylabel('Total Expenditure (Millions of USD)')
    plt.xlabel('Election Year')
    ax = plt.gca()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "${:,.0f}M".format(x)))
    
    if (df_macro['year'] > 2024).any():
        plt.axvline(2024, color='black', linestyle='--', alpha=0.5)
        plt.text(2024.2, 300, '2026\nPartial\nData', fontsize=9, alpha=0.8)
        
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.savefig(os.path.join(output_fig_dir, f'{filename_prefix}total_expenditure_absolute_by_party.png'), dpi=300, bbox_inches='tight')
    plt.close()

# =========================================================
# ECOSYSTEM EXPENDITURE VISUALIZATIONS (Figures 2 & 3)
# =========================================================
def generate_ecosystem_expenditure_plots(df, year_label, output_dir):
    if df.empty:
        print(f"    [Warning] No data available to generate ecosystem plots for {year_label}.")
        return

    bar_width = 0.6
    df_filtered = df[df['ttl_receipts'] > 0].copy()

    # Figure 1: Top 20 Candidates
    top_20_filtered = df_filtered.nlargest(20, 'total_expenditure')
    plt.figure(figsize=(14, 8))
    indices_filtered = np.arange(len(top_20_filtered))

    bf1 = top_20_filtered['candidate_raised_spending']
    bf2 = bf1 + top_20_filtered['party_committee_spending_total']
    bf3 = bf2 + top_20_filtered['independent_support']

    plt.bar(indices_filtered, top_20_filtered['candidate_raised_spending'], bar_width, label='Candidate-Raised Direct Spending', color='skyblue')
    plt.bar(indices_filtered, top_20_filtered['party_committee_spending_total'], bar_width, bottom=bf1, label='Party/PAC Transfers & Coordinated Spending', color='lightgreen')
    plt.bar(indices_filtered, top_20_filtered['independent_support'], bar_width, bottom=bf2, label='Independent Support Spending', color='sandybrown')
    plt.bar(indices_filtered, top_20_filtered['independent_opposition_benefit'], bar_width, bottom=bf3, label='Independent Attack Spending (Benefiting)', color='salmon')

    plt.xticks(indices_filtered, top_20_filtered['cand_label'], rotation=45, ha='right', fontsize=9)
    plt.ylabel('Total Expenditure ($)')
    ax = plt.gca()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${x/1e6:,.1f}M"))
    plt.title(f'Top 20 Midterm Candidates by Ecosystem Expenditure ({year_label})', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right')
    plt.grid(True, axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'top_20_candidates_expenditure_{year_label}.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 2: Party Totals
    def categorize_party(pty):
        if pd.isna(pty): return 'Other'
        pty = str(pty).upper().strip()
        if pty in ['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL']: return 'Democratic'
        elif pty in ['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP']: return 'Republican'
        return 'Other'

    df_filtered['party_group'] = df_filtered['cand_pty_aff'].apply(categorize_party)
    party_breakdown = df_filtered.groupby('party_group')[['candidate_raised_spending', 'party_committee_spending_total', 'total_indirect_spending']].sum().reindex(['Democratic', 'Republican', 'Other']).fillna(0)

    plt.figure(figsize=(10, 6))
    p_indices = np.arange(len(party_breakdown.index))
    bp1 = party_breakdown['candidate_raised_spending']
    bp2 = bp1 + party_breakdown['party_committee_spending_total']

    plt.bar(p_indices, party_breakdown['candidate_raised_spending'], width=0.5, label='Candidate-Raised Direct Spending', color='skyblue')
    plt.bar(p_indices, party_breakdown['party_committee_spending_total'], width=0.5, bottom=bp1, label='Party/PAC Transfers & Coordinated Spending', color='sandybrown')
    plt.bar(p_indices, party_breakdown['total_indirect_spending'], width=0.5, bottom=bp2, label='Indirect Outside Spending', color='salmon')

    plt.xticks(p_indices, party_breakdown.index, fontsize=11, fontweight='bold')
    plt.ylabel('Total Expenditure ($)', fontsize=11)
    ax = plt.gca()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"${x/1e9:,.2f}B" if x >= 1e9 else f"${x/1e6:,.0f}M"))
    plt.title(f'Midterm Party Total Expenditures Itemized by Source ({year_label})', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right')
    plt.grid(True, axis='y', linestyle=':', alpha=0.6)

    totals = party_breakdown.sum(axis=1)
    for i, total in enumerate(totals):
        plt.text(p_indices[i], total + (max(totals) * 0.02), f"${total/1e9:,.2f}B" if total >= 1e9 else f"${total/1e6:,.1f}M", ha='center', va='bottom', fontweight='bold', fontsize=10)

    plt.ylim(0, max(totals) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'party_total_expenditures_itemized_{year_label}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"--> Saved ecosystem figures for {year_label}")


def generate_2026_spending_timeline_plots(candidate_summary, output_dir):
    """Plot cumulative report snapshots and dated independent expenditures."""
    candidate_required = {
        'cand_id',
        'cand_pty_aff',
        'cvg_end_dt',
        'candidate_raised_spending',
        'party_committee_spending_total',
    }
    missing_candidate = candidate_required.difference(candidate_summary.columns)
    if missing_candidate:
        raise ValueError(
            "2026 candidate summary is missing timeline fields: "
            + ", ".join(sorted(missing_candidate))
        )

    party_map = {
        'DEM': 'Democrats',
        'DEMOCRATIC': 'Democrats',
        'DEMOCRATIC PARTY': 'Democrats',
        'DFL': 'Democrats',
        'REP': 'Republicans',
        'REPUBLICAN': 'Republicans',
        'REPUBLICAN PARTY': 'Republicans',
        'GOP': 'Republicans',
    }
    party_summaries = candidate_summary.copy()
    party_summaries['party_group'] = (
        party_summaries['cand_pty_aff'].astype(str).str.strip().str.upper()
        .map(party_map)
    )
    party_summaries['report_end_date'] = pd.to_datetime(
        party_summaries['cvg_end_dt'], format='%m/%d/%Y', errors='coerce'
    )
    party_summaries = party_summaries.dropna(
        subset=['party_group', 'report_end_date']
    ).copy()
    party_summaries = (
        party_summaries.sort_values('report_end_date')
        .drop_duplicates('cand_id', keep='last')
    )
    party_summaries['report_month'] = (
        party_summaries['report_end_date'].dt.to_period('M')
    )

    ie_path = (
        BASE_DIR / 'independent_expenditures'
        / 'independent_expenditure_2026.csv'
    )
    if not ie_path.exists():
        raise FileNotFoundError(
            f"Cannot create dated indirect-spending series; missing {ie_path}"
        )
    ie_data = pd.read_csv(ie_path, low_memory=False)
    required_ie_fields = {
        'spe_id', 'cand_id', 'cand_pty_aff', 'can_office', 'can_office_state',
        'exp_amo', 'sup_opp', 'dissem_dt',
    }
    missing_ie = required_ie_fields.difference(ie_data.columns)
    if missing_ie:
        raise ValueError(
            "2026 independent expenditure file is missing timeline fields: "
            + ", ".join(sorted(missing_ie))
        )
    ie_data = ie_data.drop_duplicates(
        subset=['spe_id', 'cand_id', 'dissem_dt', 'exp_amo'],
        keep='last',
    )
    ie_data['dissem_date'] = pd.to_datetime(
        ie_data['dissem_dt'], format='%d-%b-%y', errors='coerce'
    )
    ie_data['exp_amo'] = pd.to_numeric(ie_data['exp_amo'], errors='coerce')
    ie_data['target_party'] = (
        ie_data['cand_pty_aff'].astype(str).str.strip().str.upper()
        .map(party_map)
    )
    ie_data['support_opposition'] = (
        ie_data['sup_opp'].astype(str).str.strip().str.upper()
    )
    ie_data['party_group'] = ie_data['target_party']
    opposition = ie_data['support_opposition'] == 'O'
    ie_data.loc[opposition, 'party_group'] = (
        ie_data.loc[opposition, 'target_party'].map({
            'Democrats': 'Republicans',
            'Republicans': 'Democrats',
        })
    )
    ie_data = ie_data[
        ie_data['can_office'].isin(['H', 'S'])
        & ~ie_data['can_office_state'].isin(NON_VOTING_DELEGATE_MEMBERS)
        & ie_data['support_opposition'].isin(['S', 'O'])
    ].dropna(subset=['party_group', 'dissem_date', 'exp_amo']).copy()
    ie_data['report_month'] = ie_data['dissem_date'].dt.to_period('M')

    latest_date = max(
        party_summaries['report_end_date'].max(),
        ie_data['dissem_date'].max(),
    )
    months = pd.period_range('2025-01', latest_date.to_period('M'), freq='M')
    month_dates = months.to_timestamp(how='end').normalize()

    def cumulative_monthly_values(data, value_column, party):
        monthly = (
            data.loc[data['party_group'] == party]
            .groupby('report_month')[value_column]
            .sum()
        )
        return monthly.reindex(months, fill_value=0).cumsum().to_numpy()

    series = []
    current_date = pd.Timestamp.now().normalize()
    for party in ['Democrats', 'Republicans']:
        direct = cumulative_monthly_values(
            party_summaries, 'candidate_raised_spending', party,
        )
        committee = cumulative_monthly_values(
            party_summaries, 'party_committee_spending_total', party,
        )
        indirect = cumulative_monthly_values(
            ie_data, 'exp_amo', party,
        )
        for index, date in enumerate(month_dates):
            if date <= current_date:
                series.append({
                    'date': date,
                    'party': party,
                    'direct': direct[index],
                    'pac_party_committee': committee[index],
                    'indirect': indirect[index],
                    'total': direct[index] + committee[index] + indirect[index],
                })
    timeline = pd.DataFrame(series)
    timeline.to_csv(
        os.path.join(output_dir, '2026_spending_time_series.csv'), index=False
    )

    def format_millions(value, _position):
        return f"${value / 1e6:,.0f}M"

    def style_spending_axis(ax):
        ax.yaxis.set_major_formatter(plt.FuncFormatter(format_millions))
        ax.set_ylabel('Cumulative reported spending (USD)')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend()

    fig, ax = plt.subplots(figsize=(11, 6))
    for party, color in [('Democrats', '#1f77b4'), ('Republicans', '#d62728')]:
        party_data = timeline[timeline['party'] == party]
        ax.plot(
            party_data['date'], party_data['total'],
            color=color, linewidth=2, marker='o', markersize=3, label=party,
        )
    ax.set_title('2026 Midterm Spending by Party', fontweight='bold')
    ax.set_xlabel('Month')
    style_spending_axis(ax)
    fig.text(
        0.5, 0.01,
        'Direct and PAC/party totals are latest cumulative candidate-summary '
        'snapshots grouped by report coverage-end month (PAC/party values are '
        'reported support, not itemized expenditures); indirect spending is '
        'cumulative by FEC dissemination date.',
        ha='center', fontsize=8, wrap=True,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(
        os.path.join(output_dir, '2026_party_spending_over_time.png'),
        dpi=300, bbox_inches='tight',
    )
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    spending_types = [
        ('direct', 'Direct (candidate-raised)', '#1f77b4'),
        ('pac_party_committee', 'PAC/party committee support', '#ff7f0e'),
        ('indirect', 'Indirect (independent expenditures)', '#2ca02c'),
    ]
    for ax, party in zip(axes, ['Democrats', 'Republicans']):
        party_data = timeline[timeline['party'] == party]
        for column, label, color in spending_types:
            ax.plot(
                party_data['date'], party_data[column],
                color=color, linewidth=1.8, marker='o', markersize=3,
                label=label,
            )
        ax.set_title(party)
        style_spending_axis(ax)
    axes[-1].set_xlabel('Month')
    fig.suptitle(
        '2026 Midterm Spending by Type and Party',
        fontsize=14, fontweight='bold',
    )
    fig.text(
        0.5, 0.01,
        'Direct and PAC/party totals are latest cumulative candidate-summary '
        'snapshots grouped by report coverage-end month (PAC/party values are '
        'reported support, not itemized expenditures); indirect spending is '
        'cumulative by FEC dissemination date.',
        ha='center', fontsize=8, wrap=True,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(
        os.path.join(output_dir, '2026_spending_types_by_party_over_time.png'),
        dpi=300, bbox_inches='tight',
    )
    plt.close(fig)
    print("--> Saved 2026 spending timeline figures and CSV.")


# =========================================================
# RUN DYNAMIC 2026 PREDICTIONS 
# =========================================================
print("\n" + "=" * 75)
print(" RUNNING 2026 HOUSE & SENATE ELECTION PREDICTIONS ")
print("=" * 75)

fec_2026 = load_year_fec_data(2026, BASE_DIR, general_only=GENERAL_ELECTION_ONLY)

if fec_2026.empty:
    print("    [Warning] No 2026 FEC general election data found. Cannot generate predictions.")
    # Plot historical macros anyway
    plot_macro_trends(df_macro)
for chamber in ['House', 'Senate']:
    plot_macro_trends(
        df_macro_chamber[df_macro_chamber['chamber'] == chamber],
        title_scope=chamber,
        filename_prefix=f'macro_{chamber.lower()}_',
    )
else:
    # 1. Update and plot macro trends incorporating 2026 data
    macro_2026 = compute_macro_stats(fec_2026, 2026)
    if macro_2026:
        df_macro_full = pd.concat([df_macro, pd.DataFrame([macro_2026])], ignore_index=True)
    else:
        df_macro_full = df_macro.copy()
        
    plot_macro_trends(df_macro_full)

    macro_chamber_2026 = []
    for chamber, office_type in [('House', 'House'), ('Senate', 'Senate')]:
        chamber_stats = compute_macro_stats(
            fec_2026[fec_2026['office_type'] == office_type], 2026
        )
        if chamber_stats:
            chamber_stats['chamber'] = chamber
            macro_chamber_2026.append(chamber_stats)
    df_macro_chamber_full = pd.concat(
        [df_macro_chamber, pd.DataFrame(macro_chamber_2026)],
        ignore_index=True,
    )
    for chamber in ['House', 'Senate']:
        plot_macro_trends(
            df_macro_chamber_full[
                df_macro_chamber_full['chamber'] == chamber
            ],
            title_scope=chamber,
            filename_prefix=f'macro_{chamber.lower()}_',
        )
    
    # 2. Render ecosystem figures
    generate_ecosystem_expenditure_plots(fec_2026, "2026", output_fig_dir)
    generate_2026_spending_timeline_plots(fec_2026, output_fig_dir)
    
    # ---------------------------------------------------------
    # 3. HOUSE 2026 PREDICTIONS (PARTY-SPECIFIC MATCHUPS)
    # ---------------------------------------------------------
    # --- BUILD CPS BASELINE FROM 2024 ---
    df_hist_house = load_historical_file(hist_house_path)
    if 'stage' in df_hist_house.columns:
        df_hist_house = df_hist_house[df_hist_house['stage'].astype(str).str.upper() == 'GEN'].copy()
    district_col = 'district' if 'district' in df_hist_house.columns else ('dist' if 'dist' in df_hist_house.columns else df_hist_house.columns[7])
    df_hist_house['clean_district'] = pd.to_numeric(df_hist_house[district_col], errors='coerce').fillna(0).astype(int)
    df_hist_house['race_id'] = "H_" + df_hist_house['state_po'].astype(str).str.upper() + "_" + df_hist_house['clean_district'].astype(str)

    hist_2024_house = df_hist_house[df_hist_house['year'] == 2024].copy()
    prev_house_shares_26 = {}
    if not hist_2024_house.empty:
        prev_dem_rep = hist_2024_house[hist_2024_house['party'].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'REPUBLICAN', 'DEM', 'REP'])].copy()
        for r_id, r_grp in prev_dem_rep.groupby('race_id'):
            tot_v = r_grp['candidatevotes'].sum()
            if tot_v > 0:
                dem_v = r_grp[r_grp['party'].astype(str).str.upper().isin(['DEMOCRAT', 'DEMOCRATIC', 'DEM'])]['candidatevotes'].sum()
                rep_v = r_grp[r_grp['party'].astype(str).str.upper().isin(['REPUBLICAN', 'REP'])]['candidatevotes'].sum()
                prev_house_shares_26[r_id] = {'DEM': (dem_v / tot_v) * 100, 'REP': (rep_v / tot_v) * 100}

    # --- MATCH UP HOUSE CANDIDATES ---
    pred_house_data = []
    for race_id, group in fec_2026.groupby('race_id'):
        if not race_id.startswith('H_'): continue
        
        notes = []
        dems = group[group['cand_pty_aff'].astype(str).str.upper().isin(['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL'])].sort_values(by='total_expenditure', ascending=False)
        reps = group[group['cand_pty_aff'].astype(str).str.upper().isin(['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'])].sort_values(by='total_expenditure', ascending=False)
        others = group[~group['cand_pty_aff'].astype(str).str.upper().isin(['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL', 'REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'])].sort_values(by='total_expenditure', ascending=False)
        
        top_dem = dems.iloc[0] if not dems.empty else None
        top_rep = reps.iloc[0] if not reps.empty else None
        
        # 1. Ensure opposing parties face each other
        if top_dem is not None and top_rep is not None:
            cand_a, cand_b = top_dem, top_rep
        elif top_dem is not None:
            cand_a, cand_b = top_dem, (others.iloc[0] if not others.empty else None)
            if cand_b is not None: notes.append("Third-Party / Independent Challenger Matchup")
        elif top_rep is not None:
            cand_a, cand_b = top_rep, (others.iloc[0] if not others.empty else None)
            if cand_b is not None: notes.append("Third-Party / Independent Challenger Matchup")
        else:
            continue
            
        if cand_b is None:
            continue # Uncontested
            
        # 2. Determine baseline 'inc' and challenger 'chal'
        if str(cand_a['cand_ici']).strip().upper() == 'I':
            inc, chal = cand_a, cand_b
        elif str(cand_b['cand_ici']).strip().upper() == 'I':
            inc, chal = cand_b, cand_a
        else:
            if cand_a['total_expenditure'] >= cand_b['total_expenditure']:
                inc, chal = cand_a, cand_b
            else:
                inc, chal = cand_b, cand_a
            notes.append("Open Seat Matchup")
            
        # 3. Detect Primary Defeats
        formal_incs = group[group['cand_ici'].astype(str).str.upper() == 'I']
        if not formal_incs.empty:
            actual_inc = formal_incs.sort_values(by='total_expenditure', ascending=False).iloc[0]
            if actual_inc['cand_id'] != inc['cand_id'] and actual_inc['cand_id'] != chal['cand_id']:
                notes.append("Formal Incumbent Outspent/Defeated in Primary")

        # Explicit party coding & P variable
        chal_pty_str = str(chal['cand_pty_aff']).upper()
        inc_pty_str = str(inc['cand_pty_aff']).upper()
        
        chal_party_code = 'DEM' if chal_pty_str in ['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL'] else ('REP' if chal_pty_str in ['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'] else 'IND/OTH')
        inc_party_code = 'DEM' if inc_pty_str in ['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL'] else ('REP' if inc_pty_str in ['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'] else 'IND/OTH')
        
        if chal_party_code == 'DEM': P = 1.0
        elif chal_party_code == 'REP': P = 0.0
        else: P = 0.5  
        
        CPS_val = prev_house_shares_26.get(race_id, {}).get(chal_party_code, np.nan)
        if pd.isna(CPS_val):
            CPS = 50.0
            if "Third-Party" not in " ".join(notes): notes.append("No historical CPS data available for district (CPS defaulted to 50.0)")
        else:
            CPS = CPS_val
            
        CE = max(chal['total_expenditure'] / 1000.0, 0.001)
        IE = max(inc['total_expenditure'] / 1000.0, 0.001)
        
        parts = race_id.split('_')
        pred_house_data.append({
            'state': parts[1], 'district': parts[2],
            'inc_name': inc['cand_name'], 'chal_name': chal['cand_name'],
            'inc_party_code': inc_party_code, 'chal_party_code': chal_party_code,
            'CE': CE, 'IE': IE, 'P': P, 'CPS': CPS,
            'notes': " | ".join(notes) if notes else "Valid match-up"
        })
            
    df_pred_house = pd.DataFrame(pred_house_data)

    # ---------------------------------------------------------
    # 4. SENATE 2026 PREDICTIONS (PARTY-SPECIFIC MATCHUPS)
    # ---------------------------------------------------------
    pred_senate_data = []
    for race_id, group in fec_2026.groupby('race_id'):
        if not race_id.startswith('S_'): continue
        
        notes = []
        dems = group[group['cand_pty_aff'].astype(str).str.upper().isin(['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL'])].sort_values(by='total_expenditure', ascending=False)
        reps = group[group['cand_pty_aff'].astype(str).str.upper().isin(['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'])].sort_values(by='total_expenditure', ascending=False)
        others = group[~group['cand_pty_aff'].astype(str).str.upper().isin(['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL', 'REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'])].sort_values(by='total_expenditure', ascending=False)
        
        top_dem = dems.iloc[0] if not dems.empty else None
        top_rep = reps.iloc[0] if not reps.empty else None
        
        if top_dem is not None and top_rep is not None:
            cand_a, cand_b = top_dem, top_rep
        elif top_dem is not None:
            cand_a, cand_b = top_dem, (others.iloc[0] if not others.empty else None)
            if cand_b is not None: notes.append("Third-Party / Independent Challenger Matchup")
        elif top_rep is not None:
            cand_a, cand_b = top_rep, (others.iloc[0] if not others.empty else None)
            if cand_b is not None: notes.append("Third-Party / Independent Challenger Matchup")
        else:
            continue
            
        if cand_b is None:
            continue
            
        if str(cand_a['cand_ici']).strip().upper() == 'I':
            inc, chal = cand_a, cand_b
        elif str(cand_b['cand_ici']).strip().upper() == 'I':
            inc, chal = cand_b, cand_a
        else:
            if cand_a['total_expenditure'] >= cand_b['total_expenditure']:
                inc, chal = cand_a, cand_b
            else:
                inc, chal = cand_b, cand_a
            notes.append("Open Seat Matchup")
            
        formal_incs = group[group['cand_ici'].astype(str).str.upper() == 'I']
        if not formal_incs.empty:
            actual_inc = formal_incs.sort_values(by='total_expenditure', ascending=False).iloc[0]
            if actual_inc['cand_id'] != inc['cand_id'] and actual_inc['cand_id'] != chal['cand_id']:
                notes.append("Formal Incumbent Outspent/Defeated in Primary")

        chal_pty_str = str(chal['cand_pty_aff']).upper()
        inc_pty_str = str(inc['cand_pty_aff']).upper()
        
        chal_party_code = 'DEM' if chal_pty_str in ['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL'] else ('REP' if chal_pty_str in ['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'] else 'IND/OTH')
        inc_party_code = 'DEM' if inc_pty_str in ['DEM', 'DEMOCRATIC', 'DEMOCRATIC PARTY', 'DFL'] else ('REP' if inc_pty_str in ['REP', 'REPUBLICAN', 'REPUBLICAN PARTY', 'GOP'] else 'IND/OTH')
        
        if chal_party_code == 'DEM': P = 1.0
        elif chal_party_code == 'REP': P = 0.0
        else: P = 0.5
            
        state = race_id.split('_')[1]
        CE = max(chal['total_expenditure'] / 1000.0, 0.001)
        IE = max(inc['total_expenditure'] / 1000.0, 0.001)
        
        pred_senate_data.append({
            'state': state, 'inc_name': inc['cand_name'], 'chal_name': chal['cand_name'],
            'inc_party_code': inc_party_code, 'chal_party_code': chal_party_code,
            'P': P,
            'lnCE': np.log(CE * 1000.0), 
            'lnIE': np.log(IE * 1000.0),
            'notes': " | ".join(notes) if notes else "Valid match-up"
        })
            
    df_pred_senate = pd.DataFrame(pred_senate_data)

    # ---------------------------------------------------------
    # 5. COMPUTE PREDICTIONS AND EXPORT
    # ---------------------------------------------------------
    def build_pred_output(df, cv_series, rmse, model_name, is_senate=False):
            cols = ['state'] if is_senate else ['state', 'district']
            out = df[cols].copy()
            chal_win = cv_series > 50
            
            out['Party'] = np.where(chal_win, df['chal_party_code'], df['inc_party_code'])
            out['predicted_winner'] = np.where(chal_win, df['chal_name'], df['inc_name'])
            out['predicted_winner_vote_share'] = np.where(chal_win, cv_series, 100 - cv_series).round(2)
            out['confidence'] = stats.norm.cdf(abs(cv_series - 50) / rmse).round(4)
            out['model_type'] = model_name
            out['Incumbent (Y/N)'] = np.where(chal_win, 'N', 'Y')
            out['NOTES'] = df['notes']
            return out

    
    c24_m1 = df_coefs_m1[df_coefs_m1['year'] == 2024].iloc[0] if not df_coefs_m1.empty else None
    c24_m3 = df_coefs_m3[df_coefs_m3['year'] == 2024].iloc[0] if not df_coefs_m3.empty else None
    rmse_m1 = rmses_m1[-1] if rmses_m1 else 1.0
    rmse_m3 = rmses_m3[-1] if rmses_m3 else 1.0

    cMean_m1 = (
        df_coefs_m1.loc[df_coefs_m1['CPS'].notna()]
        .drop('year', axis=1, errors='ignore')
        .mean()
        if not df_coefs_m1.empty
        else None
    )
    cMean_m3 = df_coefs_m3.drop('year', axis=1, errors='ignore').mean() if not df_coefs_m3.empty else None
    rmse_mean_m1 = np.mean(rmses_m1) if rmses_m1 else 1.0
    rmse_mean_m3 = np.mean(rmses_m3) if rmses_m3 else 1.0

    # House Export (Using M1 Only)
    if not df_pred_house.empty and c24_m1 is not None:
        cv_h_m1_24 = c24_m1['Intercept'] + c24_m1['CE']*df_pred_house['CE'] + c24_m1['IE']*df_pred_house['IE'] + c24_m1['P']*df_pred_house['P'] + c24_m1['CPS']*df_pred_house['CPS']
        cv_h_m1_mean = cMean_m1['Intercept'] + cMean_m1['CE']*df_pred_house['CE'] + cMean_m1['IE']*df_pred_house['IE'] + cMean_m1['P']*df_pred_house['P'] + cMean_m1['CPS']*df_pred_house['CPS']

        build_pred_output(df_pred_house, cv_h_m1_24, rmse_m1, "House_OLS_2024_Coefs").to_csv(os.path.join(output_fig_dir, 'predictions_2026_house_ols_recent.csv'), index=False)
        build_pred_output(df_pred_house, cv_h_m1_mean, rmse_mean_m1, "House_OLS_Mean_Coefs").to_csv(os.path.join(output_fig_dir, 'predictions_2026_house_ols_historic_mean.csv'), index=False)
        print("--> 2026 House predictions exported (using Model 1).")

    # Senate Export (Using Model 3 with P)
    if not df_pred_senate.empty and c24_m3 is not None:
        cv_s_m3_24 = c24_m3['Intercept'] + c24_m3['lnCE']*df_pred_senate['lnCE'] + c24_m3['lnIE']*df_pred_senate['lnIE'] + c24_m3['P']*df_pred_senate['P']
        cv_s_m3_mean = cMean_m3['Intercept'] + cMean_m3['lnCE']*df_pred_senate['lnCE'] + cMean_m3['lnIE']*df_pred_senate['lnIE'] + cMean_m3['P']*df_pred_senate['P']

        build_pred_output(df_pred_senate, cv_s_m3_24, rmse_m3, "Senate_Semilog_2024_Coefs", is_senate=True).to_csv(os.path.join(output_fig_dir, 'predictions_2026_senate_semilog_recent.csv'), index=False)
        build_pred_output(df_pred_senate, cv_s_m3_mean, rmse_mean_m3, "Senate_Semilog_Mean_Coefs", is_senate=True).to_csv(os.path.join(output_fig_dir, 'predictions_2026_senate_semilog_historic_mean.csv'), index=False)
        print("--> 2026 Senate predictions exported (using Model 3).")

    # =========================================================
    # CALCULATE & PRINT PREDICTED NET SEAT CHANGES
    # =========================================================
    print("\n" + "=" * 75)
    print("             PREDICTED 2026 MIDTERM NET SEAT CHANGES             ")
    print("=" * 75)

    def evaluate_forecast(df_pred, cv_series):
        chal_win = cv_series > 50
        chal_party = df_pred['chal_party_code']
        inc_party  = df_pred['inc_party_code']
        winner_party = np.where(chal_win, chal_party, inc_party)
        
        init_dem = (inc_party == 'DEM').sum()
        init_rep = (inc_party == 'REP').sum()
        init_ind = (inc_party == 'IND/OTH').sum()

        pred_dem = (winner_party == 'DEM').sum()
        pred_rep = (winner_party == 'REP').sum()
        pred_ind = (winner_party == 'IND/OTH').sum()

        return init_dem, init_rep, init_ind, pred_dem, pred_rep, pred_ind, (pred_dem - init_dem), (pred_rep - init_rep), (pred_ind - init_ind)

    def print_chamber_forecasts(df_pred, cv_recent, cv_mean, chamber_name):
        if df_pred.empty:
            print(f"No prediction data available for {chamber_name}.")
            return

        i_dem, i_rep, i_ind, p_dem_rec, p_rep_rec, p_ind_rec, net_dem_rec, net_rep_rec, net_ind_rec = evaluate_forecast(df_pred, cv_recent)
        _, _, _, p_dem_avg, p_rep_avg, p_ind_avg, net_dem_avg, net_rep_avg, net_ind_avg = evaluate_forecast(df_pred, cv_mean)

        print(f"\n--- {chamber_name.upper()} FORECAST SUMMARY ---")
        print(f"Total Races Evaluated: {len(df_pred)}")
        print(f"Baseline Seats      -> Dem: {i_dem:<3} | Rep: {i_rep:<3} | Ind/Other: {i_ind:<3}")
        print("-" * 65)
        print("[1] 2024 RECENT COEFFICIENTS MODEL:")
        print(f"    Predicted Seats -> Dem: {p_dem_rec:<3} | Rep: {p_rep_rec:<3} | Ind/Other: {p_ind_rec:<3}")
        print(f"    Net Seat Changes: DEM {net_dem_rec:+d} | REP {net_rep_rec:+d} | IND/OTH {net_ind_rec:+d}")
            
        print("-" * 65)
        print("[2] HISTORIC MEAN COEFFICIENTS MODEL:")
        print(f"    Predicted Seats -> Dem: {p_dem_avg:<3} | Rep: {p_rep_avg:<3} | Ind/Other: {p_ind_avg:<3}")
        print(f"    Net Seat Changes: DEM {net_dem_avg:+d} | REP {net_rep_avg:+d} | IND/OTH {net_ind_avg:+d}")

    if not df_pred_house.empty and c24_m1 is not None:
        print_chamber_forecasts(df_pred_house, cv_h_m1_24, cv_h_m1_mean, "U.S. House of Representatives (OLS)")

    if not df_pred_senate.empty and c24_m3 is not None:
        print_chamber_forecasts(df_pred_senate, cv_s_m3_24, cv_s_m3_mean, "U.S. Senate (Semilog)")

print("=" * 75)
print("                           COMPLETE                                    ")
print("=" * 75)
