import streamlit as st
import pandas as pd
import numpy as np

# --- 1. DATA MANAGEMENT SUBSYSTEM (DBMS) ---
@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)

# --- 2. MODEL BASE MANAGEMENT SUBSYSTEM (MBMS - AHP & TOPSIS) ---
def calculate_ahp(pairwise_matrix):
    n = pairwise_matrix.shape[0]
    # Sütun toplamları ile normalizasyon ve öncelik vektörü (ağırlıklar)
    col_sums = pairwise_matrix.sum(axis=0)
    norm_matrix = pairwise_matrix / col_sums
    weights = norm_matrix.mean(axis=1)
    
    # Tutarlılık Analizi (Lambda Max, CI ve CR)
    weighted_sum = pairwise_matrix @ weights
    lambda_max = (weighted_sum / weights).mean()
    ci = (lambda_max - n) / (n - 1)
    ri_dict = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12}
    ri = ri_dict.get(n, 0.90)
    cr = ci / ri if ri != 0 else 0.0
    
    return weights, lambda_max, ci, cr

def run_topsis(df, criteria_cols, weights, impacts):
    matrix = df[criteria_cols].values.astype(float)
    norm_matrix = matrix / np.sqrt((matrix ** 2).sum(axis=0))
    weighted_matrix = norm_matrix * weights
    
    ideal_best = np.zeros(len(criteria_cols))
    ideal_worst = np.zeros(len(criteria_cols))
    
    for i, impact in enumerate(impacts):
        if impact == '+':
            ideal_best[i] = weighted_matrix[:, i].max()
            ideal_worst[i] = weighted_matrix[:, i].min()
        else:
            ideal_best[i] = weighted_matrix[:, i].min()
            ideal_worst[i] = weighted_matrix[:, i].max()
            
    dist_best = np.sqrt(((weighted_matrix - ideal_best) ** 2).sum(axis=1))
    dist_worst = np.sqrt(((weighted_matrix - ideal_worst) ** 2).sum(axis=1))
    closeness_score = dist_worst / (dist_best + dist_worst)
    
    result_df = df.copy()
    result_df['TOPSIS_Score'] = np.round(closeness_score, 4)
    result_df['Rank'] = result_df['TOPSIS_Score'].rank(ascending=False).astype(int)
    return result_df.sort_values(by='Rank')

# --- 3. USER INTERFACE / DIALOG SUBSYSTEM (UIMS) ---
st.set_page_config(page_title="HR Recruitment DSS", layout="wide")
st.title("Software Developer Recruitment Decision Support System")
st.markdown("**Group 5 | MIS 302 Term Project** — Integrated AHP-TOPSIS & What-If Analysis")

# Veri Yükleme
uploaded_file = st.sidebar.file_uploader("1. Upload Candidate Dataset (CSV)", type=["csv"])
if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    df = load_data("candidates.csv")

criteria = ['Technical_Test_Score', 'Coding_Proficiency', 'Communication_Skills', 'Salary_Expectation_TL']
criteria_labels = ['Technical Test', 'Coding Proficiency', 'Communication', 'Salary Expectation']
impacts = ['+', '+', '+', '-']

# Karar Modu Seçimi (AHP veya What-If)
st.sidebar.markdown("---")
mode = st.sidebar.radio(
    "2. Select Weighting Method (MBMS):",
    ["AHP Pairwise Comparison", "What-If Sensitivity Analysis (Sliders)"]
)

valid_model = True

if mode == "AHP Pairwise Comparison":
    st.sidebar.subheader("AHP Pairwise Matrix (Saaty 1-9 Scale)")
    st.sidebar.caption("Compare row criterion importance over column criterion:")
    
    saaty_options = [1/9, 1/7, 1/5, 1/3, 1.0, 3.0, 5.0, 7.0, 9.0]
    saaty_labels = {
        1/9: "1/9 (Extremely Less)", 1/7: "1/7 (Very Strongly Less)", 1/5: "1/5 (Strongly Less)",
        1/3: "1/3 (Moderately Less)", 1.0: "1 (Equal)", 3.0: "3 (Moderately More)",
        5.0: "5 (Strongly More)", 7.0: "7 (Very Strongly More)", 9.0: "9 (Extremely More)"
    }
    
    c_tech_code = st.sidebar.selectbox("Technical Test vs. Coding", saaty_options, index=4, format_func=lambda x: saaty_labels[x])
    c_tech_comm = st.sidebar.selectbox("Technical Test vs. Communication", saaty_options, index=5, format_func=lambda x: saaty_labels[x])
    c_tech_sal  = st.sidebar.selectbox("Technical Test vs. Salary", saaty_options, index=5, format_func=lambda x: saaty_labels[x])
    c_code_comm = st.sidebar.selectbox("Coding vs. Communication", saaty_options, index=5, format_func=lambda x: saaty_labels[x])
    c_code_sal  = st.sidebar.selectbox("Coding vs. Salary", saaty_options, index=4, format_func=lambda x: saaty_labels[x])
    c_comm_sal  = st.sidebar.selectbox("Communication vs. Salary", saaty_options, index=3, format_func=lambda x: saaty_labels[x])
    
    pairwise_matrix = np.array([
        [1.0,           c_tech_code,   c_tech_comm,   c_tech_sal],
        [1/c_tech_code, 1.0,           c_code_comm,   c_code_sal],
        [1/c_tech_comm, 1/c_code_comm, 1.0,           c_comm_sal],
        [1/c_tech_sal,  1/c_code_sal,  1/c_comm_sal,  1.0]
    ])
    
    weights, lambda_max, ci, cr = calculate_ahp(pairwise_matrix)
    
    st.subheader("1. AHP Criteria Weights & Consistency Check")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Lambda Max (λ_max)", f"{lambda_max:.4f}")
    m_col2.metric("Consistency Index (CI)", f"{ci:.4f}")
    m_col3.metric("Consistency Ratio (CR)", f"{cr:.4f}", delta="Consistent (< 0.10)" if cr < 0.10 else "Inconsistent (>= 0.10)", delta_color="normal" if cr < 0.10 else "inverse")
    
    weights_df = pd.DataFrame({"Criterion": criteria_labels, "AHP Weight": np.round(weights, 4)})
    st.dataframe(weights_df, use_container_width=True)
    
    if cr >= 0.10:
        valid_model = False
        st.error(f"**System Restrictiveness Alert (CR = {cr:.4f} >= 0.10):** Your pairwise judgments are logically inconsistent. Please adjust the comparison ratios in the sidebar until CR drops below 0.10 to unlock TOPSIS candidate ranking.")

else:
    st.sidebar.subheader("What-If Weight Sliders")
    w_tech = st.sidebar.slider("Technical Test Weight", 0.0, 1.0, 0.35, 0.05)
    w_code = st.sidebar.slider("Coding Proficiency Weight", 0.0, 1.0, 0.30, 0.05)
    w_comm = st.sidebar.slider("Communication Skills Weight", 0.0, 1.0, 0.15, 0.05)
    w_sal  = st.sidebar.slider("Salary Expectation Weight", 0.0, 1.0, 0.20, 0.05)
    
    raw_weights = np.array([w_tech, w_code, w_comm, w_sal])
    if raw_weights.sum() == 0:
        valid_model = False
        st.error("Total criteria weight cannot be zero. Please increase at least one slider.")
    else:
        weights = raw_weights / raw_weights.sum()
        st.subheader("1. Active What-If Normalized Weights")
        weights_df = pd.DataFrame({"Criterion": criteria_labels, "Normalized Weight": np.round(weights, 4)})
        st.dataframe(weights_df, use_container_width=True)

# Candidate Pool & TOPSIS Output
st.subheader("2. Candidate Pool (DBMS)")
st.dataframe(df, use_container_width=True)

if valid_model:
    ranked_df = run_topsis(df, criteria, weights, impacts)
    
    st.subheader("3. Candidate Ranking Results (TOPSIS Output)")
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.dataframe(ranked_df[['Rank', 'Candidate_ID', 'Name', 'TOPSIS_Score']], use_container_width=True)
    
    with col2:
        st.bar_chart(ranked_df.set_index('Name')['TOPSIS_Score'])
        
    best_candidate = ranked_df.iloc[0]
    st.success(f"**Recommended Candidate:** {best_candidate['Name']} ({best_candidate['Candidate_ID']}) with a TOPSIS Closeness Score of **{best_candidate['TOPSIS_Score']}**")