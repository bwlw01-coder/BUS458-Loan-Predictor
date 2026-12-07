from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='Loan Approval Predictor')

@st.cache_resource
def load_files():
    with (BASE / 'model.pkl').open('rb') as f:
        model = pickle.load(f)
    with (BASE / 'model_metadata.pkl').open('rb') as f:
        metadata = pickle.load(f)
    return model, metadata

model, metadata = load_files()
levels = metadata['category_levels']
st.title('Loan Approval & Lender Matching')
st.caption('BUS 458 final case study | Educational demonstration only; not a lending decision.')

def label(value):
    return str(value).replace('debt_conslidation', 'debt_consolidation').replace('_', ' ').title()

with st.form('application'):
    a, b = st.columns(2)
    with a:
        fico = st.number_input('FICO score', 300, 850, 780)
        amount = st.number_input('Requested loan amount ($)', 1, 100000, 20000, step=1000)
        income = st.number_input('Monthly gross income ($)', 0, 20000, 6000, step=100)
        housing = st.number_input('Monthly housing payment ($)', 0, 20000, 1000, step=100)
    with b:
        reason = st.selectbox('Loan reason', levels['Reason'], format_func=label)
        status = st.selectbox('Employment status', levels['Employment_Status'], format_func=label)
        sector = st.selectbox('Employment sector', levels['Employment_Sector'], format_func=label)
        bankrupt = st.selectbox('Previous bankruptcy or foreclosure', [0, 1], format_func=lambda x: 'Yes' if x else 'No')
    submitted = st.form_submit_button('Predict loan approval')

if submitted:
    rows = []
    payouts = {'A': 250, 'B': 350, 'C': 150}
    for lender in levels['Lender']:
        rows.append({'Reason': reason, 'Requested_Loan_Amount': amount, 'FICO_score': fico,
                     'Employment_Status': status, 'Employment_Sector': sector,
                     'Monthly_Gross_Income': income, 'Monthly_Housing_Payment': housing,
                     'Ever_Bankrupt_or_Foreclose': bankrupt, 'Lender': lender})
    raw = pd.DataFrame(rows, columns=metadata['raw_columns'])
    for col, categories in levels.items():
        raw[col] = pd.Categorical(raw[col], categories=categories)
    encoded = pd.get_dummies(raw, drop_first=True, dtype=int).reindex(columns=metadata['feature_columns'], fill_value=0)
    probabilities = model.predict_proba(encoded)[:, list(model.classes_).index(1)]
    results = pd.DataFrame({'Lender': levels['Lender'], 'Approval probability': probabilities})
    results['Prediction'] = ['Approved' if p >= metadata['threshold'] else 'Denied' for p in probabilities]
    results['Expected payout'] = [p * payouts[l] for p, l in zip(probabilities, results['Lender'])]
    best = results.loc[results['Expected payout'].idxmax()]
    st.subheader('Prediction results')
    st.dataframe(results.style.format({'Approval probability': '{:.2%}', 'Expected payout': '${:.2f}'}), hide_index=True)
    st.metric('Highest estimated payout: Lender ' + best['Lender'], f"${best['Expected payout']:.2f}")
    st.caption('Expected payout = estimated approval probability × lender payout. Predictions use a 0.50 cutoff. The model has low recall at this cutoff; estimates are not guarantees or causal effects.')
