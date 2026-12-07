from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from prediction import classify, validate_inputs

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Breast Cancer Detection', page_icon='🔬', layout='wide')
st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 2.5rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .45rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: .45rem .6rem; border-radius: .5rem;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: rgba(13,148,136,.13);}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 16px; padding: 18px; background: rgba(128,128,128,.035);}
[data-testid="stMetricValue"] {font-weight: 650; letter-spacing: -.04em;}
[data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {border-radius: 10px; min-height: 44px;}
[data-testid="stForm"] {border-radius: 16px; padding: 1.25rem;}
.hero {border: 1px solid rgba(13,148,136,.28); border-radius: 20px; padding: clamp(20px,4vw,38px); background: linear-gradient(120deg,rgba(13,148,136,.12),rgba(56,128,200,.035)); margin-bottom: 1.25rem;}
.hero h1 {font-size: clamp(1.8rem,3.8vw,3rem); line-height:1.15; margin:.45rem 0 .7rem; padding:0; letter-spacing:-.035em;}
.eyebrow {font-size:.76rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; color:inherit; opacity:.76;}
.hero p {max-width: 760px; margin:0; line-height:1.65; opacity:.88;}
.section-rule {height:1px;background:rgba(128,128,128,.2);margin:1.4rem 0;}
</style>
""", unsafe_allow_html=True)

def hero(kicker, title, description):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### ◈ Breast Cancer Research')
    st.caption('MACHINE LEARNING • WDBC')
    st.divider()
    page = st.radio('Navigation', ['Home', 'Tumor Classification', 'Model Performance', 'About'], key='navigation', label_visibility='collapsed')
    st.divider()
    st.markdown('**Selected model**')
    st.caption('RBF SVM · 30 features')
    st.caption('Undergraduate research prototype')
st.warning('Educational prototype only. Not clinically validated. Do not use for diagnosis or treatment decisions. Do not enter identifiable patient data.')

@st.cache_resource
def load_assets():
    folder = ROOT / 'final_model'
    metadata = json.loads((folder / 'feature_metadata.json').read_text())
    examples = json.loads((folder / 'example_inputs.json').read_text())
    model = joblib.load(folder / 'final_model.joblib')
    names = metadata['feature_names']
    if list(model.feature_names_in_) != names or list(model.classes_) != [0, 1]:
        raise ValueError('Model and feature metadata do not match.')
    return model, metadata, examples

@st.cache_data
def results():
    return pd.read_csv(ROOT / 'final_model_comparison.csv')

if page == 'Home':
    hero('Research dashboard / 01', 'Breast Cancer Detection System', 'A comparative machine learning study using numerical features extracted from fine needle aspiration (FNA) samples.')
    row = results().loc[lambda d: d['model'] == 'SVM'].iloc[0]
    for col, label, value in zip(st.columns(3), ['Held-out accuracy','Held-out F1','Held-out sensitivity'], [row.test_accuracy,row.test_f1,row.test_sensitivity]):
        col.metric(label, f'{value:.2%}')
    st.caption('Results on 114 held-out WDBC samples; not estimates of clinical performance.')
    st.subheader('Project at a glance')
    for col, label, value in zip(st.columns(4), ['Dataset samples', 'Input features', 'Model families', 'Experiments'], [569, 30, 5, 20]):
        col.metric(label, value)
    st.divider()
    st.subheader('Explore the study')
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown('### 01 / Classification')
        st.write('Explore the frozen SVM pipeline using labeled development examples or numerical measurements.')
        st.button('Open classification', on_click=lambda: st.session_state.update(navigation='Tumor Classification'), type='primary')
    with right.container(border=True):
        st.markdown('### 02 / Model comparison')
        st.write('Explore held-out performance, classification errors and standardized computational benchmarks.')
        st.button('Explore results', on_click=lambda: st.session_state.update(navigation='Model Performance'))
    st.subheader('How the prototype works')
    for col, title, desc in zip(st.columns(3), ['01 / Measurements','02 / Preprocessing','03 / Classification'], ['30 numerical FNA features','Frozen StandardScaler','Optimized RBF SVM']):
        with col.container(border=True):
            st.markdown('**'+title+'**')
            st.caption(desc)
elif page == 'Tumor Classification':
    hero('Interactive demonstration / 02', 'Tumor Classification', 'Explore the model using the original numerical FNA measurements. This is an educational demonstration, not a diagnostic service.')
    try:
        model, meta, examples = load_assets()
    except Exception as exc:
        st.error(f'Unable to load deployment assets: {exc}')
        st.info('Copy the original final_model folder from your comparison ZIP into this project.')
        st.stop()
    names = meta['feature_names']
    stats = meta['feature_statistics']
    def populate(source):
        for i, name in enumerate(names):
            st.session_state[f'feature_{i}'] = float(source[name])
        st.session_state.pop('prediction_result', None)
    for i, name in enumerate(names):
        st.session_state.setdefault(f'feature_{i}', float(stats[name]['median']))
    st.caption('Initial values are training medians, not a patient sample. Use the original FNA feature units, not standardized values.')
    cols = st.columns(3)
    for col, label, values in zip(cols, ['Load benign example','Load malignant example','Reset to medians'], [examples['Benign example']['features'], examples['Malignant example']['features'], {n: stats[n]['median'] for n in names}]):
        col.button(label, on_click=populate, args=(values,))
    st.caption('Examples are labeled training observations, not independent test cases.')
    st.subheader('Feature measurements')
    with st.form('measurements'):
        tabs = st.tabs(['Mean measurements','Standard error','Worst measurements'])
        values = {}
        for j, tab in enumerate(tabs):
            with tab:
                columns = st.columns(2)
                for i in range(j*10, (j+1)*10):
                    name = names[i]
                    with columns[(i-j*10)%2]:
                        values[name] = st.number_input(name.capitalize(), key=f'feature_{i}', format='%.8f', step=0.0001, help=f"Observed training range: {stats[name]['min']:.6g} to {stats[name]['max']:.6g}")
        submitted = st.form_submit_button('Run classification', type='primary')
    if submitted:
        st.session_state.pop('prediction_result', None)
        try:
            frame, outside = validate_inputs(values, meta)
            label, score = classify(model, frame)
            st.session_state['prediction_result'] = (label, score, outside)
        except ValueError as exc:
            st.error(str(exc))
    if 'prediction_result' in st.session_state:
        label, score, outside = st.session_state['prediction_result']
        st.caption('Result for last submitted measurements.')
        if outside:
            st.warning('Outside observed training ranges: ' + ', '.join(outside) + '. Predictions may be unreliable; these ranges are not clinical limits.')
        with st.container(border=True):
            st.caption('CLASSIFICATION RESULT')
            if label == 1:
                st.warning('Model output: Malignant', icon='⚠️')
            else:
                st.info('Model output: Benign', icon='ℹ️')
            st.metric('SVM decision score', f'{score:.4f}')
            st.caption('Uncalibrated score · not a probability')
        st.caption('Positive scores favor malignant; negative scores favor benign. This score is not a probability or future cancer risk. Neither output confirms or excludes disease.')
elif page == 'Model Performance':
    hero('Experimental evidence / 03', 'Model Performance', 'Compare five frozen finalists on 114 held-out observations and review the computational trade-offs.')
    df = results().set_index('model')
    tabs = st.tabs(['Test metrics', 'CV vs. test F1', 'Classification errors', 'Computational benchmarks', 'Confusion matrices', 'ROC curves', 'All experiments'])
    with tabs[0]:
        st.subheader('Held-out classification results')
        cols = ['test_accuracy','test_precision','test_sensitivity','test_specificity','test_f1','test_roc_auc']
        table = df[cols].mul(100).rename(columns=dict(zip(cols,['Accuracy (%)','Precision (%)','Sensitivity (%)','Specificity (%)','F1 (%)','ROC-AUC (%)'])))
        st.dataframe(table.round(2))
    with tabs[1]:
        st.subheader('Cross-validation vs. test F1-score')
        import altair as alt
        chart_data = df[['cv_f1_mean','test_f1']].mul(100).rename(columns={'cv_f1_mean':'CV F1','test_f1':'Test F1'}).reset_index().melt(id_vars='model', var_name='Evaluation', value_name='F1')
        chart = alt.Chart(chart_data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X('model:N', title=None, axis=alt.Axis(labelAngle=0, labelLimit=180)),
            xOffset='Evaluation:N',
            y=alt.Y('F1:Q', title='F1-score (%)', scale=alt.Scale(domain=[0,100])),
            color=alt.Color('Evaluation:N', scale=alt.Scale(range=['#0D9488','#60A5FA'])),
            tooltip=['model:N','Evaluation:N',alt.Tooltip('F1:Q',format='.2f')]
        ).properties(height=340)
        st.altair_chart(chart, width='stretch')
        st.caption('Independent percentages shown side by side; CV scores are fold means.')
    with tabs[2]:
        st.subheader('Classification errors')
        st.bar_chart(df[['test_false_positives','test_false_negatives']].rename(columns={'test_false_positives':'False positives','test_false_negatives':'False negatives'}))
    with tabs[3]:
        st.subheader('Standardized computational benchmarks')
        st.dataframe(df[['training_median_sec','inference_per_sample_ms','model_size_kb']].rename(columns={'training_median_sec':'Training (s)','inference_per_sample_ms':'Batched inference (ms/sample)','model_size_kb':'Artifact (KiB)'}).round(5))
        st.write('SVM was selected before test evaluation using a practical F1 tie margin, sensitivity, fold variability and computational considerations. DNN achieved the highest test F1 and sensitivity.')
    for tab, title, filename in zip(
        tabs[4:],
        ['Confusion matrices', 'ROC curves', 'All 20 experiments'],
        ['final_confusion_matrices.png', 'final_roc_curves.png', 'all_experiments_heatmap.png']
    ):
        with tab:
            st.subheader(title)
            path = ROOT / 'figures' / filename
            if path.exists():
                st.image(str(path))
            else:
                st.caption('Figure not found in the local figures folder.')
else:
    hero('Study information / 04', 'About the project', 'Dataset, experimental methodology and limitations of the research prototype.')
    st.write('Dataset: Wisconsin Diagnostic Breast Cancer (WDBC), 569 observations and 30 numerical FNA-derived features.')
    st.markdown('[Official UCI dataset](https://doi.org/10.24432/C5DW2B)')
    st.write('Methods: stratified 80/20 split, five-fold stratified cross-validation, Logistic Regression, SVM, Random Forest, XGBoost and DNN. Feature selection and class weighting were investigated.')
    st.write('Deployment: fitted StandardScaler and RBF SVM (C=10, gamma=scale), using all 30 features.')
    st.subheader('Limitations')
    st.write('Small dataset, one held-out split, no external clinical validation, uncalibrated decision score, and no future risk prediction. The system does not analyze medical images.')
