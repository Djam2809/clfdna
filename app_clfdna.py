import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Image, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from PIL import Image as PILImage
import base64
import uuid
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="🧬 NephroTrack: Advanced cfDNA Monitoring Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS professionnel amélioré
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #e6f0fa, #b3cde0, #6497b1);
        padding: 20px;
        color: #1a1a1a;
        font-family: 'Helvetica Neue', Arial, sans-serif;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        text-align: center;
        border: 2px solid #005b96;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin-bottom: 1rem;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 24px rgba(0, 91, 150, 0.3);
    }
    .stTabs [data-baseweb="tab-list"] {
        background-color: #f8f9fa;
        padding: 10px;
        border-radius: 10px;
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #ffffff;
        border-radius: 8px;
        font-weight: 600;
        color: #03396c;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] {
        background-color: #005b96;
        color: white;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #b3cde0;
    }
    .sidebar .sidebar-content {
        background-color: #f1f3f5;
        border-right: 2px solid #dee2e6;
        padding: 15px;
    }
    h1, h2, h3 {
        color: #005b96;
        font-family: 'Helvetica Neue', Arial, sans-serif;
        font-weight: 700;
    }
    .stButton>button {
        background-color: #005b96;
        color: white;
        border-radius: 10px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #003865;
        border-color: #003865;
    }
    .help-text {
        font-size: 0.9em;
        color: #495057;
        margin-top: 10px;
        font-style: italic;
    }
    .plotly-graph-div {
        animation: fadeIn 1s ease-in-out;
        border-radius: 10px;
        overflow: hidden;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .patient-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        margin-bottom: 1rem;
    }
    .tooltip {
        position: relative;
        display: inline-block;
        cursor: pointer;
    }
    .tooltip .tooltiptext {
        visibility: hidden;
        width: 200px;
        background-color: #005b96;
        color: #fff;
        text-align: center;
        border-radius: 6px;
        padding: 5px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        margin-left: -100px;
        opacity: 0;
        transition: opacity 0.3s;
    }
    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(uploaded_file=None):
    """Charge les données depuis un fichier CSV ou le fichier par défaut"""
    try:
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file, sep=";", encoding="utf-8")
        else:
            df = pd.read_csv("table_finale_propre.csv", sep=";", encoding="utf-8")
        
        # Conversion des colonnes de dates
        date_columns = [
            'ddn', 'dt_transp', 'dt_visite', 'dt_biopsie', 'dt_prelev', 'dt_dsa',
            'dt_envoi', 'dt_tech', 'cfdna_extraction_date', 'amplification_date',
            'sequencing_date', 'recent_rejection_date', 'tt_date', 'date_rejet'
        ]
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)
        
        # Conversion des colonnes numériques
        numeric_columns = [
            'cs_cfdna_percent', 'creat', 'rapport_protcreat', 'egfr_schwartz',
            'egfr2', 'egfr_calculated_auto', 'score_rejet', 'mfi',
            'tapestation_conc', 'tapestation_cfd', 'tapestation_conc_dnag',
            'tapestation_cfd_dnag', 'qubit_conc', 'cfdna_cluster_density',
            'cfdna_aligned_phix', 'cfdna_mean_coverage', 'loci_passing_filter',
            'cfdna_uniformity', 'result_bk_log', 'age_donor', 'age_visit',
            'visite_delay_auto', 'tt_ig_nb_cure', 'tt_cd20_nb_cure',
            'tt_cd52_nb_cure', 'tt_bortezo_nb_cure', 'tt_il6_nb_cure',
            'tt_cd38_nb_cure', 'tt_c5_nb_week', 'tt_c1_nb_week', 'tt_thymo_nb_cure'
        ] + [col for col in df.columns if col.endswith('_mfi')] + [
            'i_score', 't_score', 'v_score', 'g_score', 'ptc_score', 'ti_score',
            'cg_score', 'mm_score', 'ah_score', 'cv_score', 'ci_score', 'ct_score',
            'i_ifta_score', 't_ifta_score', 'c4d_score', 'amr_nanostring', 'tcmr_nanostring'
        ]
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Sanitize string columns to prevent XSS
        text_columns = ['nom', 'prenom', 'biopsie_commentaire', 'cr_anapath_body', 'precision_dsa', 'autre_resultat']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: x if pd.isna(x) else str(x).replace('<', '&lt;').replace('>', '&gt;'))
        
        return df
    except FileNotFoundError:
        st.error("❌ Fichier 'table_finale_propre.csv' non trouvé. Veuillez uploader le fichier.")
        return None
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement: {e}")
        return None

def get_patient_timeline(df, patient_id):
    """Récupère la timeline d'un patient"""
    if df is None or patient_id not in df['record_id'].values:
        return None
    
    patient_data = df[df['record_id'] == patient_id].copy()
    if patient_data.empty:
        return None
    
    patient_data = patient_data.sort_values('dt_visite', na_position='last')
    
    if 'dt_transp' in patient_data.columns and patient_data['dt_transp'].notna().any():
        patient_data['days_post_tx'] = (patient_data['dt_visite'] - patient_data['dt_transp']).dt.days
    else:
        if 'dt_visite' in patient_data.columns and patient_data['dt_visite'].notna().any():
            earliest_visit = patient_data['dt_visite'].min()
            patient_data['days_post_tx'] = (patient_data['dt_visite'] - earliest_visit).dt.days
        else:
            patient_data['days_post_tx'] = 0
    
    return patient_data

def create_biomarker_plot(patient_data):
    """Crée un graphique des biomarqueurs avec annotations dans une grille de sous-graphiques"""
    if patient_data.empty:
        return None

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("cfDNA (%)", "Créatinine (µmol/L)", "Rapport Prot/Créat (g/g)", "eGFR (ml/min/1.73m²)"),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]],
        vertical_spacing=0.15,
        horizontal_spacing=0.1
    )

    # cfDNA
    if 'cs_cfdna_percent' in patient_data.columns and patient_data['cs_cfdna_percent'].notna().any():
        y = pd.to_numeric(patient_data['cs_cfdna_percent'], errors='coerce')
        fig.add_trace(
            go.Scatter(
                x=patient_data['dt_visite'],
                y=y,
                mode='lines+markers+text',
                name='cfDNA %',
                line=dict(color='#e63946', width=2),
                marker=dict(size=8),
                text=[f"{val:.2f}" if pd.notna(val) else "" for val in y],
                textposition="top center"
            ),
            row=1, col=1
        )
        high_cfdna = patient_data[y > 1]
        for idx, row_data in high_cfdna.iterrows():
            fig.add_annotation(
                x=row_data['dt_visite'],
                y=row_data['cs_cfdna_percent'],
                text="⚠️ High cfDNA",
                showarrow=True,
                arrowhead=2,
                ax=20,
                ay=-30,
                xref=f"x{1}",
                yref=f"y{1}"
            )

    # Créatinine
    if 'creat' in patient_data.columns and patient_data['creat'].notna().any():
        y = pd.to_numeric(patient_data['creat'], errors='coerce')
        fig.add_trace(
            go.Scatter(
                x=patient_data['dt_visite'],
                y=y,
                mode='lines+markers+text',
                name='Créatinine',
                line=dict(color='#1d3557', width=2),
                marker=dict(size=8),
                text=[f"{val:.2f}" if pd.notna(val) else "" for val in y],
                textposition="top center"
            ),
            row=1, col=2
        )

    # Rapport Prot/Créat
    if 'rapport_protcreat' in patient_data.columns and patient_data['rapport_protcreat'].notna().any():
        y = pd.to_numeric(patient_data['rapport_protcreat'], errors='coerce')
        fig.add_trace(
            go.Scatter(
                x=patient_data['dt_visite'],
                y=y,
                mode='lines+markers+text',
                name='Prot/Créat',
                line=dict(color='#2a9d8f', width=2),
                marker=dict(size=8),
                text=[f"{val:.2f}" if pd.notna(val) else "" for val in y],
                textposition="top center"
            ),
            row=2, col=1
        )

    # eGFR
    egfr_cols = ['egfr_schwartz', 'egfr2', 'egfr_calculated_auto']
    egfr_col = None
    for col in egfr_cols:
        if col in patient_data.columns and patient_data[col].notna().any():
            egfr_col = col
            break

    if egfr_col:
        y = pd.to_numeric(patient_data[egfr_col], errors='coerce')
        fig.add_trace(
            go.Scatter(
                x=patient_data['dt_visite'],
                y=y,
                mode='lines+markers+text',
                name='eGFR',
                line=dict(color='#7209b7', width=2),
                marker=dict(size=8),
                text=[f"{val:.2f}" if pd.notna(val) else "" for val in y],
                textposition="top center"
            ),
            row=2, col=2
        )

    # Ajouter points de biopsie
    if 'dt_biopsie' in patient_data.columns and 'status_rejet' in patient_data.columns:
        biopsy_data = patient_data[patient_data['dt_biopsie'].notna()]
        if not biopsy_data.empty:
            max_y = max(
                pd.to_numeric(patient_data['cs_cfdna_percent'], errors='coerce').max() if 'cs_cfdna_percent' in patient_data else 0,
                pd.to_numeric(patient_data['creat'], errors='coerce').max() if 'creat' in patient_data else 0,
                pd.to_numeric(patient_data['rapport_protcreat'], errors='coerce').max() if 'rapport_protcreat' in patient_data else 0,
                pd.to_numeric(patient_data[egfr_col], errors='coerce').max() if egfr_col else 0
            ) or 1
            y_biopsy = [max_y * 1.1] * len(biopsy_data)
            cleaned_comments = biopsy_data['biopsie_commentaire'].str.replace(r'[\n\t\r]', ' ', regex=True).str.replace(r'[^a-zA-Z0-9\s]', '', regex=True) if 'biopsie_commentaire' in biopsy_data.columns else ['N/A'] * len(biopsy_data)
            fig.add_trace(
                go.Scatter(
                    x=biopsy_data['dt_biopsie'],
                    y=y_biopsy,
                    mode='markers+text',
                    name='Biopsie',
                    marker=dict(
                        color='black',
                        size=15,
                        symbol='diamond'
                    ),
                    text=["Biopsie" for _ in y_biopsy],
                    textposition="top center",
                    hovertemplate="<b>Biopsie</b><br>" +
                                  "Date: %{x}<br>" +
                                  "Status Rejet: %{customdata[0]}<br>" +
                                  "Commentaire: %{customdata[1]}<br>" +
                                  "<extra></extra>",
                    customdata=list(zip(biopsy_data['status_rejet'], cleaned_comments))
                ),
                row=1, col=1
            )

    fig.update_layout(
        title="Évolution des Biomarqueurs",
        height=600,
        showlegend=True,
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a"),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    fig.update_xaxes(title_text="Date de Visite", row=1, col=1)
    fig.update_xaxes(title_text="Date de Visite", row=1, col=2)
    fig.update_xaxes(title_text="Date de Visite", row=2, col=1)
    fig.update_xaxes(title_text="Date de Visite", row=2, col=2)
    fig.update_yaxes(title_text="cfDNA (%)", row=1, col=1)
    fig.update_yaxes(title_text="Créatinine (µmol/L)", row=1, col=2)
    fig.update_yaxes(title_text="Prot/Créat (g/g)", row=2, col=1)
    fig.update_yaxes(title_text="eGFR (ml/min/1.73m²)", row=2, col=2)

    return fig if any(fig.data) else None

def create_combined_biomarker_plot(patient_data):
    """Crée un scatter plot combiné avec tous les biomarqueurs"""
    if patient_data.empty:
        return None

    fig = go.Figure()

    biomarkers = {
        'cs_cfdna_percent': {'name': 'cfDNA (%)', 'color': '#e63946', 'yaxis': 'y1', 'reverse_arrows': False},
        'creat': {'name': 'Créatinine (µmol/L)', 'color': '#1d3557', 'yaxis': 'y2', 'reverse_arrows': False},
        'rapport_protcreat': {'name': 'Prot/Créat (g/g)', 'color': '#2a9d8f', 'yaxis': 'y3', 'reverse_arrows': False},
        'egfr_calculated_auto': {'name': 'eGFR (ml/min)', 'color': '#7209b7', 'yaxis': 'y4', 'reverse_arrows': True}
    }

    for col, info in biomarkers.items():
        if col in patient_data.columns and patient_data[col].notna().any():
            y = pd.to_numeric(patient_data[col], errors='coerce').reset_index(drop=True)
            x = patient_data['dt_visite'].reset_index(drop=True)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode='lines+markers+text',
                    name=info['name'],
                    line=dict(color=info['color'], width=2),
                    marker=dict(size=8),
                    text=[f"{val:.2f}" if pd.notna(val) else "" for val in y],
                    textposition="top center",
                    yaxis=info['yaxis']
                )
            )
            for i in range(1, len(y)):
                if pd.notna(y.iloc[i]) and pd.notna(y.iloc[i-1]):
                    delta = y.iloc[i] - y.iloc[i-1]
                    if delta == 0:
                        continue
                    # Reverse arrow logic for eGFR
                    if info['reverse_arrows']:
                        arrow_color = 'green' if delta > 0 else 'red'
                    else:
                        arrow_color = 'red' if delta > 0 else 'green'
                    fig.add_annotation(
                        x=x.iloc[i],
                        y=y.iloc[i],
                        text="",
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1,
                        arrowwidth=2,
                        arrowcolor=arrow_color,
                        ax=0,
                        ay=-30 if (delta > 0 and not info['reverse_arrows']) or (delta < 0 and info['reverse_arrows']) else 30
                    )

    if 'dt_biopsie' in patient_data.columns and 'status_rejet' in patient_data.columns:
        biopsy_data = patient_data[patient_data['dt_biopsie'].notna()].reset_index(drop=True)
        if not biopsy_data.empty:
            max_y = max([pd.to_numeric(patient_data[col], errors='coerce').max() 
                         for col in biomarkers if col in patient_data and patient_data[col].notna().any()] + [0]) or 1
            y_biopsy = [max_y * 1.1] * len(biopsy_data)
            cleaned_comments = biopsy_data['biopsie_commentaire'].str.replace(r'[\n\t\r]', ' ', regex=True).str.replace(r'[^a-zA-Z0-9\s]', '', regex=True) if 'biopsie_commentaire' in biopsy_data.columns else ['N/A'] * len(biopsy_data)
            fig.add_trace(
                go.Scatter(
                    x=biopsy_data['dt_biopsie'],
                    y=y_biopsy,
                    mode='markers+text',
                    name='Biopsie',
                    marker=dict(
                        color='black',
                        size=15,
                        symbol='diamond'
                    ),
                    text=["Biopsie" for _ in y_biopsy],
                    textposition="top center",
                    hovertemplate="<b>Biopsie</b><br>" +
                                  "Date: %{x}<br>" +
                                  "Status Rejet: %{customdata[0]}<br>" +
                                  "Commentaire: %{customdata[1]}<br>" +
                                  "<extra></extra>",
                    customdata=list(zip(biopsy_data['status_rejet'], cleaned_comments))
                )
            )

    fig.update_layout(
        title="Évolution Combinée des Biomarqueurs",
        xaxis_title="Date de Visite",
        yaxis1=dict(title="cfDNA (%)", side="left", color='#e63946'),
        yaxis2=dict(title="Créatinine", side="right", overlaying="y", color='#1d3557'),
        yaxis3=dict(title="Prot/Créat", side="left", overlaying="y", anchor="free", position=0.2, color='#2a9d8f'),
        yaxis4=dict(title="eGFR", side="right", overlaying="y", anchor="free", position=0.8, color='#7209b7'),
        height=600,
        showlegend=True,
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a"),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )

    return fig if any(fig.data) else None

def create_3d_biomarker_plot(patient_data):
    """Crée un graphique 3D interactif des biomarqueurs"""
    required_cols = ['cs_cfdna_percent', 'creat', 'rapport_protcreat']
    if not all(col in patient_data.columns for col in required_cols):
        st.warning("⚠️ Colonnes nécessaires manquantes pour le graphique 3D.")
        return None

    filtered_data = patient_data.dropna(subset=['cs_cfdna_percent']).copy()

    if len(filtered_data) < 2:
        st.warning("⚠️ Données insuffisantes pour le graphique 3D.")
        return None

    if 'days_post_tx' in filtered_data.columns and filtered_data['days_post_tx'].notna().any():
        x_data = filtered_data['days_post_tx'].fillna(0)
        x_label = 'Jours Post-Tx'
    else:
        x_data = filtered_data['dt_visite']
        x_label = 'Date de Visite'
        if x_data.isna().all():
            st.warning("⚠️ Aucune date valide pour l'axe X.")
            return None

    sizes = pd.to_numeric(filtered_data['cs_cfdna_percent'], errors='coerce').clip(lower=0.1)
    if sizes.isna().all():
        st.warning("⚠️ Valeurs cfDNA invalides.")
        return None

    fig = px.scatter_3d(
        filtered_data,
        x=x_data,
        y=pd.to_numeric(filtered_data['creat'], errors='coerce'),
        z=pd.to_numeric(filtered_data['cs_cfdna_percent'], errors='coerce'),
        color=pd.to_numeric(filtered_data['rapport_protcreat'], errors='coerce'),
        size=sizes,
        hover_data=['dt_visite', 'status_rejet', 'biopsie_commentaire'],
        title="Évolution 3D des Biomarqueurs"
    )

    if 'dt_biopsie' in patient_data.columns and 'status_rejet' in patient_data.columns:
        biopsy_data = patient_data[patient_data['dt_biopsie'].notna()]
        if not biopsy_data.empty:
            cleaned_comments = biopsy_data['biopsie_commentaire'].str.replace(r'[\n\t\r]', ' ', regex=True).str.replace(r'[^a-zA-Z0-9\s]', '', regex=True) if 'biopsie_commentaire' in biopsy_data.columns else ['N/A'] * len(biopsy_data)
            biopsy_x = biopsy_data['days_post_tx'].fillna(0) if 'days_post_tx' in biopsy_data.columns and biopsy_data['days_post_tx'].notna().any() else biopsy_data['dt_biopsie']
            fig.add_trace(
                go.Scatter3d(
                    x=biopsy_x,
                    y=pd.to_numeric(biopsy_data['creat'], errors='coerce'),
                    z=pd.to_numeric(biopsy_data['cs_cfdna_percent'], errors='coerce'),
                    mode='markers',
                    name='Biopsie',
                    marker=dict(
                        color='black',
                        size=10,
                        symbol='diamond'
                    ),
                    hovertemplate="<b>Biopsie</b><br>" +
                                  "Date: %{x}<br>" +
                                  "Créatinine: %{y}<br>" +
                                  "cfDNA: %{z}%<br>" +
                                  "Status Rejet: %{customdata[0]}<br>" +
                                  "Commentaire: %{customdata[1]}<br>" +
                                  "<extra></extra>",
                    customdata=list(zip(biopsy_data['status_rejet'], cleaned_comments))
                )
            )

    fig.update_layout(
        scene=dict(
            xaxis_title=x_label,
            yaxis_title='Créatinine (µmol/L)',
            zaxis_title='cfDNA (%)',
            bgcolor="#ffffff"
        ),
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    return fig

def create_status_scatter(patient_data):
    """Crée un scatter plot avec les statuts de rejet"""
    if patient_data.empty or 'resultat_biopsie___1' not in patient_data.columns:
        return None

    fig = go.Figure()
    status_mapping = {
        'resultat_biopsie___1': 'AMR_actif',
        'resultat_biopsie___2': 'AMR_chronique',
        'resultat_biopsie___3': 'TCMR_actif',
        'resultat_biopsie___4': 'TCMR_chronique',
        'resultat_biopsie___5': 'Borderline',
        'resultat_biopsie___6': 'BK_virus',
        'resultat_biopsie___7': 'Récurrence',
        'resultat_biopsie___8': 'Normal',
        'resultat_biopsie___9': 'Autre'
    }
    status_colors = {
        'AMR_actif': '#e63946',
        'TCMR_actif': '#f4a261',
        'AMR_chronique': '#f48fb1',
        'TCMR_chronique': '#ffca3a',
        'Borderline': '#8ecae6',
        'Normal': '#2a9d8f',
        'BK_virus': '#7209b7',
        'Récurrence': '#8d5524',
        'Autre': '#6c757d'
    }

    patient_data['status_rejet'] = None
    for col, status in status_mapping.items():
        if col in patient_data.columns:
            patient_data.loc[patient_data[col] == 1, 'status_rejet'] = status

    for status, color in status_colors.items():
        status_data = patient_data[patient_data['status_rejet'] == status]
        if not status_data.empty and 'cs_cfdna_percent' in status_data.columns:
            y = pd.to_numeric(status_data['cs_cfdna_percent'], errors='coerce')
            cleaned_comments = status_data['biopsie_commentaire'].str.replace(r'[\n\t\r]', ' ', regex=True).str.replace(r'[^a-zA-Z0-9\s]', '', regex=True) if 'biopsie_commentaire' in status_data.columns else ['N/A'] * len(status_data)
            fig.add_trace(
                go.Scatter(
                    x=status_data['dt_visite'],
                    y=y,
                    mode='markers+text',
                    name=f'Rejet: {status}',
                    marker=dict(
                        color=color,
                        size=12,
                        symbol='circle',
                        line=dict(width=1, color='DarkSlateGrey')
                    ),
                    text=[f"{val:.2f}" if pd.notna(val) else "" for val in y],
                    textposition="top center",
                    hovertemplate=f"<b>{status}</b><br>" +
                                  "Date: %{x}<br>" +
                                  "cfDNA: %{y}%<br>" +
                                  "Commentaire: %{customdata}<br>" +
                                  "<extra></extra>",
                    customdata=cleaned_comments
                )
            )

    if 'dt_biopsie' in patient_data.columns:
        biopsy_data = patient_data[patient_data['dt_biopsie'].notna()]
        if not biopsy_data.empty and 'cs_cfdna_percent' in biopsy_data.columns:
            y = [max(pd.to_numeric(patient_data['cs_cfdna_percent'], errors='coerce').fillna(0)) * 1.1] * len(biopsy_data)
            cleaned_comments = biopsy_data['biopsie_commentaire'].str.replace(r'[\n\t\r]', ' ', regex=True).str.replace(r'[^a-zA-Z0-9\s]', '', regex=True) if 'biopsie_commentaire' in biopsy_data.columns else ['N/A'] * len(biopsy_data)
            fig.add_trace(
                go.Scatter(
                    x=biopsy_data['dt_biopsie'],
                    y=y,
                    mode='markers+text',
                    name='Biopsie',
                    marker=dict(
                        color='black',
                        size=15,
                        symbol='diamond'
                    ),
                    text=["Biopsie" for _ in y],
                    textposition="top center",
                    hovertemplate="<b>Biopsie</b><br>" +
                                  "Date: %{x}<br>" +
                                  "Status Rejet: %{customdata[0]}<br>" +
                                  "Commentaire: %{customdata[1]}<br>" +
                                  "<extra></extra>",
                    customdata=list(zip(biopsy_data['status_rejet'], cleaned_comments))
                )
            )

    fig.update_layout(
        title="Statut de Rejet vs cfDNA dans le Temps",
        xaxis_title="Date",
        yaxis_title="cfDNA (%)",
        height=500,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )

    return fig if any(fig.data) else None

def create_banff_radar(patient_data, visit_idx=0):
    """Crée un graphique radar des scores de Banff"""
    if patient_data.empty or visit_idx >= len(patient_data):
        return None

    row = patient_data.iloc[visit_idx]

    banff_scores = {
        'i_score': 'Inflammation interstitielle',
        't_score': 'Tubulite',
        'v_score': 'Artérite intimale',
        'g_score': 'Glomérulite',
        'ptc_score': 'Capillarite péritubulaire',
        'ti_score': 'Inflammation totale',
        'cg_score': 'Doubles contours',
        'mm_score': 'Expansion mésangiale',
        'ah_score': 'Hyalinose artériolaire',
        'cv_score': 'Épaississement intimal',
        'ci_score': 'Fibrose interstitielle',
        'ct_score': 'Atrophie tubulaire',
        'i_ifta_score': 'Inflammation IFTA',
        't_ifta_score': 'Tubulite IFTA',
        'c4d_score': 'C4d'
    }

    categories = []
    values = []

    for score_col, label in banff_scores.items():
        if score_col in row.index and pd.notna(row[score_col]):
            try:
                value = float(row[score_col])
                if 0 <= value <= 4:
                    categories.append(label)
                    values.append(value)
            except:
                continue

    if not categories:
        return None

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Scores Banff',
        line=dict(color='#005b96'),
        fillcolor='rgba(0, 91, 150, 0.2)'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 4],
                tickmode='linear',
                tick0=0,
                dtick=1
            ),
            bgcolor="#ffffff"
        ),
        title=f"Scores de Banff - Visite {visit_idx + 1}",
        height=500,
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a")
    )

    return fig

def create_banff_evolution(patient_data):
    """Crée un graphique d'évolution des scores de Banff"""
    if patient_data.empty:
        return None

    banff_cols = [
        'i_score', 't_score', 'v_score', 'g_score', 'ptc_score', 'ti_score',
        'cg_score', 'mm_score', 'ah_score', 'cv_score', 'ci_score', 'ct_score',
        'i_ifta_score', 't_ifta_score', 'c4d_score'
    ]

    fig = go.Figure()
    colors = px.colors.qualitative.Set2

    for i, col in enumerate(banff_cols):
        if col in patient_data.columns and patient_data[col].notna().any():
            values = pd.to_numeric(patient_data[col], errors='coerce')
            if values.notna().sum() > 0:
                fig.add_trace(
                    go.Scatter(
                        x=patient_data['dt_visite'],
                        y=values,
                        mode='lines+markers+text',
                        name=col.replace('_score', '').replace('_', '-').upper(),
                        line=dict(color=colors[i % len(colors)], width=2),
                        marker=dict(size=6),
                        text=[f"{val:.0f}" if pd.notna(val) else "" for val in values],
                        textposition="top center"
                    )
                )

    fig.update_layout(
        title="Évolution des Scores de Banff",
        xaxis_title="Date de Visite",
        yaxis_title="Score (0-4)",
        height=500,
        template="plotly_white",
        yaxis=dict(range=[0, 4]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.4, xanchor="center", x=0.5),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )

    return fig if any(fig.data) else None

def create_banff_heatmap(patient_data):
    """Crée un heatmap des scores de Banff sur les visites"""
    banff_cols = [
        'i_score', 't_score', 'v_score', 'g_score', 'ptc_score', 'ti_score',
        'cg_score', 'mm_score', 'ah_score', 'cv_score', 'ci_score', 'ct_score',
        'i_ifta_score', 't_ifta_score', 'c4d_score'
    ]
    
    data = patient_data[banff_cols].T
    data.columns = [f"Visite {i+1}" for i in range(len(patient_data))]
    
    fig = px.imshow(
        data,
        labels=dict(x="Visites", y="Scores Banff", color="Valeur"),
        title="Heatmap des Scores Banff",
        color_continuous_scale="viridis"
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    return fig

def create_patient_timeline(patient_data):
    """Crée une timeline des événements du patient"""
    events = []
    if 'dt_transp' in patient_data.columns and patient_data['dt_transp'].notna().any():
        events.append(dict(Task="Transplantation", Start=patient_data['dt_transp'].min(), Finish=patient_data['dt_transp'].min() + pd.Timedelta(days=1), Color="#005b96"))
    if 'dt_visite' in patient_data.columns:
        for dt in patient_data['dt_visite'].dropna():
            events.append(dict(Task="Visite", Start=dt, Finish=dt + pd.Timedelta(days=1), Color="#2a9d8f"))
    if 'dt_biopsie' in patient_data.columns:
        for dt in patient_data['dt_biopsie'].dropna():
            events.append(dict(Task="Biopsie", Start=dt, Finish=dt + pd.Timedelta(days=1), Color="#e63946"))
    if 'tt_date' in patient_data.columns:
        for dt in patient_data['tt_date'].dropna():
            events.append(dict(Task="Traitement", Start=dt, Finish=dt + pd.Timedelta(days=1), Color="#7209b7"))
    if 'dt_dsa' in patient_data.columns:
        for dt in patient_data['dt_dsa'].dropna():
            events.append(dict(Task="DSA Détecté", Start=dt, Finish=dt + pd.Timedelta(days=1), Color="#ffca3a"))
    
    df_events = pd.DataFrame(events)
    if df_events.empty:
        return None
    fig = px.timeline(df_events, x_start="Start", x_end="Finish", y="Task", color="Color",
                      title="Chronologie du Parcours Patient")
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    return fig

def create_dsa_plot(patient_data):
    """Crée un graphique pour les DSA avec MFI"""
    dsa_cols = [col for col in patient_data.columns if col.endswith('_mfi') and col.startswith('dsa_')]
    if not dsa_cols:
        return None
    
    fig = go.Figure()
    for col in dsa_cols:
        y = pd.to_numeric(patient_data[col], errors='coerce')
        fig.add_trace(go.Bar(
            x=patient_data['dt_visite'],
            y=y,
            name=col.replace('_mfi', '').upper(),
            text=[f"{val:.0f}" if pd.notna(val) else "" for val in y],
            textposition="outside"
        ))
    
    fig.update_layout(
        title="Évolution des MFI des DSA",
        xaxis_title="Date de Visite",
        yaxis_title="MFI",
        barmode='group',
        template="plotly_white",
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    return fig

def create_treatment_sankey(patient_data):
    """Crée un diagramme Sankey pour les transitions de traitements"""
    if 'tt_date' not in patient_data.columns or not any(col.startswith('tt_') for col in patient_data.columns):
        return None
    
    nodes = ['Début']
    links = []
    treatment_cols = [col for col in patient_data.columns if col.startswith('tt_') and col not in ['tt_date', 'tt_cortico_downregul', 'tt_plasma_ep', 'tt_plasma_immuno_abs', 'tt_ig_poso', 'tt_ig_nb_cure', 'tt_biotherapie_type', 'tt_ic_type', 'tt_thymo_poso', 'tt_thymo_poso_type', 'tt_thymo_nb_cure']]
    
    for i, row in patient_data.iterrows():
        if pd.notna(row['tt_date']):
            for col in treatment_cols:
                if col in row and row[col] == 1:
                    treatment = col.replace('tt_', '')
                    if treatment not in nodes:
                        nodes.append(treatment)
                    source_idx = nodes.index('Début') if i == 0 else nodes.index(links[-1]['target'])
                    links.append({'source': source_idx, 'target': nodes.index(treatment), 'value': 1})
    
    if not links:
        return None

    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=nodes,
            color="#005b96"
        ),
        link=dict(
            source=[link['source'] for link in links],
            target=[link['target'] for link in links],
            value=[link['value'] for link in links],
            color="#2a9d8f"
        )
    )])
    fig.update_layout(
        title="Flux des Traitements",
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a")
    )
    return fig

def create_transplant_characteristics(df, patient_id):
    """Crée un graphique des caractéristiques de la transplantation"""
    patient_data = df[df['record_id'] == patient_id]
    if patient_data.empty:
        return None
    
    characteristics = {
        'Type de Donneur': 'donor_dcd',
        'Parenté Donneur': 'parente_donor',
        'Greffe Combinée': 'multi_organ_transplant',
        'Âge Donneur': 'age_donor',
        'Nombre de Transplantations': 'num_transp',
        'HLA-A Mismatch': 'mismatch_a',
        'HLA-B Mismatch': 'mismatch_b',
        'HLA-DR Mismatch': 'mismatch_dr',
        'HLA-DQ Mismatch': 'mismatch_dq'
    }
    data = []
    for label, col in characteristics.items():
        if col in patient_data.columns and patient_data[col].notna().any():
            value = patient_data[col].iloc[0]
            if col == 'donor_dcd':
                value = 'Oui' if value == 1 else 'Non'
            elif col == 'parente_donor':
                value = 'Apparenté' if value == 1 else 'Non apparenté'
            elif col == 'multi_organ_transplant':
                value = 'Oui' if value == 1 else 'Non'
            data.append([label, str(value)])
    
    fig = go.Figure(data=[go.Table(
        header=dict(values=['Caractéristique', 'Valeur'], fill_color='#005b96', font=dict(color='white')),
        cells=dict(values=[list(zip(*data))[0], list(zip(*data))[1]], fill_color='#b3cde0')
    )])
    fig.update_layout(
        title="Caractéristiques de la Transplantation",
        template="plotly_white"
    )
    return fig

def create_violin_plot(df, biomarker):
    """Crée un violin plot pour la distribution des biomarqueurs à travers la population"""
    if biomarker not in df.columns or df[biomarker].notna().sum() < 2:
        return None
    
    fig = px.violin(
        df,
        y=pd.to_numeric(df[biomarker], errors='coerce'),
        box=True,
        points="all",
        title=f"Distribution de {biomarker.replace('_', ' ').title()}",
        labels={biomarker: biomarker.replace('_', ' ').title()}
    )
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    return fig

def create_immunosuppression_timeline(patient_data):
    """Crée une timeline des traitements immunosuppresseurs"""
    if patient_data.empty or not any(col.startswith('trt_') for col in patient_data.columns):
        return None
    
    events = []
    treatment_cols = [col for col in patient_data.columns if col.startswith('trt_')]
    for idx, row in patient_data.iterrows():
        if 'dt_visite' in row and pd.notna(row['dt_visite']):
            treatments = []
            for col in treatment_cols:
                if row[col] == 1:
                    treatments.append(col.replace('trt_', '').replace('___', ' ').title())
            if treatments:
                events.append(dict(
                    Task=', '.join(treatments),
                    Start=row['dt_visite'],
                    Finish=row['dt_visite'] + pd.Timedelta(days=1),
                    Color="#7209b7"
                ))
    
    df_events = pd.DataFrame(events)
    if df_events.empty:
        return None
    
    fig = px.timeline(df_events, x_start="Start", x_end="Finish", y="Task", color="Color",
                      title="Chronologie des Traitements Immunosuppresseurs")
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Helvetica Neue", size=12, color="#1a1a1a"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    return fig

def create_dsa_serotype_plot(patient_data):
    """Crée un graphique des MFI par sérotype DSA"""
    dsa_cols = [col for col in patient_data.columns if col.endswith('_mfi') and col.startswith('dsa_')]
    if not dsa_cols:
        return None
    
    fig = go.Figure()
    serotypes = set(col.split('_')[1] for col in dsa_cols)
    for serotype in serotypes:
        cols = [col for col in dsa_cols if f'dsa_{serotype}' in col]
        if cols:
            mfi_sum = patient_data[cols].sum(axis=1, skipna=True)
            fig.add_trace(
                go.Scatter(
                    x=patient_data['dt_visite'],
                    y=mfi_sum,
                    mode='lines+markers+text',
                    name=f'DSA {serotype.upper()}',
                    text=[f"{val:.0f}" if pd.notna(val) and val > 0 else "" for val in mfi_sum],
                    textposition="top center"
                )
            )
    
    fig.update_layout(
        title="Évolution des MFI par Sérotype DSA",
        xaxis_title="Date de Visite",
        yaxis_title="MFI Total",
        template="plotly_white",
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#e6f0fa"
    )
    return fig if any(fig.data) else None

def generate_pdf_report(patient_data, selected_patient, plots):
    """Génère un rapport PDF avec graphiques"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []
    
    # Title
    elements.append(Paragraph(f"Rapport Clinique - Patient {selected_patient}", styles['Title']))
    elements.append(Spacer(1, 12))
    
    # Patient Info
    patient_info = []
    if 'nom' in patient_data.columns and patient_data['nom'].notna().any():
        patient_info.append(['Nom', patient_data['nom'].iloc[0]])
    if 'prenom' in patient_data.columns and patient_data['prenom'].notna().any():
        patient_info.append(['Prénom', patient_data['prenom'].iloc[0]])
    if 'ddn' in patient_data.columns and patient_data['ddn'].notna().any():
        patient_info.append(['Date de Naissance', patient_data['ddn'].iloc[0].strftime('%d/%m/%Y')])
    if 'sexe' in patient_data.columns and patient_data['sexe'].notna().any():
        patient_info.append(['Sexe', 'Homme' if patient_data['sexe'].iloc[0] == 1 else 'Femme'])
    
    elements.append(Paragraph("Informations Patient", styles['Heading2']))
    table = Table(patient_info)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,0), 12),
        ('BACKGROUND', (0,1), (-1,-1), colors.lightblue),
        ('GRID', (0,0), (-1,-1), 1, colors.black)
    ]))
    elements.append(table)
    elements.append(Spacer(1, 12))
    
    # Key Metrics
    metrics = [
        ['Métrique', 'Valeur'],
        ['Nombre de visites', len(patient_data)],
        ['Nombre de biopsies', patient_data['dt_biopsie'].notna().sum() if 'dt_biopsie' in patient_data.columns else 0],
        ['DSA Présent', 'Oui' if 'presence_dsa' in patient_data.columns and patient_data['presence_dsa'].eq(1).any() else 'Non'],
        ['Jours post-Tx', f"{(datetime.now() - patient_data['dt_transp'].iloc[0]).days}j" if 'dt_transp' in patient_data.columns and patient_data['dt_transp'].notna().any() else 'N/A']
    ]
    
    elements.append(Paragraph("Métriques Clés", styles['Heading2']))
    table = Table(metrics)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.grey),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,0), 12),
        ('BACKGROUND', (0,1), (-1,-1), colors.lightblue),
        ('GRID', (0,0), (-1,-1), 1, colors.black)
    ]))
    elements.append(table)
    elements.append(Spacer(1, 12))
    
    # Include Plots
    for plot_name, fig in plots.items():
        if fig:
            elements.append(Paragraph(plot_name, styles['Heading2']))
            # Convert Plotly figure to image
            img_buffer = io.BytesIO()
            fig.write_image(img_buffer, format='png', width=600, height=400)
            img_buffer.seek(0)
            img = PILImage.open(img_buffer)
            elements.append(Image(img_buffer, width=500, height=333))
            elements.append(Spacer(1, 12))
    
    doc.build(elements)
    buffer.seek(0)
    return buffer

def generate_statistical_insights(patient_data):
    """Génère des insights basés sur des statistiques"""
    insights = []
    if 'cs_cfdna_percent' in patient_data.columns:
        mean_cfdna = patient_data['cs_cfdna_percent'].mean()
        trend = "en augmentation" if patient_data['cs_cfdna_percent'].diff().mean() > 0 else "en diminution ou stable"
        insights.append(f"**cfDNA**: Moyenne = {mean_cfdna:.2f}%, tendance {trend}.")
    
    if 'score_rejet' in patient_data.columns:
        max_rejet = patient_data['score_rejet'].max()
        if max_rejet > 50:
            insights.append(f"**Risque de Rejet**: Score maximal = {max_rejet:.2f}%. Risque élevé.")
    
    if 'creat' in patient_data.columns:
        recent_creat = patient_data['creat'].iloc[-1] if not patient_data['creat'].empty else None
        if recent_creat and recent_creat > 150:
            insights.append(f"**Créatinine**: Valeur récente = {recent_creat:.2f} µmol/L. Élévation.")
    
    if 'presence_dsa' in patient_data.columns and patient_data['presence_dsa'].eq(1).any():
        insights.append("**DSA**: Anticorps détectés. Surveillance recommandée.")
    
    if 'bk_virus' in patient_data.columns and patient_data['bk_virus'].eq(1).any():
        result_bk = patient_data['resultat_bk'].iloc[-1] if 'resultat_bk' in patient_data.columns else None
        if result_bk in [2, 3]:
            insights.append(f"**BK Virus**: PCR positive ({'quantifiable' if result_bk == 2 else 'non quantifiable'}). Surveillance virale nécessaire.")
    
    if 'cancer' in patient_data.columns:
        if patient_data['cancer___3'].eq(1).any():
            insights.append("**Cancer Actif**: Présence de cancer actif détectée. Suivi oncologique recommandé.")
    
    return "\n\n".join(insights) if insights else "Aucune donnée pour insights."

def calculate_risk_score(patient_data):
    """Calcule un score de risque basé sur les biomarqueurs et les données cliniques"""
    risk_score = 0
    if 'cs_cfdna_percent' in patient_data.columns:
        if patient_data['cs_cfdna_percent'].max() > 1:
            risk_score += 30
    if 'score_rejet' in patient_data.columns:
        risk_score += patient_data['score_rejet'].max() * 0.5
    if 'creat' in patient_data.columns:
        if patient_data['creat'].max() > 150:
            risk_score += 20
    if 'presence_dsa' in patient_data.columns and patient_data['presence_dsa'].eq(1).any():
        risk_score += 20
    if 'resultat_biopsie___1' in patient_data.columns and patient_data['resultat_biopsie___1'].eq(1).any():
        risk_score += 30
    risk_score = min(risk_score, 100)
    risk_level = "Faible" if risk_score < 30 else "Modéré" if risk_score < 60 else "Élevé"
    return risk_score, risk_level

def main():
    st.title("🧬 NephroTrack: Advanced cfDNA Monitoring Dashboard")
    st.markdown("Un outil clinique avancé pour le suivi des patients transplantés rénaux, intégrant des analyses cfDNA, DSA, et scores de Banff.", unsafe_allow_html=True)
    st.markdown("---")

    # Simulate user authentication (placeholder for hospital integration)
    st.sidebar.header("Authentification")
    user = st.sidebar.text_input("Utilisateur", "clinician@example.com")
    if not user:
        st.error("Veuillez vous authentifier.")
        return

    st.sidebar.header("Configuration")
    
    uploaded_file = st.sidebar.file_uploader(
        "Uploader le dataset CSV (séparateur ';')", 
        type=['csv'],
        help="Le fichier doit contenir les colonnes définies dans le codebook REDCap."
    )

    with st.spinner("Chargement des données..."):
        df = load_data(uploaded_file)

    if df is None:
        st.warning("⚠️ Aucun dataset chargé.")
        return

    st.sidebar.success(f"✅ {len(df)} enregistrements, {len(df['record_id'].unique())} patients")
    
    patients = sorted(df['record_id'].unique())
    selected_patients = st.sidebar.multiselect(
        "Sélectionner les patients",
        patients,
        default=[patients[0]] if patients else None,
        help="Choisissez un ou plusieurs patients pour l'analyse."
    )
    
    if not selected_patients:
        st.error("❌ Sélectionnez au moins un patient.")
        return
    
    min_date = df['dt_visite'].min().date() if 'dt_visite' in df else datetime.now().date()
    max_date = df['dt_visite'].max().date() if 'dt_visite' in df else datetime.now().date()
    date_range = st.sidebar.date_input("Filtrer par dates", [min_date, max_date], help="Sélectionnez une plage de dates pour filtrer les données.")
    
    selected_patient = selected_patients[0]
    patient_data = get_patient_timeline(df, selected_patient)
    if patient_data is None or patient_data.empty:
        st.error(f"❌ Aucune donnée pour le patient {selected_patient}")
        return
    
    if len(date_range) == 2 and date_range[0] and date_range[1]:
        patient_data = patient_data[
            (patient_data['dt_visite'] >= pd.to_datetime(date_range[0])) & 
            (patient_data['dt_visite'] <= pd.to_datetime(date_range[1]))
        ]

    # Patient Summary Card
    st.header(f"Patient {selected_patient} - Résumé Clinique")
    st.markdown('<div class="patient-card">', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Visites", len(patient_data))
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        biopsies = patient_data['dt_biopsie'].notna().sum() if 'dt_biopsie' in patient_data.columns else 0
        st.metric("Biopsies", biopsies)
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        dsa = 'Oui' if 'presence_dsa' in patient_data.columns and patient_data['presence_dsa'].eq(1).any() else 'Non'
        st.metric("DSA", dsa)
        st.markdown('</div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        risk_score, risk_level = calculate_risk_score(patient_data)
        st.metric("Score de Risque", f"{risk_score:.0f}% ({risk_level})")
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Generate Plots
    plots = {
        "Évolution des Biomarqueurs": create_biomarker_plot(patient_data),
        "Évolution Combinée des Biomarqueurs": create_combined_biomarker_plot(patient_data),
        "Évolution 3D des Biomarqueurs": create_3d_biomarker_plot(patient_data),
        "Statut de Rejet vs cfDNA": create_status_scatter(patient_data),
        "Scores de Banff (Radar)": create_banff_radar(patient_data, 0),
        "Évolution des Scores de Banff": create_banff_evolution(patient_data),
        "Heatmap des Scores Banff": create_banff_heatmap(patient_data),
        "Chronologie du Parcours Patient": create_patient_timeline(patient_data),
        "Évolution des MFI des DSA": create_dsa_plot(patient_data),
        "Flux des Traitements": create_treatment_sankey(patient_data),
        "Caractéristiques de la Transplantation": create_transplant_characteristics(df, selected_patient),
        "Chronologie des Immunosuppresseurs": create_immunosuppression_timeline(patient_data),
        "Évolution des MFI par Sérotype DSA": create_dsa_serotype_plot(patient_data)
    }

    # Export Options
    st.sidebar.markdown("---")
    st.sidebar.header("Exportation")
    if st.sidebar.button("Générer Rapport PDF"):
        pdf_buffer = generate_pdf_report(patient_data, selected_patient, plots)
        st.sidebar.download_button(
            label="Télécharger Rapport PDF",
            data=pdf_buffer,
            file_name=f"rapport_clinique_{selected_patient}.pdf",
            mime="application/pdf"
        )
    if st.sidebar.button("Exporter Données CSV"):
        csv = patient_data.to_csv(index=False, sep=";")
        st.sidebar.download_button(
            label="Télécharger CSV",
            data=csv,
            file_name=f"patient_{selected_patient}_data.csv",
            mime="text/csv"
        )

    st.sidebar.markdown("---")
    st.sidebar.header("Guide d'Utilisation")
    with st.sidebar.expander("Guide"):
        st.markdown("""
        **Guide d'Utilisation :**
        - **Upload** : Chargez un fichier CSV avec séparateur ';'.
        - **Sélection** : Choisissez un ou plusieurs patients et une plage de dates.
        - **Visualisations** : Explorez les onglets pour des analyses détaillées.
        - **Export** : Téléchargez un rapport PDF ou les données en CSV.
        - **Insights** : Consultez les analyses automatiques et le score de risque.
        """)

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10, tab11 = st.tabs([
        "📈 Biomarqueurs",
        "🎯 Statuts Rejet",
        "🔬 Scores Banff",
        "📊 Évolution Banff",
        "📋 Données",
        "⏳ Timeline",
        "🧬 DSA",
        "💊 Traitements",
        "🌟 Tx Caract.",
        "🤖 Insights",
        "📊 Population"
    ])

    with tab1:
        st.subheader("Évolution des Biomarqueurs (2D & 3D)")
        if plots["Évolution des Biomarqueurs"]:
            st.plotly_chart(plots["Évolution des Biomarqueurs"], use_container_width=True)
        if plots["Évolution Combinée des Biomarqueurs"]:
            st.plotly_chart(plots["Évolution Combinée des Biomarqueurs"], use_container_width=True)
        if plots["Évolution 3D des Biomarqueurs"]:
            st.plotly_chart(plots["Évolution 3D des Biomarqueurs"], use_container_width=True)

    with tab2:
        st.subheader("Statuts de Rejet et Traitements")
        if plots["Statut de Rejet vs cfDNA"]:
            st.plotly_chart(plots["Statut de Rejet vs cfDNA"], use_container_width=True)
        
        st.subheader("Résumé des Statuts")
        status_cols = [col for col in patient_data.columns if col.startswith('resultat_biopsie_')]
        if status_cols or 'status_rejet' in patient_data.columns:
            display_cols = ['dt_visite', 'status_rejet', 'biopsie_commentaire'] + status_cols
            st.dataframe(patient_data[display_cols], use_container_width=True)

    with tab3:
        st.subheader("Scores Banff par Visite (Radar)")
        if len(patient_data) > 1:
            visit_options = [f"Visite {i+1} ({row['dt_visite'].strftime('%d/%m/%Y') if pd.notna(row['dt_visite']) else 'Inconnue'})" 
                             for i, (_, row) in enumerate(patient_data.iterrows())]
            selected_visit = st.selectbox("Sélectionner la visite", visit_options)
            visit_idx = int(selected_visit.split()[1]) - 1
        else:
            visit_idx = 0
        fig_radar = create_banff_radar(patient_data, visit_idx)
        if fig_radar:
            st.plotly_chart(fig_radar, use_container_width=True)

    with tab4:
        st.subheader("Évolution et Heatmap des Scores Banff")
        if plots["Évolution des Scores de Banff"]:
            st.plotly_chart(plots["Évolution des Scores de Banff"], use_container_width=True)
        if plots["Heatmap des Scores Banff"]:
            st.plotly_chart(plots["Heatmap des Scores Banff"], use_container_width=True)

    with tab5:
        st.subheader("Données Détaillées")
        st.dataframe(patient_data, use_container_width=True)

    with tab6:
        st.subheader("Chronologie du Parcours Patient")
        if plots["Chronologie du Parcours Patient"]:
            st.plotly_chart(plots["Chronologie du Parcours Patient"], use_container_width=True)

    with tab7:
        st.subheader("Analyse des DSA")
        if plots["Évolution des MFI des DSA"]:
            st.plotly_chart(plots["Évolution des MFI des DSA"], use_container_width=True)
        if plots["Évolution des MFI par Sérotype DSA"]:
            st.plotly_chart(plots["Évolution des MFI par Sérotype DSA"], use_container_width=True)

    with tab8:
        st.subheader("Traitements et Immunosuppression")
        if plots["Flux des Traitements"]:
            st.plotly_chart(plots["Flux des Traitements"], use_container_width=True)
        if plots["Chronologie des Immunosuppresseurs"]:
            st.plotly_chart(plots["Chronologie des Immunosuppresseurs"], use_container_width=True)

    with tab9:
        st.subheader("Caractéristiques de la Transplantation")
        if plots["Caractéristiques de la Transplantation"]:
            st.plotly_chart(plots["Caractéristiques de la Transplantation"], use_container_width=True)

    with tab10:
        st.subheader("Insights Statistiques")
        insights = generate_statistical_insights(patient_data)
        st.markdown(insights)
        
        st.subheader("Score de Risque")
        risk_score, risk_level = calculate_risk_score(patient_data)
        st.markdown(f"""
        <div class="metric-card">
            <h3>Score de Risque: {risk_score:.0f}%</h3>
            <p>Niveau: <b>{risk_level}</b></p>
            <p class='help-text'>Basé sur cfDNA, score de rejet, créatinine, DSA, et résultats de biopsie.</p>
        </div>
        """, unsafe_allow_html=True)

    with tab11:
        st.subheader("Analyse de la Population")
        biomarkers = ['cs_cfdna_percent', 'creat', 'rapport_protcreat', 'egfr_calculated_auto']
        for biomarker in biomarkers:
            fig = create_violin_plot(df, biomarker)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

    if len(selected_patients) > 1:
        st.header("Comparaison Multi-Patients")
        comp_fig = go.Figure()
        for pat in selected_patients:
            pat_data = get_patient_timeline(df, pat)
            if pat_data is not None and 'cs_cfdna_percent' in pat_data.columns:
                comp_fig.add_trace(
                    go.Scatter(
                        x=pat_data['dt_visite'],
                        y=pd.to_numeric(pat_data['cs_cfdna_percent'], errors='coerce'),
                        mode='lines+markers',
                        name=f"Patient {pat}"
                    )
                )
        comp_fig.update_layout(
            title="Comparaison cfDNA des Patients",
            xaxis_title="Date",
            yaxis_title="cfDNA (%)",
            template="plotly_white",
            hovermode="x unified",
            plot_bgcolor="#ffffff",
            paper_bgcolor="#e6f0fa"
        )
        if comp_fig.data:
            st.plotly_chart(comp_fig, use_container_width=True)

if __name__ == "__main__":
    main()