import streamlit as st
import pandas as pd
import numpy as np
import datetime as dt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Customer Cohort & RFM Segment Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: transparent;
    }
    ::-webkit-scrollbar-thumb {
        background: #10b981;
        border-radius: 4px;
    }
    
    /* Adaptive Hero Banner Header */
    .hero-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(99, 102, 241, 0.12) 50%, rgba(236, 72, 153, 0.08) 100%);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 20px;
        padding: 32px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.1);
    }
    
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #10b981;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #059669 0%, #6366f1 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
        letter-spacing: -0.02em;
    }
    
    .hero-subtitle {
        color: var(--text-color);
        opacity: 0.85;
        font-size: 0.95rem;
        margin-bottom: 0;
        max-width: 800px;
        line-height: 1.6;
    }

    /* Adaptive Metric Cards Grid */
    .metric-card {
        background: var(--secondary-background-color, rgba(15, 23, 42, 0.05));
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 16px;
        padding: 22px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        color: var(--text-color);
    }
    .metric-card:hover {
        border-color: rgba(52, 211, 153, 0.5);
        transform: translateY(-3px);
        box-shadow: 0 12px 24px -10px rgba(16, 185, 129, 0.2);
    }
    .metric-icon {
        font-size: 1.4rem;
        margin-bottom: 8px;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.75;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: var(--text-color);
        letter-spacing: -0.02em;
    }
    .metric-subtext {
        font-size: 0.78rem;
        color: #10b981;
        margin-top: 6px;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 4px;
    }

    /* Adaptive Action Playbook Cards */
    .action-card {
        background: var(--secondary-background-color, rgba(15, 23, 42, 0.05));
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
        border: 1px solid rgba(128, 128, 128, 0.15);
        transition: all 0.2s ease;
        color: var(--text-color);
    }
    .action-card:hover {
        border-color: rgba(129, 140, 248, 0.4);
    }
    .action-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
    }
    .action-title {
        font-weight: 700;
        font-size: 0.95rem;
    }
    .action-badge {
        font-size: 0.7rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 6px;
        text-transform: uppercase;
    }
    .action-desc {
        font-size: 0.85rem;
        opacity: 0.85;
        line-height: 1.5;
    }

    /* Tab Customizations */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: var(--secondary-background-color, rgba(15, 23, 42, 0.05));
        padding: 8px;
        border-radius: 16px;
        border: 1px solid rgba(128, 128, 128, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        padding: 10px 22px;
        font-weight: 600;
        font-size: 0.88rem;
        color: var(--text-color);
        opacity: 0.7;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        color: #ffffff !important;
        opacity: 1 !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def generate_synthetic_data(num_records=7500):
    np.random.seed(42)
    start_date = dt.datetime(2025, 1, 1)
    end_date = dt.datetime(2026, 6, 30)

    customer_ids = [f"CUST-{i:04d}" for i in range(1, 501)]
    dates = [start_date + dt.timedelta(days=int(np.random.randint(0, (end_date - start_date).days))) for _ in range(num_records)]

    df = pd.DataFrame({
        'InvoiceNo': [f"INV-{10000 + i}" for i in range(num_records)],
        'CustomerID': np.random.choice(customer_ids, num_records),
        'InvoiceDate': dates,
        'Quantity': np.random.randint(1, 15, num_records),
        'UnitPrice': np.round(np.random.uniform(10.0, 220.0, num_records), 2)
    })
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    return df


def calculate_rfm(df, reference_date):
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'InvoiceNo': 'nunique',
        'TotalAmount': 'sum'
    }).reset_index()

    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    rfm['Recency'] = rfm['Recency'].apply(lambda x: 1 if x <= 0 else x)
    rfm['Monetary'] = rfm['Monetary'].apply(lambda x: 0.01 if x <= 0 else x)
    return rfm


def run_kmeans(rfm_df, n_clusters=4):
    rfm_log = np.log1p(rfm_df[['Recency', 'Frequency', 'Monetary']])

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(rfm_scaled)

    rfm_result = rfm_df.copy()
    rfm_result['Cluster'] = clusters

    summary = rfm_result.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean'
    })

    # Scoring formula for segment ranking
    summary['Score'] = (summary['Frequency'] * 0.4 + summary['Monetary'] * 0.5) - (summary['Recency'] * 0.1)
    sorted_clusters = summary.sort_values(by='Score', ascending=False).index.tolist()

    label_map = {}
    default_names = [
        "🥇 Juara / Pelanggan Utama", 
        "⭐ Pelanggan Loyal", 
        "⚠️ Berisiko Churn", 
        "💤 Hibernasi", 
        "🌱 Peluang Baru", 
        "📉 Potensi Churn Tinggi"
    ]
    for idx, c in enumerate(sorted_clusters):
        label_map[c] = default_names[idx] if idx < len(default_names) else f"Segmen {idx+1}"

    rfm_result['Segment'] = rfm_result['Cluster'].map(label_map)
    return rfm_result


def calculate_cohort_matrix(df):
    df_cohort = df.copy()
    df_cohort['InvoiceMonth'] = df_cohort['InvoiceDate'].dt.to_period('M')
    df_cohort['CohortMonth'] = df_cohort.groupby('CustomerID')['InvoiceDate'].transform('min').dt.to_period('M')

    cohort_group = df_cohort.groupby(['CohortMonth', 'InvoiceMonth'])
    cohort_data = cohort_group.agg({'CustomerID': 'nunique'}).reset_index()

    cohort_data['CohortIndex'] = (cohort_data['InvoiceMonth'].dt.year - cohort_data['CohortMonth'].dt.year) * 12 + \
                                 (cohort_data['InvoiceMonth'].dt.month - cohort_data['CohortMonth'].dt.month)

    cohort_pivot = cohort_data.pivot(index='CohortMonth', columns='CohortIndex', values='CustomerID')
    cohort_size = cohort_pivot.iloc[:, 0]
    retention_matrix = cohort_pivot.divide(cohort_size, axis=0) * 100

    return cohort_pivot, retention_matrix, cohort_size


def main():
    # Sidebar Controls
    with st.sidebar:
        st.markdown("<h2 style='font-size:1.2rem; font-weight:800; color:#34d399;'>⚡ Panel Kontrol</h2>", unsafe_allow_html=True)
        st.caption("Sesuaikan parameter dataset & model segmentasi.")
        st.markdown("---")

        st.subheader("📂 Sumber Data")
        uploaded_file = st.file_uploader("Unggah Log CSV Kustom", type=["csv"])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
            if 'TotalAmount' not in df.columns and ('Quantity' in df.columns and 'UnitPrice' in df.columns):
                df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
            st.success("Dataset Kustom Berhasil Dimuat!")
        else:
            st.caption("⚡ Menggunakan data transaksi e-commerce simulasi (7.500+ data).")
            df = generate_synthetic_data()

        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("⚙️ Model Segmentasi")
        num_clusters = st.slider("Jumlah Segmen Target (K-Means)", min_value=3, max_value=6, value=4)
        
        st.markdown("---")
        st.markdown("""
        <div style="font-size:0.78rem; color:#64748b; line-height:1.6;">
            <b>Pengembang:</b> Muhammad Riyadhi<br>
            <b>Teknologi:</b> Python, Streamlit, Pandas, Scikit-Learn, Plotly
        </div>
        """, unsafe_allow_html=True)

    # Hero Banner Header
    st.markdown("""
        <div class="hero-banner">
            <div class="hero-pill">
                <span style="height:6px; width:6px; background:#34d399; border-radius:50%; display:inline-block;"></span>
                Enterprise Intelligence Suite v2.5
            </div>
            <h1 class="hero-title">Analisis Kohort & Segmen RFM Pelanggan</h1>
            <p class="hero-subtitle">
                Peta panas retensi pelanggan interaktif dan segmentasi perilaku berbasis machine learning untuk meningkatkan pembelian ulang dan menekan tingkat churn.
            </p>
        </div>
    """, unsafe_allow_html=True)

    max_date = df['InvoiceDate'].max() + dt.timedelta(days=1)
    rfm = calculate_rfm(df, max_date)
    rfm_segmented = run_kmeans(rfm, n_clusters=num_clusters)

    tot_revenue = df['TotalAmount'].sum()
    tot_cust = df['CustomerID'].nunique()
    avg_orders = df.groupby('CustomerID')['InvoiceNo'].nunique().mean()
    repeat_rate = (df.groupby('CustomerID')['InvoiceNo'].nunique() > 1).mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">💰</div>
                <div class="metric-label">Total Pendapatan Kotor</div>
                <div class="metric-value">${tot_revenue:,.2f}</div>
                <div class="metric-subtext">Dari {len(df):,} total pesanan</div>
            </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">👥</div>
                <div class="metric-label">Total Pelanggan Unik</div>
                <div class="metric-value">{tot_cust:,}</div>
                <div class="metric-subtext">Pengguna aktif dalam kohort</div>
            </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">📦</div>
                <div class="metric-label">Rata-rata Pesanan / Pengguna</div>
                <div class="metric-value">{avg_orders:.2f}</div>
                <div class="metric-subtext">Indikator frekuensi transaksi</div>
            </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">🔄</div>
                <div class="metric-label">Tingkat Pembelian Berulang</div>
                <div class="metric-value">{repeat_rate:.1f}%</div>
                <div class="metric-subtext">Sinyal loyalitas pelanggan</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "📊 Matriks Retensi Kohort", 
        "🎯 Ruang 3D RFM & Klaster K-Means", 
        "📋 Data Segmen Pelanggan"
    ])

    with tab1:
        st.markdown("<h3 style='font-weight:700;'>📈 Matriks Retensi Pelanggan Bulanan (%)</h3>", unsafe_allow_html=True)
        st.caption("Melacak persentase pelanggan yang kembali bertransaksi pada bulan-bulan berikutnya setelah transaksi pertama.")

        cohort_pivot, retention_matrix, cohort_size = calculate_cohort_matrix(df)
        retention_matrix.index = retention_matrix.index.astype(str)

        fig_cohort = px.imshow(
            retention_matrix,
            labels=dict(x="Bulan Setelah Akuisisi (M+N)", y="Kohort Akuisisi", color="Retensi %"),
            x=[f"Bulan {col}" for col in retention_matrix.columns],
            y=retention_matrix.index,
            color_continuous_scale="Viridis",
            text_auto=".1f",
            aspect="auto"
        )
        fig_cohort.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Plus Jakarta Sans'),
            height=480,
            margin=dict(l=10, r=10, t=20, b=20)
        )
        st.plotly_chart(fig_cohort, use_container_width=True)

        st.markdown("<h4 style='font-weight:700; margin-top:24px;'>📉 Kurva Penurunan Rata-rata Retensi</h4>", unsafe_allow_html=True)
        avg_retention = retention_matrix.mean(axis=0)
        
        fig_decay = go.Figure()
        fig_decay.add_trace(go.Scatter(
            x=[f"Bulan {i}" for i in avg_retention.index],
            y=avg_retention.values,
            mode='lines+markers',
            name='Rata-rata Retensi',
            line=dict(color='#10b981', width=3),
            marker=dict(size=8, color='#059669')
        ))
        fig_decay.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Plus Jakarta Sans'),
            xaxis=dict(gridcolor='rgba(128,128,128,0.2)'),
            yaxis=dict(gridcolor='rgba(128,128,128,0.2)', title="Rata-rata Retensi %"),
            height=300,
            margin=dict(l=10, r=10, t=20, b=20)
        )
        st.plotly_chart(fig_decay, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.info("💡 **Insight Retensi Bulan Ke-1:** Penurunan pelanggan di awal umum terjadi pada e-commerce. Fokuskan kampanye *onboarding* pada kohort yang turun di bawah 20%.")
        with col_b:
            st.success("🎯 **Nilai LTV:** Kurva retensi yang stabil di bulan-bulan akhir menunjukkan *product-market fit* yang kuat dan nilai seumur hidup pelanggan (LTV) yang berkelanjutan.")

    with tab2:
        col_left, col_right = st.columns([7, 5])

        with col_left:
            st.markdown("<h3 style='font-weight:700;'>🔮 Ruang Segmentasi RFM 3D</h3>", unsafe_allow_html=True)
            st.caption("Diagram sebar 3D interaktif yang memetakan skor Recency, Frequency, dan Monetary menggunakan algoritma K-Means.")
            
            fig_3d = px.scatter_3d(
                rfm_segmented,
                x='Recency',
                y='Frequency',
                z='Monetary',
                color='Segment',
                opacity=0.88,
                hover_data=['CustomerID'],
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            fig_3d.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Plus Jakarta Sans'),
                scene=dict(
                    xaxis=dict(gridcolor="rgba(128,128,128,0.3)", title="Recency (Hari)"),
                    yaxis=dict(gridcolor="rgba(128,128,128,0.3)", title="Frequency (Transaksi)"),
                    zaxis=dict(gridcolor="rgba(128,128,128,0.3)", title="Monetary ($)")
                ),
                height=530,
                margin=dict(l=0, r=0, b=0, t=10)
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with col_right:
            st.markdown("<h3 style='font-weight:700;'>📊 Proporsi Segmen</h3>", unsafe_allow_html=True)
            segment_counts = rfm_segmented['Segment'].value_counts().reset_index()
            segment_counts.columns = ['Segment', 'Count']

            fig_pie = px.pie(
                segment_counts,
                names='Segment',
                values='Count',
                hole=0.55,
                color_discrete_sequence=px.colors.qualitative.Vivid
            )
            fig_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family='Plus Jakarta Sans'),
                height=260,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            st.markdown("<h4 style='font-weight:700; margin-top:16px;'>🎯 Panduan Strategi Pemasaran</h4>", unsafe_allow_html=True)
            st.markdown("""
                <div class="action-card" style="border-left: 4px solid #10b981;">
                    <div class="action-header">
                        <span class="action-title" style="color:#34d399;">🥇 Juara / Pelanggan Utama</span>
                        <span class="action-badge" style="background:rgba(16,185,129,0.2); color:#34d399;">Prioritas VIP</span>
                    </div>
                    <div class="action-desc">Berikan akses awal ke produk baru, hadiah eksklusif VIP, dan program rujukan (referral).</div>
                </div>
                <div class="action-card" style="border-left: 4px solid #6366f1;">
                    <div class="action-header">
                        <span class="action-title" style="color:#818cf8;">⭐ Pelanggan Loyal</span>
                        <span class="action-badge" style="background:rgba(99,102,241,0.2); color:#818cf8;">Penjualan Silang</span>
                    </div>
                    <div class="action-desc">Ajak bergabung dalam program loyalitas bertingkat dan tawarkan produk premium (cross-sell).</div>
                </div>
                <div class="action-card" style="border-left: 4px solid #f59e0b;">
                    <div class="action-header">
                        <span class="action-title" style="color:#fbbf24;">⚠️ Berisiko Churn</span>
                        <span class="action-badge" style="background:rgba(245,158,11,0.2); color:#fbbf24;">Aktivasi Ulang</span>
                    </div>
                    <div class="action-desc">Kirimkan email re-aktivasi otomatis yang dilengkapi kupon diskon khusus.</div>
                </div>
                <div class="action-card" style="border-left: 4px solid #ec4899;">
                    <div class="action-header">
                        <span class="action-title" style="color:#f472b6;">💤 Hibernasi</span>
                        <span class="action-badge" style="background:rgba(236,72,153,0.2); color:#f472b6;">Pemicu Minat</span>
                    </div>
                    <div class="action-desc">Lakukan interaksi ulang melalui survei berhadiah atau promosi cuci gudang.</div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("<h4 style='font-weight:700; margin-top:24px;'>📊 Rata-rata Metrik per Segmen</h4>", unsafe_allow_html=True)
        seg_summary = rfm_segmented.groupby('Segment').agg({
            'Recency': 'mean',
            'Frequency': 'mean',
            'Monetary': 'mean',
            'CustomerID': 'count'
        }).reset_index()
        seg_summary.columns = ['Segmen', 'Rata-rata Recency (Hari)', 'Rata-rata Frequency (Transaksi)', 'Rata-rata Monetary ($)', 'Jumlah Pelanggan']
        st.dataframe(seg_summary.style.format({
            'Rata-rata Recency (Hari)': '{:.1f}',
            'Rata-rata Frequency (Transaksi)': '{:.1f}',
            'Rata-rata Monetary ($)': '${:,.2f}'
        }), use_container_width=True)

    with tab3:
        st.markdown("<h3 style='font-weight:700;'>📋 Eksplorasi Data Segmen Pelanggan</h3>", unsafe_allow_html=True)
        st.caption("Filter dan unduh daftar pelanggan spesifik per segmen untuk keperluan kampanye pemasaran yang terarah.")

        col_f1, col_f2 = st.columns([3, 1])
        with col_f1:
            selected_segment = st.multiselect(
                "Filter Berdasarkan Segmen:",
                options=rfm_segmented['Segment'].unique(),
                default=rfm_segmented['Segment'].unique()
            )
        with col_f2:
            search_id = st.text_input("🔍 Cari ID Pelanggan:", "")

        filtered_rfm = rfm_segmented[rfm_segmented['Segment'].isin(selected_segment)]
        if search_id:
            filtered_rfm = filtered_rfm[filtered_rfm['CustomerID'].str.contains(search_id, case=False)]

        st.dataframe(
            filtered_rfm[['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Segment']],
            use_container_width=True,
            height=400
        )

        csv_data = filtered_rfm.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Unduh Daftar Pelanggan Tersegmentasi (CSV)",
            data=csv_data,
            file_name="segmented_customers_rfm.csv",
            mime="text/csv"
        )


if __name__ == "__main__":
    main()