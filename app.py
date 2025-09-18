
# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

import kagglehub

# Download latest version
path = kagglehub.dataset_download("allen-institute-for-ai/CORD-19-research-challenge")

print("Path to dataset files:", path)

# =========================
# Load Data
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv", low_memory=False)
    # Clean publish_time column
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['year'] = df['publish_time'].dt.year
    return df

df = load_data()

# =========================
# Streamlit App Layout
# =========================
st.title("📊 CORD-19 Data Explorer")
st.write("Interactive exploration of COVID-19 research papers from the CORD-19 dataset.")

# Show dataset preview
if st.checkbox("Show raw data"):
    st.write(df.head())

# Year Range Selector
years = df['year'].dropna().astype(int)
if len(years) > 0:
    min_year, max_year = years.min(), years.max()
else:
    min_year, max_year = 2015, 2022

year_range = st.slider("Select year range", int(min_year), int(max_year), (2020, 2021))
filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

st.write(f"📌 Showing {len(filtered)} papers between **{year_range[0]}** and **{year_range[1]}**")

# =========================
# Analysis & Visualizations
# =========================

# Publications by Year
st.subheader("Publications by Year")
year_counts = filtered['year'].value_counts().sort_index()
fig, ax = plt.subplots()
ax.bar(year_counts.index, year_counts.values, color="skyblue")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Papers")
ax.set_title("Publications by Year")
st.pyplot(fig)

# Top Journals
st.subheader("Top Journals Publishing COVID-19 Research")
top_journals = filtered['journal'].value_counts().head(10)
fig, ax = plt.subplots()
sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax, palette="viridis")
ax.set_xlabel("Number of Papers")
ax.set_ylabel("Journal")
st.pyplot(fig)

# Word Cloud of Titles
st.subheader("Word Cloud of Paper Titles")
text = " ".join(filtered['title'].dropna())
if text.strip() != "":
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots()
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)
else:
    st.write("No titles available for this selection.")

# Papers by Source
st.subheader("Papers by Source")
top_sources = filtered['source_x'].value_counts().head(10)
st.bar_chart(top_sources)

# Sample of Data
st.subheader("Sample Papers")
st.write(filtered[['title', 'authors', 'journal', 'publish_time']].head(20))
st.write("Data source: [CORD-19 Dataset](https://www.semanticscholar.org/cord19)")  
