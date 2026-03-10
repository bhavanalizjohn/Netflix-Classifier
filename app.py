import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from textblob import TextBlob

# Set Page Configuration
st.set_page_config(
    page_title="Netflix Dataset Explorer & Classifier",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Styling (Vanilla CSS) ---
st.markdown(
    """
    <style>
    /* Main Background & Text Colors */
    .stApp {
        background-color: #f8f9fa;
        color: #2b2b2b;
        font-family: 'Inter', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #E50914;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #141414;
        color: #ffffff;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label {
        color: #ffffff;
    }
    
    /* Metrics */
    div[data-testid="stMetricLabel"] {
        color: #2b2b2b !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #E50914 !important;
        font-size: 2.5rem !important;
        font-weight: bold;
    }
    
    /* Cards/Containers */
    .st-emotion-cache-1wivap2 {
        background-color: white;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        padding: 20px;
        margin-bottom: 20px;
    }

    /* Primary Buttons */
    .stButton>button {
        background-color: #E50914;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #F40612;
        box-shadow: 0 4px 12px rgba(229, 9, 20, 0.3);
        transform: translateY(-2px);
    }
    
    /* Input Fields */
    .stTextInput>div>div>input,
    .stTextArea>div>div>textarea {
        border-radius: 8px;
        border: 1px solid #ccc;
        padding: 10px;
    }
    .stTextInput>div>div>input:focus,
    .stTextArea>div>div>textarea:focus {
        border-color: #E50914;
        box-shadow: 0 0 0 1px #E50914;
    }
    
    /* Subtitle text */
    .subtitle {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Data Loading ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Netflix_movies_and_tv_shows_clustering.csv")
        df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
        df["year_added"] = df["date_added"].dt.year
        df["month_added"] = df["date_added"].dt.month
        return df
    except Exception:
        return None

df = load_data()

# Check if data loaded successfully
if df is None:
    st.error("Failed to load `Netflix_movies_and_tv_shows_clustering.csv`. Please ensure the dataset exists in the same directory.")
    st.stop()

# --- Sidebar Navigation ---
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg",
    width=150
)
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    [
        "About",
        "Overview Dashboard",
        "Content Analytics",
        "Synopsis Sentiment Classifier",
        "ML Type Classifier"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("Built with Streamlit, Pandas, and TextBlob.")

with st.sidebar.expander("Netflix Rating Guide"):
    st.markdown("""
    **TV-MA** – Mature Audience Only  
    **TV-14** – Suitable for ages 14 and above  
    **TV-PG** – Parental Guidance suggested  
    **R** – Restricted, usually 17+ unless accompanied  
    **PG-13** – Parents strongly cautioned, under 13 may be unsuitable  
    **TV-Y** – Suitable for all children  
    **TV-Y7** – Suitable for children age 7 and above  
    **PG** – Parental Guidance suggested  
    **TV-G** – General audience  
    **NR** – Not Rated  
    **G** – General audience, suitable for all ages  
    **TV-Y7-FV** – TV-Y7 with fantasy violence  
    **UR** – Unrated  
    **NC-17** – No one 17 and under admitted
    """)

# --- Functions for NLP ---
def get_sentiment(text):
    """
    Returns sentiment classification using TextBlob.
    - Polarity > 0.1 -> Positive
    - Polarity < -0.1 -> Negative
    - Else -> Neutral
    """
    analysis = TextBlob(str(text))
    polarity = analysis.sentiment.polarity

    if polarity > 0.1:
        return "Positive", "😊", polarity
    elif polarity < -0.1:
        return "Negative", "😔", polarity
    else:
        return "Neutral", "😐", polarity

# --- PAGE 1: About ---
if page == "About":
    st.markdown("<h1>Netflix Content Analysis & Sentiment Classifier</h1>", unsafe_allow_html=True)
    st.markdown("### About This Project")

    st.markdown("""
    This project is an interactive **Netflix Content Analysis Dashboard** created to help users understand Netflix data in a simple and visual way.

    Here, we explore Netflix movies and TV shows using summary statistics, charts, sentiment analysis, and machine learning tools.

    The dashboard includes:
    - **Overview Dashboard** to show key statistics and recent additions
    - **Content Analytics** to explore countries, ratings, and genres
    - **Synopsis Sentiment Classifier** to check whether a description is positive, negative, or neutral
    - **ML Type Classifier** to predict whether content is a **Movie** or **TV Show**

    This project demonstrates the use of **data analysis, visualization, natural language processing, and machine learning** using **Streamlit, Pandas, Plotly, and TextBlob**.
    """)

# --- PAGE 2: Overview Dashboard ---
elif page == "Overview Dashboard":
    st.markdown(
        "<p class='subtitle'>Explore insights from the Netflix dataset and predict sentiment of show descriptions using NLP.</p>",
        unsafe_allow_html=True
    )
    st.markdown("### 📊 Platform Overview")

    # KPIs with visible titles
    num_movies = len(df[df["type"] == "Movie"])
    num_shows = len(df[df["type"] == "TV Show"])
    num_directors = df["director"].dropna().str.split(",").explode().str.strip().nunique()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**Total Titles**")
        st.markdown(f"<h2 style='color:#E50914;'>{len(df):,}</h2>", unsafe_allow_html=True)

    with col2:
        st.markdown("**Movies**")
        st.markdown(f"<h2 style='color:#E50914;'>{num_movies:,}</h2>", unsafe_allow_html=True)

    with col3:
        st.markdown("**TV Shows**")
        st.markdown(f"<h2 style='color:#E50914;'>{num_shows:,}</h2>", unsafe_allow_html=True)

    with col4:
        st.markdown("**Unique Directors**")
        st.markdown(f"<h2 style='color:#E50914;'>{num_directors:,}</h2>", unsafe_allow_html=True)

    st.markdown("---")

    col_v1, col_v2 = st.columns(2)

    with col_v1:
        type_counts = df["type"].value_counts().reset_index()
        type_counts.columns = ["Type", "Count"]
        fig_type = px.pie(
            type_counts,
            values="Count",
            names="Type",
            title="Content Type Distribution",
            color="Type",
            color_discrete_map={"Movie": "#E50914", "TV Show": "#221f1f"},
        )
        st.plotly_chart(fig_type, use_container_width=True)

    with col_v2:
        trend_df = df.dropna(subset=["year_added"])
        trend_counts = (
            trend_df["year_added"]
            .value_counts()
            .reset_index()
            .sort_values("year_added")
        )
        fig_trend = px.line(
            trend_counts,
            x="year_added",
            y="count",
            title="Content Added Over Time",
            markers=True,
            line_shape="spline",
        )
        fig_trend.update_traces(line_color="#E50914")
        st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("### 📋 Recent Additions")

    recent_df = (
        df[["title", "type", "country", "release_year", "date_added"]]
        .sort_values("date_added", ascending=False)
        .head(10)
        .copy()
    )

    recent_df["title"] = recent_df["title"].astype(str).str.title()
    recent_df["type"] = recent_df["type"].astype(str).replace("TV Show", "Tv Show").str.title()
    recent_df["type"] = recent_df["type"].replace("Tv Show", "TV Show")
    recent_df["country"] = recent_df["country"].where(recent_df["country"].notna(), "None")
    recent_df["country"] = recent_df["country"].astype(str).apply(
        lambda x: "None" if x == "None" else x.title()
    )

    recent_df.columns = ["Title", "Type", "Country", "Release Year", "Date Added"]
    recent_df.index.name = "Index"

    st.dataframe(recent_df, use_container_width=True)

# --- PAGE 3: Content Analytics ---
elif page == "Content Analytics":
    st.markdown("### 📈 Deep Dive Analytics")

    col_a1, col_a2 = st.columns(2)

    with col_a1:
        countries = df["country"].dropna().str.split(", ").explode()
        top_countries = countries.value_counts().head(10).reset_index()
        top_countries.columns = ["Country", "Count"]

        fig_countries = px.bar(
            top_countries,
            x="Count",
            y="Country",
            orientation="h",
            title="Top 10 Producing Countries",
            color="Count",
            color_continuous_scale="Reds",
        )
        fig_countries.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_countries, use_container_width=True)

    with col_a2:
        rating_counts = df["rating"].value_counts().reset_index()
        rating_counts.columns = ["Rating", "Count"]
        fig_rating = px.bar(
            rating_counts,
            x="Rating",
            y="Count",
            title="Content Rating Distribution",
            color_discrete_sequence=["#E50914"],
        )
        st.plotly_chart(fig_rating, use_container_width=True)

    st.markdown("#### Genre Popularity")
    genres = df["listed_in"].dropna().str.split(", ").explode()
    top_genres = genres.value_counts().head(15).reset_index()
    top_genres.columns = ["Genre", "Count"]

    fig_genres = px.bar(
        top_genres,
        x="Genre",
        y="Count",
        title="Top 15 Genres on Netflix",
        color="Count",
        color_continuous_scale="Reds",
    )
    st.plotly_chart(fig_genres, use_container_width=True)

# --- PAGE 4: NLP Classifier ---
elif page == "Synopsis Sentiment Classifier":
    st.markdown("### 🧠 Synopsis Sentiment Analyzer")
    st.markdown("""
    This tool uses natural language processing (TextBlob) to analyze the sentiment of a show or movie's description.
    It determines if the tone of the synopsis is generally positive, negative, or neutral.
    """)

    with st.container():
        st.markdown("#### Try it with existing Netflix content:")

        if "sample_titles" not in st.session_state:
            st.session_state.sample_titles = df["title"].dropna().sample(20).tolist()

        sample_titles = st.session_state.sample_titles
        selected_title = st.selectbox(
            "Select a title from the dataset:",
            ["-- Custom Input --"] + sample_titles,
            key="sentiment_select"
        )

        if selected_title != "-- Custom Input --":
            synopsis = df[df["title"] == selected_title]["description"].iloc[0]
            st.info(f"**{selected_title} Synopsis:**\n\n{synopsis}")
            text_to_analyze = synopsis
        else:
            text_to_analyze = st.text_area(
                "Or type/paste your own custom summary here:",
                height=150,
                placeholder="The story follows a young hero who unexpectedly discovers..."
            )

        if st.button("Analyze Sentiment"):
            if text_to_analyze:
                with st.spinner("Analyzing text..."):
                    sentiment, emoji, polarity = get_sentiment(text_to_analyze)

                    st.markdown("---")
                    st.markdown("### Analysis Results")

                    res_col1, res_col2 = st.columns(2)

                    with res_col1:
                        color = (
                            "#4CAF50" if sentiment == "Positive"
                            else "#F44336" if sentiment == "Negative"
                            else "#9E9E9E"
                        )
                        st.markdown(
                            f"""
                            <div style='background-color: {color}20; border: 1px solid {color}; border-radius: 8px; padding: 20px; text-align: center;'>
                                <h2 style='color: {color}; margin: 0;'>{sentiment} {emoji}</h2>
                                <p style='margin-top: 5px;'>Predicted Mood</p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    with res_col2:
                        fig_gauge = go.Figure(
                            go.Indicator(
                                mode="gauge+number",
                                value=polarity,
                                domain={"x": [0, 1], "y": [0, 1]},
                                title={"text": "Polarity Score (-1 to 1)"},
                                gauge={
                                    "axis": {"range": [-1, 1], "tickwidth": 1, "tickcolor": "darkblue"},
                                    "bar": {"color": "#2b2b2b"},
                                    "steps": [
                                        {"range": [-1, -0.1], "color": "#FFCDD2"},
                                        {"range": [-0.1, 0.1], "color": "#E0E0E0"},
                                        {"range": [0.1, 1], "color": "#C8E6C9"},
                                    ],
                                },
                            )
                        )
                        fig_gauge.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_gauge, use_container_width=True)
            else:
                st.warning("Please provide some text to analyze.")

# --- PAGE 5: ML Type Classifier ---
elif page == "ML Type Classifier":
    import joblib
    import matplotlib.pyplot as plt

    st.markdown("### 🤖 Netflix Type Classifier Predictor")
    st.markdown("""
    Upload a Netflix-styled CSV to have an ML model predict if the content type is a `Movie` or `TV Show`.
    """)

    try:
        model = joblib.load("models/netflix_classifier.pkl")
        model_columns = joblib.load("model_columns.pkl")
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure 'netflix_classifier.pkl' and 'model_columns.pkl' exist in the directory.")
        st.stop()

    uploaded_file = st.file_uploader("Upload Netflix CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df_incoming = pd.read_csv(uploaded_file)

            drop_cols = ["show_id", "title", "description"]
            drop_cols = [col for col in drop_cols if col in df_incoming.columns]

            X = df_incoming.drop(drop_cols + ["type"], axis=1, errors="ignore")
            X = pd.get_dummies(X, drop_first=True)

            for col in model_columns:
                if col not in X.columns:
                    X[col] = 0

            X = X[model_columns]
            prediction = model.predict(X)

            df_incoming["Predicted_Type"] = prediction

            st.markdown("#### 📊 Predictions Table")
            st.dataframe(df_incoming[["Predicted_Type"]], use_container_width=True)

            st.markdown("#### Prediction Distribution")
            counts = df_incoming["Predicted_Type"].value_counts()

            fig, ax = plt.subplots(figsize=(8, 4))
            counts.plot(kind="bar", ax=ax, color=["#E50914", "#2b2b2b"])
            ax.set_xlabel("Content Type")
            ax.set_ylabel("Count")
            ax.set_title("Distribution of Predicted Netflix Content Types")

            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error processing the file: {e}")