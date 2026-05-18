import streamlit as st
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------
st.markdown(
    """
    <style>

    .stApp {
        background-color: #0E1117;
        color: white;
    }

    .title {
        font-size: 50px;
        font-weight: bold;
        text-align: center;
        color: #FF4B4B;
        margin-bottom: 10px;
    }

    .subtitle {
        text-align: center;
        font-size: 20px;
        color: #CCCCCC;
        margin-bottom: 30px;
    }

    .movie-card {
        padding: 20px;
        border-radius: 15px;
        background-color: #1E1E1E;
        margin-bottom: 15px;
        border: 1px solid #333333;
    }

    .stButton > button {
        width: 100%;
        border-radius: 10px;
        background-color: #FF4B4B;
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 10px;
        border: none;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.markdown(
    '<div class="title">🎬 AI Movie Recommendation System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Get Personalized Movie Recommendations Using Machine Learning</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------
@st.cache_data
def load_data():

    movies_data = pd.read_csv("movies.csv")

    selected_features = [
        'genres',
        'keywords',
        'tagline',
        'cast',
        'director'
    ]

    for feature in selected_features:
        movies_data[feature] = movies_data[feature].fillna('')

    combined_features = (
        movies_data['genres'] + ' ' +
        movies_data['keywords'] + ' ' +
        movies_data['tagline'] + ' ' +
        movies_data['cast'] + ' ' +
        movies_data['director']
    )

    vectorizer = TfidfVectorizer()

    feature_vectors = vectorizer.fit_transform(combined_features)

    similarity = cosine_similarity(feature_vectors)

    return movies_data, similarity


movies_data, similarity = load_data()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
st.sidebar.title("⚙️ Settings")

num_recommendations = st.sidebar.slider(
    "Number of Recommendations",
    min_value=5,
    max_value=20,
    value=10
)

search_movie = st.sidebar.text_input(
    "Search Movie",
    placeholder="Type movie name..."
)



# ---------------------------------------------------
# SEARCH FEATURE
# ---------------------------------------------------
if search_movie:

    filtered_movies = movies_data[
        movies_data['title'].str.contains(
            search_movie,
            case=False,
            na=False
        )
    ]

    st.subheader("🔍 Search Results")

    if len(filtered_movies) > 0:

        st.dataframe(
            filtered_movies[['title', 'genres', 'director']].head(10)
        )

    else:
        st.warning("No movies found.")

# ---------------------------------------------------
# RECOMMENDATION FUNCTION
# ---------------------------------------------------
def recommend_movies(movie_name, num_movies=10):

    list_of_all_titles = movies_data['title'].tolist()

    find_close_match = difflib.get_close_matches(
        movie_name,
        list_of_all_titles
    )

    if len(find_close_match) == 0:
        return None

    close_match = find_close_match[0]

    index_of_movie = movies_data[
        movies_data.title == close_match
    ]['index'].values[0]

    similarity_score = list(
        enumerate(similarity[index_of_movie])
    )

    sorted_similar_movies = sorted(
        similarity_score,
        key=lambda x: x[1],
        reverse=True
    )

    recommended_movies = []

    i = 1

    for movie in sorted_similar_movies:

        index = movie[0]

        title_from_index = movies_data[
            movies_data.index == index
        ]['title'].values[0]

        if i < num_movies + 1:

            recommended_movies.append(title_from_index)

            i += 1

    return recommended_movies

# ---------------------------------------------------
# MAIN INPUT
# ---------------------------------------------------
col1, col2 = st.columns([3, 1])

with col1:

    selected_movie = st.text_input(
        "🎥 Enter Your Favorite Movie",
        placeholder="Example: Avatar, Batman, Iron Man"
    )

with col2:

    st.write("")
    st.write("")

    recommend_button = st.button("Recommend")

# ---------------------------------------------------
# RECOMMENDATIONS
# ---------------------------------------------------
if recommend_button:

    if selected_movie == "":

        st.warning("Please enter a movie name.")

    else:

        recommendations = recommend_movies(
            selected_movie,
            num_recommendations
        )

        if recommendations is None:

            st.error("Movie not found in dataset.")

        else:

            st.success(
                f"Top {num_recommendations} Recommended Movies"
            )

            cols = st.columns(2)

            for idx, movie in enumerate(recommendations):

                with cols[idx % 2]:

                    st.markdown(
                        f"""
                        <div class="movie-card">
                            <h3>🎬 {movie}</h3>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

