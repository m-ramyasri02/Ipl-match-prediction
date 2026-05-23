import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="IPL AI Predictor",
    page_icon="🏏",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

body {
    background-color: #0f172a;
}

.main {
    background: linear-gradient(to right, #0f172a, #1e293b);
    color: white;
}

h1 {
    text-align: center;
    color: #FFD700;
    font-size: 55px;
}

h2, h3 {
    color: #38BDF8;
}

.stButton>button {
    width: 100%;
    background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white;
    border-radius: 12px;
    height: 3.5em;
    font-size: 20px;
    border: none;
    font-weight: bold;
}

.stButton>button:hover {
    transform: scale(1.02);
    transition: 0.3s;
}

.block-container {
    padding-top: 2rem;
}

.metric-card {
    background: rgba(255,255,255,0.1);
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    backdrop-filter: blur(10px);
    box-shadow: 0 4px 30px rgba(0,0,0,0.3);
}

.team-box {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------

st.title("🏏 AI-Powered IPL Match Predictor")

st.markdown(
    "<h3 style='text-align:center;'>Predict IPL Winners using Machine Learning 🤖</h3>",
    unsafe_allow_html=True
)

st.write("")

# ---------------- LOAD DATA ----------------

matches = pd.read_csv("data/archive/matches.csv")

# Important columns
data = matches[['team1', 'team2', 'winner']]

# Remove missing values
data = data.dropna()

# ---------------- ENCODING ----------------

le = LabelEncoder()

data['team1'] = le.fit_transform(data['team1'])
data['team2'] = le.fit_transform(data['team2'])

data['winner'] = le.fit_transform(data['winner'])

# Features and target
X = data[['team1', 'team2']]
y = data['winner']

# ---------------- MODEL ----------------

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Team list
teams = matches['team1'].dropna().unique()

# ---------------- TEAM SELECTION ----------------

st.subheader("📌 Select Teams")

col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("Select Team 1", teams)

with col2:
    team2 = st.selectbox("Select Team 2", teams)


# Accuracy score

st.subheader("📈 Model Accuracy")

st.metric(
    label="Accuracy Score",
    value=f"{accuracy*100:.2f}%"
)

# ---------------- PREDICTION ----------------

if team1 == team2:

    st.warning("⚠ Please select two different teams")

else:

    if st.button("Predict Match Winner"):

        # Encode
        t1 = le.transform([team1])[0]
        t2 = le.transform([team2])[0]

        # Predict
        prediction = model.predict([[t1, t2]])
        # Probability
        probabilities = model.predict_proba([[t1, t2]])

        # Decode winner
        winner = le.inverse_transform(prediction)

        st.write("")

        # Winner card
        st.markdown(f"""
        <div class="metric-card">
            <h2>🏆 Predicted Winner</h2>
            <h1>{winner[0]}</h1>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        # Probability section
        st.subheader("📊 Winning Probability")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                label=team1,
                value=f"{probabilities[0][t1]*100:.2f}%"
            )

        with c2:
            st.metric(
                label=team2,
                value=f"{probabilities[0][t2]*100:.2f}%"
            )

        st.write("")

        # Extra insights
        st.subheader("📈 Match Insights")

        st.info(f"""
        🔥 {team1} vs {team2}

        🤖 AI model analyzed historical IPL match data.

        📊 Prediction generated using Machine Learning.
        """)