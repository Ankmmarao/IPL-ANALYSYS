# =========================
# IPL Score Prediction App with Advanced Statistics
# =========================

# --- Libraries ---
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# --- Page Configuration ---
st.set_page_config(page_title="IPL Score Predictor", layout="wide")
st.title("🏏 IPL Score Prediction App with Advanced Analytics")

# --- File Uploader ---
uploaded_file = st.file_uploader("Upload your IPL CSV dataset", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    
    # --- Dataset Overview ---
    st.header("📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(data):,}")
    with col2:
        st.metric("Total Matches", f"{data['mid'].nunique():,}")
    with col3:
        st.metric("Unique Teams", f"{pd.unique(data[['bat_team', 'bowl_team']].values.ravel('K')).size}")
    with col4:
        st.metric("Unique Players", f"{pd.unique(data[['batsman', 'bowler']].values.ravel('K')).size}")
    
    # Sample Data
    st.subheader("Sample Data")
    st.dataframe(data.head(10))
    
    # --- Basic Statistics Section ---
    st.header("📈 Basic Statistics")
    
    # Match-level statistics
    match_stats = data.groupby('mid').agg({
        'total': 'first',
        'runs': 'max',
        'wickets': 'max',
        'overs': 'max'
    }).reset_index()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        avg_score = match_stats['total'].mean()
        st.metric("Average Match Score", f"{avg_score:.1f}")
    with col2:
        highest_score = match_stats['total'].max()
        st.metric("Highest Total", f"{highest_score}")
    with col3:
        avg_wickets = match_stats['wickets'].mean()
        st.metric("Average Wickets/Match", f"{avg_wickets:.1f}")
    with col4:
        total_balls = data['overs'].max() * 6
        st.metric("Total Balls Tracked", f"{len(data):,}")
    
    # --- Team Performance Analysis ---
    st.header("🏆 Team Performance Analysis")
    
    # Batting performance by team
    batting_stats = data.groupby('bat_team').agg({
        'runs': 'max',
        'total': 'first',
        'mid': 'nunique'
    }).reset_index()
    batting_stats['avg_score'] = batting_stats['total'] / batting_stats['mid']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Average scores by team
    batting_stats_sorted = batting_stats.sort_values('avg_score', ascending=True)
    ax1.barh(batting_stats_sorted['bat_team'], batting_stats_sorted['avg_score'], color='skyblue')
    ax1.set_xlabel('Average Score')
    ax1.set_title('Average Runs per Match by Team')
    ax1.grid(axis='x', alpha=0.3)
    
    # Total matches by team
    matches_by_team = pd.concat([data['bat_team'], data['bowl_team']]).value_counts()
    matches_by_team.plot(kind='bar', ax=ax2, color='lightcoral')
    ax2.set_title('Total Matches Played by Each Team')
    ax2.set_ylabel('Number of Matches')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # --- Venue Analysis ---
    st.header("🏟️ Venue Analysis")
    
    venue_stats = data.groupby('venue').agg({
        'mid': 'nunique',
        'total': 'mean',
        'runs': 'max'
    }).rename(columns={'mid': 'matches_played', 'total': 'avg_total'})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Matches per Venue")
        fig, ax = plt.subplots(figsize=(10, 6))
        venue_stats['matches_played'].sort_values().plot(kind='barh', ax=ax, color='lightgreen')
        ax.set_xlabel('Number of Matches')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Average Score by Venue")
        fig, ax = plt.subplots(figsize=(10, 6))
        venue_stats['avg_total'].sort_values().plot(kind='barh', ax=ax, color='orange')
        ax.set_xlabel('Average Total Score')
        st.pyplot(fig)
    
    # --- Player Statistics ---
    st.header("👥 Player Statistics")
    
    # Top Batsmen
    batsman_stats = data.groupby('batsman').agg({
        'runs': 'max',
        'mid': 'nunique'
    }).reset_index()
    batsman_stats = batsman_stats[batsman_stats['mid'] >= 2]  # At least 2 matches
    
    # Top Bowlers (based on wickets)
    wicket_data = data[data['wickets'] > data.groupby('mid')['wickets'].shift(1)]
    bowler_stats = wicket_data['bowler'].value_counts().head(10)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top 10 Batsmen (Highest Individual Scores)")
        top_batsmen = batsman_stats.nlargest(10, 'runs')[['batsman', 'runs', 'mid']]
        st.dataframe(top_batsmen.reset_index(drop=True))
    
    with col2:
        st.subheader("Top 10 Bowlers (Most Wickets)")
        st.dataframe(bowler_stats.reset_index().rename(columns={'index': 'bowler', 'bowler': 'wickets'}))
    
    # --- Run Rate Analysis ---
    st.header("📊 Run Rate Analysis")
    
    # Calculate run rate per over for each match
    data['run_rate'] = data['runs'] / data['overs']
    match_run_rates = data.groupby('mid').apply(lambda x: x['run_rate'].iloc[-1]).reset_index()
    match_run_rates.columns = ['mid', 'final_run_rate']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(match_run_rates['final_run_rate'], bins=20, alpha=0.7, color='purple', edgecolor='black')
    ax.set_xlabel('Final Run Rate (Runs per Over)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Final Run Rates Across Matches')
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    
    # --- Wicket Analysis ---
    st.header("🎯 Wicket Analysis")
    
    # Wickets distribution
    final_wickets = data.groupby('mid')['wickets'].max()
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        final_wickets.hist(bins=range(0, 12), ax=ax, color='red', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Wickets Lost')
        ax.set_ylabel('Number of Matches')
        ax.set_title('Distribution of Wickets Lost per Match')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        # Wickets in last 5 overs analysis
        if 'wickets_last_5' in data.columns:
            wickets_last_5_stats = data.groupby('mid')['wickets_last_5'].max()
            fig, ax = plt.subplots(figsize=(10, 6))
            wickets_last_5_stats.hist(bins=range(0, 7), ax=ax, color='brown', alpha=0.7, edgecolor='black')
            ax.set_xlabel('Wickets in Last 5 Overs')
            ax.set_ylabel('Number of Matches')
            ax.set_title('Wickets in Last 5 Overs Distribution')
            ax.grid(alpha=0.3)
            st.pyplot(fig)
    
    # --- Temporal Analysis ---
    st.header("📅 Temporal Analysis")
    
    if 'date' in data.columns:
        data['date'] = pd.to_datetime(data['date'])
        matches_per_date = data.groupby('date')['mid'].nunique()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        matches_per_date.plot(ax=ax, marker='o', linestyle='-', color='teal')
        ax.set_xlabel('Date')
        ax.set_ylabel('Number of Matches')
        ax.set_title('Matches Over Time')
        ax.grid(alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)
    
    # --- MODEL SECTION ---
    st.header("🤖 Machine Learning Model")
    
    # Label Encoding
    cat_cols = ['bat_team', 'bowl_team', 'venue', 'batsman', 'bowler']
    data_encoded = data.copy()
    label_encoders = {}
    
    for col in cat_cols:
        le = LabelEncoder()
        data_encoded[col] = le.fit_transform(data_encoded[col])
        label_encoders[col] = le

    # Prepare Features & Target
    feature_cols = ['bat_team', 'bowl_team', 'venue', 'runs', 'wickets', 'overs', 'striker', 'batsman', 'bowler']
    X = data_encoded[feature_cols]
    y = data_encoded['total']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Scale features
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build and Train Model
    @st.cache_resource
    def build_and_train_model():
        model = keras.Sequential([
            keras.layers.Input(shape=(X_train_scaled.shape[1],)),
            keras.layers.Dense(512, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(216, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation='linear')
        ])
        huber_loss = tf.keras.losses.Huber(delta=1.0)
        model.compile(optimizer='adam', loss=huber_loss, metrics=['mae'])
        history = model.fit(X_train_scaled, y_train, epochs=15, batch_size=64, 
                         validation_data=(X_test_scaled, y_test), verbose=0)
        return model, history

    model, history = build_and_train_model()

    # Model Evaluation
    predictions = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Mean Absolute Error", f"{mae:.2f}")
    with col2:
        st.metric("Mean Squared Error", f"{mse:.2f}")
    with col3:
        st.metric("Root Mean Squared Error", f"{rmse:.2f}")
    
    # Training History Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history.history['loss'], label='Training Loss')
    ax.plot(history.history['val_loss'], label='Validation Loss')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.set_title('Model Training History')
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    
    # --- Interactive Prediction ---
    st.header("🔮 Score Prediction")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            venue = st.selectbox("Select Venue", options=list(label_encoders['venue'].classes_))
            batting_team = st.selectbox("Select Batting Team", options=list(label_encoders['bat_team'].classes_))
            bowling_team = st.selectbox("Select Bowling Team", options=list(label_encoders['bowl_team'].classes_))
            runs = st.number_input("Current Runs", min_value=0, value=100)
            wickets = st.number_input("Wickets Fallen", min_value=0, max_value=9, value=2)
        
        with col2:
            overs = st.number_input("Overs Completed", min_value=0.1, max_value=19.6, value=10.0, step=0.1)
            striker = st.selectbox("Select Striker", options=list(label_encoders['batsman'].classes_))
            bowler = st.selectbox("Select Current Bowler", options=list(label_encoders['bowler'].classes_))
            striker_ind = st.selectbox("Striker on strike?", options=[0, 1])
        
        predict_button = st.form_submit_button("Predict Total Score")
    
    if predict_button:
        try:
            encoded_venue = label_encoders['venue'].transform([venue])[0]
            encoded_batting_team = label_encoders['bat_team'].transform([batting_team])[0]
            encoded_bowling_team = label_encoders['bowl_team'].transform([bowling_team])[0]
            encoded_striker = label_encoders['batsman'].transform([striker])[0]
            encoded_bowler = label_encoders['bowler'].transform([bowler])[0]

            input_features = [
                encoded_batting_team,
                encoded_bowling_team,
                encoded_venue,
                runs,
                wickets,
                overs,
                striker_ind,
                encoded_striker,
                encoded_bowler
            ]

            input_array = np.array(input_features).reshape(1, -1)
            input_array = scaler.transform(input_array)
            predicted_score = model.predict(input_array)[0][0]
            
            # Display prediction with confidence interval
            st.success(f"🏏 **Predicted Total Runs: {int(predicted_score)}**")
            st.info(f"📊 Current Run Rate: {runs/overs:.2f} | Required Run Rate for prediction: {(predicted_score - runs)/(20 - overs):.2f}")
            
        except Exception as e:
            st.error(f"Error in prediction: {str(e)}")

else:
    st.info("📁 Please upload your IPL CSV dataset to start the analysis and prediction.")

# --- Footer ---
st.markdown("---")
st.markdown("*Built with Streamlit | IPL Data Analysis & Prediction*")
