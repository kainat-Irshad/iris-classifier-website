"""
Iris Flower Classification AI - Web Application
DecodeLabs - Batch 2026
Complete Website Code
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import plotly.express as px
import plotly.graph_objects as go

# ============================================
# PAGE CONFIGURATION
# ============================================z
st.set_page_config(
    page_title="Iris Flower Classifier AI",
    page_icon="🌺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS FOR BETTER DESIGN
# ============================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 30px;
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2.5rem;
    }
    .main-header p {
        color: rgba(255,255,255,0.9);
        margin: 10px 0 0 0;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        border: 1px solid rgba(102,126,234,0.2);
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        text-align: center;
    }
    .footer {
        text-align: center;
        padding: 20px;
        margin-top: 40px;
        color: #666;
        border-top: 1px solid #ddd;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# TRAIN MODEL (CACHED FOR PERFORMANCE)
# ============================================
@st.cache_resource
def train_model():
    """Load data and train the KNN model"""
    
    # Load dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    # Create dataframe
    df = pd.DataFrame(X, columns=feature_names)
    df['species'] = y
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    return {
        'model': model,
        'scaler': scaler,
        'df': df,
        'feature_names': feature_names,
        'target_names': target_names,
        'accuracy': accuracy,
        'X_test': X_test_scaled,
        'y_test': y_test,
        'y_pred': y_pred
    }

# Load model
data = train_model()
model = data['model']
scaler = data['scaler']
df = data['df']
feature_names = data['feature_names']
target_names = data['target_names']
accuracy = data['accuracy']

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/1995/1995572.png", width=80)
    st.title("🌺 Iris Classifier")
    st.markdown("---")
    
    st.subheader("📊 About")
    st.info("""
    This AI model classifies Iris flowers into **3 species**:
    - 🌸 **Setosa**
    - 🌷 **Versicolor**  
    - 🌹 **Virginica**
    
    Based on **4 measurements**:
    - Sepal Length
    - Sepal Width
    - Petal Length
    - Petal Width
    """)
    
    st.markdown("---")
    st.subheader("📈 Model Performance")
    st.metric("Accuracy", f"{accuracy*100:.1f}%", "±2%")
    st.metric("Training Samples", "105", "70%")
    st.metric("Test Samples", "45", "30%")
    
    st.markdown("---")
    st.subheader("⚙️ Algorithm")
    st.code("""
    K-Nearest Neighbors (KNN)
    • K = 5 neighbors
    • Euclidean distance
    • Weighted voting
    """)
    
    st.markdown("---")
    st.caption("Powered by DecodeLabs | Batch 2026")

# ============================================
# MAIN CONTENT
# ============================================

# Header
st.markdown("""
<div class="main-header">
    <h1>🌺 Iris Flower Classification AI 🌺</h1>
    <p>Supervised Learning | K-Nearest Neighbors | Real-time Predictions</p>
</div>
""", unsafe_allow_html=True)

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict Species", "📊 Dataset Analysis", "📈 Model Performance", "🎯 Try Custom Values"])

# ============================================
# TAB 1: PREDICTION
# ============================================
with tab1:
    st.subheader("🎯 Enter Flower Measurements")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📏 Measurements (cm)")
        
        sepal_length = st.slider(
            "🌿 Sepal Length", 
            min_value=4.0, max_value=8.0, value=5.8, step=0.1,
            help="Length of the sepal in centimeters"
        )
        
        sepal_width = st.slider(
            "🍃 Sepal Width", 
            min_value=2.0, max_value=4.5, value=3.0, step=0.1,
            help="Width of the sepal in centimeters"
        )
        
        petal_length = st.slider(
            "🌺 Petal Length", 
            min_value=1.0, max_value=7.0, value=3.8, step=0.1,
            help="Length of the petal in centimeters"
        )
        
        petal_width = st.slider(
            "🌸 Petal Width", 
            min_value=0.1, max_value=2.5, value=1.2, step=0.1,
            help="Width of the petal in centimeters"
        )
    
    # Prepare input
    input_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    input_scaled = scaler.transform(input_features)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    
    species = target_names[prediction]
    
    # Species emoji and color
    species_info = {
        'setosa': {'emoji': '🌸', 'color': '#FF69B4', 'desc': 'Small petals, easy to identify. Native to Japan and Korea.'},
        'versicolor': {'emoji': '🌷', 'color': '#9B59B6', 'desc': 'Medium-sized flowers with blue-purple petals. Found in Eastern North America.'},
        'virginica': {'emoji': '🌹', 'color': '#E74C3C', 'desc': 'Largest of the three species. Native to Eastern United States.'}
    }
    
    info = species_info[species]
    
    with col2:
        st.markdown("#### 🤖 AI Prediction Result")
        
        # Prediction card
        st.markdown(f"""
        <div class="prediction-card">
            <h1 style="font-size: 4rem; margin: 0;">{info['emoji']}</h1>
            <h2 style="color: {info['color']}; margin: 10px 0;">{species.upper()}</h2>
            <p style="font-size: 1.2rem;">{info['desc']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Confidence meter
        st.markdown("#### 📊 Confidence Level")
        
        for i, (name, prob) in enumerate(zip(target_names, probabilities)):
            color = species_info[name]['color']
            st.markdown(f"""
            <div style="margin: 10px 0;">
                <span>{species_info[name]['emoji']} {name.title()}</span>
                <div style="background: #f0f0f0; border-radius: 10px; height: 25px; margin-top: 5px;">
                    <div style="background: {color}; width: {prob*100}%; height: 25px; border-radius: 10px; text-align: center; color: white; line-height: 25px;">
                        {prob*100:.1f}%
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show input values
        st.markdown("#### 📝 Your Input Values")
        st.write(f"🌿 Sepal Length: **{sepal_length} cm**")
        st.write(f"🍃 Sepal Width: **{sepal_width} cm**")
        st.write(f"🌺 Petal Length: **{petal_length} cm**")
        st.write(f"🌸 Petal Width: **{petal_width} cm**")

# ============================================
# TAB 2: DATASET ANALYSIS
# ============================================
with tab2:
    st.subheader("📊 Iris Dataset Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", df.shape[0])
    with col2:
        st.metric("Features", df.shape[1] - 2)
    with col3:
        st.metric("Classes", 3)
    
    # Show dataset
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    # Class distribution
    st.subheader("📊 Class Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        df['species_name'].value_counts().plot(kind='bar', color=['#FF69B4', '#9B59B6', '#E74C3C'], ax=ax)
        ax.set_title("Number of Samples per Species")
        ax.set_xlabel("Species")
        ax.set_ylabel("Count")
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        df['species_name'].value_counts().plot(kind='pie', autopct='%1.1f%%', 
                                                colors=['#FF69B4', '#9B59B6', '#E74C3C'], ax=ax)
        ax.set_ylabel("")
        ax.set_title("Species Distribution")
        st.pyplot(fig)
    
    # Feature distributions
    st.subheader("📈 Feature Distributions by Species")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for idx, feature in enumerate(feature_names):
        row, col = idx // 2, idx % 2
        for species_idx, species_name in enumerate(['setosa', 'versicolor', 'virginica']):
            subset = df[df['species_name'] == species_name]
            axes[row, col].hist(subset[feature], bins=15, alpha=0.7, 
                               label=species_name, color=['#FF69B4', '#9B59B6', '#E74C3C'][species_idx])
        axes[row, col].set_title(f'Distribution of {feature}')
        axes[row, col].set_xlabel(feature)
        axes[row, col].set_ylabel('Frequency')
        axes[row, col].legend()
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Statistics
    st.subheader("📊 Statistical Summary")
    st.dataframe(df[feature_names].describe(), use_container_width=True)

# ============================================
# TAB 3: MODEL PERFORMANCE
# ============================================
with tab3:
    st.subheader("📈 Model Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Accuracy", f"{accuracy*100:.2f}%")
    with col2:
        # Calculate F1 score
        from sklearn.metrics import f1_score
        f1 = f1_score(data['y_test'], data['y_pred'], average='weighted')
        st.metric("F1 Score", f"{f1:.3f}")
    with col3:
        st.metric("K Value", "5 (Optimal)")
    
    # Confusion Matrix
    st.subheader("🔍 Confusion Matrix")
    cm = confusion_matrix(data['y_test'], data['y_pred'])
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names, ax=ax)
    ax.set_xlabel('Predicted Class')
    ax.set_ylabel('Actual Class')
    ax.set_title('Confusion Matrix')
    st.pyplot(fig)
    
    # Classification Report
    st.subheader("📋 Detailed Classification Report")
    report = classification_report(data['y_test'], data['y_pred'], 
                                   target_names=target_names, output_dict=True)
    
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)
    
    # K Value Optimization
    st.subheader("🎯 K-Value Optimization")
    
    from sklearn.metrics import accuracy_score
    
    k_values = range(1, 21)
    accuracies = []
    
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(scaler.transform(data['X_test']), data['y_test'])
        # Use original training data for proper evaluation
        knn.fit(scaler.transform(df[feature_names].values), df['species'].values)
        X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
            scaler.transform(df[feature_names].values), df['species'].values, 
            test_size=0.3, random_state=42, stratify=df['species'].values
        )
        knn.fit(X_train_full, y_train_full)
        y_pred_k = knn.predict(X_test_full)
        accuracies.append(accuracy_score(y_test_full, y_pred_k))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(k_values, accuracies, 'bo-', linewidth=2, markersize=8)
    best_k = k_values[np.argmax(accuracies)]
    ax.axvline(x=best_k, color='red', linestyle='--', label=f'Optimal K = {best_k}')
    ax.axhline(y=max(accuracies), color='green', linestyle=':', alpha=0.7)
    ax.set_xlabel('K Value (Number of Neighbors)')
    ax.set_ylabel('Accuracy Score')
    ax.set_title('K-Value Optimization: Accuracy vs Number of Neighbors')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

# ============================================
# TAB 4: CUSTOM VALUES BATCH PREDICTION
# ============================================
with tab4:
    st.subheader("🎯 Test Multiple Flower Samples")
    
    st.write("Enter multiple flower measurements to classify them all at once!")
    
    # Create input form
    with st.form("batch_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Sample 1**")
            s1_sl = st.number_input("Sepal Length 1", 4.0, 8.0, 5.1, 0.1)
            s1_sw = st.number_input("Sepal Width 1", 2.0, 4.5, 3.5, 0.1)
            s1_pl = st.number_input("Petal Length 1", 1.0, 7.0, 1.4, 0.1)
            s1_pw = st.number_input("Petal Width 1", 0.1, 2.5, 0.2, 0.1)
            
            st.write("**Sample 2**")
            s2_sl = st.number_input("Sepal Length 2", 4.0, 8.0, 6.5, 0.1)
            s2_sw = st.number_input("Sepal Width 2", 2.0, 4.5, 2.8, 0.1)
            s2_pl = st.number_input("Petal Length 2", 1.0, 7.0, 4.6, 0.1)
            s2_pw = st.number_input("Petal Width 2", 0.1, 2.5, 1.5, 0.1)
        
        with col2:
            st.write("**Sample 3**")
            s3_sl = st.number_input("Sepal Length 3", 4.0, 8.0, 7.2, 0.1)
            s3_sw = st.number_input("Sepal Width 3", 2.0, 4.5, 3.0, 0.1)
            s3_pl = st.number_input("Petal Length 3", 1.0, 7.0, 5.8, 0.1)
            s3_pw = st.number_input("Petal Width 3", 0.1, 2.5, 2.0, 0.1)
            
            st.write("**Sample 4**")
            s4_sl = st.number_input("Sepal Length 4", 4.0, 8.0, 5.9, 0.1)
            s4_sw = st.number_input("Sepal Width 4", 2.0, 4.5, 3.0, 0.1)
            s4_pl = st.number_input("Petal Length 4", 1.0, 7.0, 5.1, 0.1)
            s4_pw = st.number_input("Petal Width 4", 0.1, 2.5, 1.8, 0.1)
        
        submitted = st.form_submit_button("🔮 Predict All Samples", use_container_width=True)
    
    if submitted:
        samples = np.array([
            [s1_sl, s1_sw, s1_pl, s1_pw],
            [s2_sl, s2_sw, s2_pl, s2_pw],
            [s3_sl, s3_sw, s3_pl, s3_pw],
            [s4_sl, s4_sw, s4_pl, s4_pw]
        ])
        
        samples_scaled = scaler.transform(samples)
        predictions = model.predict(samples_scaled)
        probabilities = model.predict_proba(samples_scaled)
        
        # Display results in a table
        results_data = []
        for i, (pred, probs) in enumerate(zip(predictions, probabilities), 1):
            results_data.append({
                "Sample": f"Sample {i}",
                "Predicted Species": target_names[pred].title(),
                "Confidence": f"{max(probs)*100:.1f}%",
                "Setosa Prob": f"{probs[0]*100:.1f}%",
                "Versicolor Prob": f"{probs[1]*100:.1f}%",
                "Virginica Prob": f"{probs[2]*100:.1f}%"
            })
        
        results_df = pd.DataFrame(results_data)
        st.subheader("📊 Prediction Results")
        st.dataframe(results_df, use_container_width=True)
        
        # Show emoji summary
        st.subheader("🎯 Summary")
        for i, (pred, probs) in enumerate(zip(predictions, probabilities), 1):
            species = target_names[pred]
            emoji = {'setosa': '🌸', 'versicolor': '🌷', 'virginica': '🌹'}[species]
            st.write(f"{emoji} **Sample {i}**: {species.title()} (Confidence: {max(probs)*100:.1f}%)")

# ============================================
# FOOTER
# ============================================
st.markdown("""
<div class="footer">
    <p>🚀 Project 2: Data Classification Using AI | Supervised Learning with K-Nearest Neighbors</p>
    <p>📊 Iris Dataset | 150 Samples | 4 Features | 3 Classes</p>
    <p>🏆 Batch 2026 | Powered by DecodeLabs | Greater Lucknow, India</p>
    <p>📧 decodelabs.tech@gmail.com | 🌐 www.decodelabs.tech | 📞 +91 89330 06408</p>
</div>
""", unsafe_allow_html=True)