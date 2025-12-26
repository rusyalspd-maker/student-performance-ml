import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Настройка страницы
st.set_page_config(
    page_title="Student Performance ML",
    page_icon="🎓",
    layout="wide"
)

# Заголовок
st.title("🎓 Student Performance Prediction")
st.markdown("### Machine Learning Project - Predicting Student Final Grades")

# Sidebar - меню
menu = st.sidebar.selectbox(
    "Choose Section:",
    ["🏠 Home", "📊 Data Exploration", "🔧 Preprocessing", "🤖 ML Models", "🧪 Test Model"]
)

# ==================== HOME ====================
if menu == "🏠 Home":
    st.header("Welcome to Student Performance Prediction!")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Dataset Size", "395 students")
    with col2:
        st.metric("Features", "33")
    with col3:
        st.metric("Target Variable", "G3 (0-20)")
    
    st.markdown("---")
    
    st.subheader("📋 Project Overview")
    st.write("""
    This project predicts student final grades (G3) using machine learning.
    
    **Dataset:** UCI Student Performance Dataset
    
    **Models:**
    - Baseline: Linear Regression
    - Improved: Random Forest
    
    **Use the sidebar to navigate:**
    - 📊 Data Exploration - View data analysis and visualizations
    - 🔧 Preprocessing - See data preparation steps
    - 🤖 ML Models - Compare model performance
    - 🧪 Test Model - Predict grades for new students
    """)
    
    st.markdown("---")
    st.info("👈 Use the sidebar to navigate through the project!")

# ==================== DATA EXPLORATION ====================
elif menu == "📊 Data Exploration":
    st.header("📊 Exploratory Data Analysis")
    
    # Загрузка данных
    try:
        df = pd.read_csv('data/student-mat.csv', delimiter=';')
        
        tab1, tab2, tab3 = st.tabs(["📋 Dataset", "📈 Visualizations", "📊 Statistics"])
        
        with tab1:
            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Students", df.shape[0])
                st.metric("Total Features", df.shape[1])
            with col2:
                st.metric("Average Grade", f"{df['G3'].mean():.2f}")
                st.metric("Pass Rate (G3≥10)", f"{(df['G3'] >= 10).sum() / len(df) * 100:.1f}%")
        
        with tab2:
            st.subheader("Visualizations")
            
            # График 1: Распределение оценок
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(df['G3'], bins=20, edgecolor='black', alpha=0.7, color='skyblue')
            ax.axvline(df['G3'].mean(), color='red', linestyle='--', label=f'Mean: {df["G3"].mean():.2f}')
            ax.set_xlabel('Final Grade (G3)')
            ax.set_ylabel('Number of Students')
            ax.set_title('Distribution of Final Grades')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # График 2: Correlation heatmap
            st.subheader("Correlation Heatmap")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(df[numeric_cols].corr(), annot=True, fmt='.2f', 
                       cmap='coolwarm', center=0, ax=ax, square=True)
            ax.set_title('Feature Correlations')
            st.pyplot(fig)
        
        with tab3:
            st.subheader("Statistical Summary")
            st.dataframe(df.describe(), use_container_width=True)
            
    except FileNotFoundError:
        st.error("❌ Dataset not found! Make sure 'data/student-mat.csv' exists.")

# ==================== PREPROCESSING ====================
elif menu == "🔧 Preprocessing":
    st.header("🔧 Data Preprocessing")
    
    try:
        # Загрузка preprocessed данных
        with open('data/preprocessed_data.pkl', 'rb') as f:
            data = pickle.load(f)
        
        st.success("✅ Preprocessed data loaded successfully!")
        
        tab1, tab2, tab3 = st.tabs(["🔢 Encoding", "✂️ Train/Test Split", "📏 Scaling"])
        
        with tab1:
            st.subheader("Label Encoding")
            st.write("Categorical variables converted to numerical:")
            
            df_original = pd.read_csv('data/student-mat.csv', delimiter=';')
            categorical_cols = df_original.select_dtypes(include=['object']).columns
            
            for col in categorical_cols[:5]:  # Показать первые 5
                unique_vals = df_original[col].unique()
                st.write(f"**{col}:** {list(unique_vals)} → {list(range(len(unique_vals)))}")
        
        with tab2:
            st.subheader("Train/Test Split")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Training Samples", data['X_train'].shape[0])
                st.metric("Training %", "80%")
            with col2:
                st.metric("Test Samples", data['X_test'].shape[0])
                st.metric("Test %", "20%")
            
            # Визуализация split
            fig, ax = plt.subplots(figsize=(8, 6))
            sizes = [len(data['X_train']), len(data['X_test'])]
            labels = ['Training (80%)', 'Test (20%)']
            ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, 
                  colors=['lightblue', 'lightgreen'])
            ax.set_title('Train/Test Split')
            st.pyplot(fig)
        
        with tab3:
            st.subheader("Feature Scaling")
            st.write("StandardScaler applied to normalize features")
            
            # Пример до/после scaling
            feature_example = 'age'
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Before Scaling:**")
                st.metric("Mean", f"{data['X_train'][feature_example].mean():.2f}")
                st.metric("Std", f"{data['X_train'][feature_example].std():.2f}")
            
            with col2:
                st.write("**After Scaling:**")
                st.metric("Mean", f"{data['X_train_scaled'][feature_example].mean():.2f}")
                st.metric("Std", f"{data['X_train_scaled'][feature_example].std():.2f}")
    
    except FileNotFoundError:
        st.error("❌ Preprocessed data not found! Run '02_preprocessing.ipynb' first.")

# ==================== ML MODELS ====================
elif menu == "🤖 ML Models":
    st.header("🤖 Machine Learning Models")
    
    try:
        # Загрузка моделей и данных
        with open('data/trained_models.pkl', 'rb') as f:
            models = pickle.load(f)
        
        with open('data/preprocessed_data.pkl', 'rb') as f:
            data = pickle.load(f)
        
        lr_model = models['linear_regression']
        rf_model = models['random_forest']
        
        # Предсказания
        y_pred_lr = lr_model.predict(data['X_test_scaled'])
        y_pred_rf = rf_model.predict(data['X_test'])
        y_test = data['y_test']
        
        # Метрики
        rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
        mae_lr = mean_absolute_error(y_test, y_pred_lr)
        r2_lr = r2_score(y_test, y_pred_lr)
        
        rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
        mae_rf = mean_absolute_error(y_test, y_pred_rf)
        r2_rf = r2_score(y_test, y_pred_rf)
        
        st.success("✅ Models loaded successfully!")
        
        tab1, tab2, tab3 = st.tabs(["📊 Comparison", "🌲 Random Forest", "📈 Feature Importance"])
        
        with tab1:
            st.subheader("Model Comparison")
            
            # Метрики
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📐 Linear Regression (Baseline)")
                st.metric("RMSE", f"{rmse_lr:.3f}")
                st.metric("MAE", f"{mae_lr:.3f}")
                st.metric("R² Score", f"{r2_lr:.3f}")
            
            with col2:
                st.markdown("### 🌲 Random Forest (Improved)")
                st.metric("RMSE", f"{rmse_rf:.3f}", delta=f"{rmse_lr - rmse_rf:.3f}", delta_color="inverse")
                st.metric("MAE", f"{mae_rf:.3f}", delta=f"{mae_lr - mae_rf:.3f}", delta_color="inverse")
                st.metric("R² Score", f"{r2_rf:.3f}", delta=f"{r2_rf - r2_lr:.3f}")
            
            # График сравнения
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            models_names = ['Linear Regression', 'Random Forest']
            rmse_scores = [rmse_lr, rmse_rf]
            mae_scores = [mae_lr, mae_rf]
            r2_scores = [r2_lr, r2_rf]
            
            axes[0].bar(models_names, rmse_scores, color=['skyblue', 'lightgreen'], edgecolor='black')
            axes[0].set_ylabel('RMSE')
            axes[0].set_title('RMSE (Lower is Better)')
            axes[0].grid(True, alpha=0.3, axis='y')
            
            axes[1].bar(models_names, mae_scores, color=['skyblue', 'lightgreen'], edgecolor='black')
            axes[1].set_ylabel('MAE')
            axes[1].set_title('MAE (Lower is Better)')
            axes[1].grid(True, alpha=0.3, axis='y')
            
            axes[2].bar(models_names, r2_scores, color=['skyblue', 'lightgreen'], edgecolor='black')
            axes[2].set_ylabel('R² Score')
            axes[2].set_title('R² Score (Higher is Better)')
            axes[2].set_ylim([0, 1])
            axes[2].grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Улучшение
            improvement = ((rmse_lr - rmse_rf) / rmse_lr) * 100
            st.success(f"🎯 Random Forest is **{improvement:.1f}% more accurate** than Linear Regression!")
        
        with tab2:
            st.subheader("Random Forest: Actual vs Predicted")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(y_test, y_pred_rf, alpha=0.6, edgecolors='k', s=50, color='green')
            ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                   'r--', lw=2, label='Perfect Prediction')
            ax.set_xlabel('Actual Grades')
            ax.set_ylabel('Predicted Grades')
            ax.set_title('Random Forest: Actual vs Predicted')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            st.metric("Average Prediction Error", f"±{mae_rf:.2f} points")
        
        with tab3:
            st.subheader("Feature Importance")
            
            feature_importance = models['feature_importance'].head(10)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(feature_importance['Feature'], feature_importance['Importance'], 
                   color='teal', edgecolor='black')
            ax.set_xlabel('Importance')
            ax.set_ylabel('Feature')
            ax.set_title('Top 10 Most Important Features')
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3, axis='x')
            st.pyplot(fig)
            
            st.dataframe(feature_importance, use_container_width=True)
    
    except FileNotFoundError:
        st.error("❌ Models not found! Run '03_modeling.ipynb' first.")

# ==================== TEST MODEL ====================
elif menu == "🧪 Test Model":
    st.header("🧪 Test Model - Predict Student Grades")
    
    try:
        # Загрузка модели
        with open('data/trained_models.pkl', 'rb') as f:
            models = pickle.load(f)
        
        with open('data/preprocessed_data.pkl', 'rb') as f:
            data = pickle.load(f)
        
        rf_model = models['random_forest']
        
        st.success("✅ Model loaded successfully!")
        
        st.markdown("### Enter Student Information:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📚 Academic Info")
            G1 = st.slider("First Period Grade (G1)", 0, 20, 12)
            G2 = st.slider("Second Period Grade (G2)", 0, 20, 13)
            studytime = st.selectbox("Study Time", [1, 2, 3, 4], 
                                    format_func=lambda x: {1: "<2h", 2: "2-5h", 3: "5-10h", 4: ">10h"}[x])
            failures = st.selectbox("Past Failures", [0, 1, 2, 3, 4])
            absences = st.number_input("Absences", 0, 100, 5)
        
        with col2:
            st.subheader("👤 Personal Info")
            sex = st.selectbox("Gender", ["Female", "Male"])
            age = st.slider("Age", 15, 22, 17)
            higher = st.selectbox("Wants Higher Education?", ["Yes", "No"])
            internet = st.selectbox("Has Internet?", ["Yes", "No"])
            romantic = st.selectbox("In Relationship?", ["No", "Yes"])
        
        if st.button("🎯 Predict Final Grade", type="primary"):
            # Создать студента со средними значениями
            avg_student = data['X_test'].mean().to_frame().T
            
            # Заменить на введенные значения
            avg_student['G1'] = G1
            avg_student['G2'] = G2
            avg_student['studytime'] = studytime
            avg_student['failures'] = failures
            avg_student['absences'] = absences
            avg_student['sex'] = 0 if sex == "Female" else 1
            avg_student['age'] = age
            avg_student['higher'] = 1 if higher == "Yes" else 0
            avg_student['internet'] = 1 if internet == "Yes" else 0
            avg_student['romantic'] = 1 if romantic == "Yes" else 0
            
            # Предсказание
            prediction = rf_model.predict(avg_student)[0]
            
            st.markdown("---")
            st.markdown("### 🎓 Prediction Result:")
            
            # Результат
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                st.metric("Predicted Final Grade (G3)", f"{prediction:.1f} / 20", 
                         delta="Pass" if prediction >= 10 else "At Risk",
                         delta_color="normal" if prediction >= 10 else "inverse")
                
                # Прогресс бар
                st.progress(prediction / 20)
                
                if prediction >= 15:
                    st.success("🌟 Excellent performance expected!")
                elif prediction >= 10:
                    st.info("✅ Student is likely to pass")
                else:
                    st.warning("⚠️ Student may need additional support")
    
    except FileNotFoundError:
        st.error("❌ Model not found! Run '03_modeling.ipynb' first.")

# Footer
st.markdown("---")
st.markdown("**Student Performance Prediction ML Project** | Made with Streamlit 🎈")