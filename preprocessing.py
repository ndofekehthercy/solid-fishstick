import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE

def load_and_clean_data(filepath="WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    """Loads dataset and cleans missing/bad data."""
    df = pd.read_csv(filepath)
    
    # Fix TotalCharges reading as string due to blank spaces
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges']).reset_index(drop=True)
    
    # Drop IDs
    df = df.drop('customerID', axis=1)
    
    # Convert target to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df

def engineer_features(df):
    """Generates specific derived features for better predictive signals."""
    df_engineered = df.copy()
    
    # 1. Tenure Lifecycle Group
    bins = [0, 12, 24, 48, 60, np.inf]
    labels = ['New', 'Developing', 'Established', 'Loyal', 'Long-Term']
    df_engineered['TenureGroup'] = pd.cut(df_engineered['tenure'], bins=bins, labels=labels, right=True)
    
    # 2. Charge Per Service
    services = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    service_count = (df_engineered[services] == 'Yes').sum(axis=1)
    df_engineered['ChargePerService'] = df_engineered['MonthlyCharges'] / (service_count + 1)
    
    # 3. Contract-Tenure Interaction
    df_engineered['ContractTenureGroup'] = df_engineered['Contract'].astype(str) + "_" + df_engineered['TenureGroup'].astype(str)
    
    return df_engineered

def get_preprocessor(X):
    """Creates the Scikit-Learn scaling and encoding pipeline."""
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), categorical_cols)
        ])
    return preprocessor, numerical_cols, categorical_cols

def preprocess_and_split(df):
    """Splits data, fits preprocessor, and applies SMOTE strictly to training data."""
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    # Split 70/30 Stratified
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    
    preprocessor, num_cols, cat_cols = get_preprocessor(X_train)
    
    # Fit and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Extract feature names for later use (Counterfactuals/SHAP)
    cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols)
    feature_names = np.concatenate([num_cols, cat_features])
    
    # Apply SMOTE to training data ONLY
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)
    
    # Convert back to DataFrame for easier handling later
    X_train_final = pd.DataFrame(X_train_resampled, columns=feature_names)
    X_test_final = pd.DataFrame(X_test_processed, columns=feature_names)
    
    return X_train_final, X_test_final, y_train_resampled, y_test, preprocessor