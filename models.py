import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (classification_report, roc_auc_score, confusion_matrix, 
                             roc_curve, auc, precision_recall_curve, average_precision_score)
from preprocessing import load_and_clean_data, engineer_features, preprocess_and_split

# Suppress the harmless Windows 11 joblib warning
warnings.filterwarnings('ignore', category=UserWarning, module='joblib')

def train_and_calibrate_model():
    print("1. Loading and preprocessing data...")
    df = load_and_clean_data() 
    df_eng = engineer_features(df)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_and_split(df_eng)
    
    print("2 & 3. Training and Calibrating XGBoost Model (5-Fold CV)...")
    base_xgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    
    calibrated_xgb = CalibratedClassifierCV(estimator=base_xgb, method='isotonic', cv=5)
    calibrated_xgb.fit(X_train, y_train)
    
    print("4. Evaluating Calibrated Model...")
    y_pred = calibrated_xgb.predict(X_test)
    y_prob = calibrated_xgb.predict_proba(X_test)[:, 1]
    
    print("\n--- Model Performance ---")
    print(classification_report(y_test, y_pred))
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    
    print("\n5. Saving Models and Preprocessor for the Web App...")
    joblib.dump(calibrated_xgb, 'calibrated_xgb_model.pkl')
    joblib.dump(preprocessor, 'data_preprocessor.pkl')
    print("Successfully saved '.pkl' files.")

    # ==========================================
    # 6. AUTOMATED THESIS DIAGRAM GENERATION
    # ==========================================
    print("\nGenerating High-Resolution Thesis Diagrams...")
    
    # Set global plotting style for academic look
    sns.set_theme(style="whitegrid")

    # --- DIAGRAM 1: CONFUSION MATRIX ---
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6), dpi=300)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 16},
                xticklabels=['Retained (Class 0)', 'Churned (Class 1)'],
                yticklabels=['Retained (Class 0)', 'Churned (Class 1)'])
    plt.title('Figure 4.2: XGBoost Classifier Confusion Matrix', fontsize=14, pad=15, fontweight='bold')
    plt.xlabel('Predicted Status (System Output)', fontsize=12, labelpad=10)
    plt.ylabel('Actual Status (Historical Truth)', fontsize=12, labelpad=10)
    plt.savefig('Figure_4_2_Confusion_Matrix.png', bbox_inches='tight')
    plt.close()

    # --- DIAGRAM 2: ROC CURVE ---
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(fpr, tpr, color='#0055ff', lw=2, label=f'Calibrated XGBoost (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=2, label='Random Guess Baseline')
    plt.title('Figure 4.3: Receiver Operating Characteristic (ROC) Curve', fontsize=14, pad=15, fontweight='bold')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate (Recall)', fontsize=12)
    plt.legend(loc='lower right', fontsize=12)
    plt.savefig('Figure_4_3_ROC_Curve.png', bbox_inches='tight')
    plt.close()

    # --- DIAGRAM 3: PRECISION-RECALL CURVE ---
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(recall, precision, color='#ff3300', lw=2, label=f'PR Curve (AP = {avg_precision:.4f})')
    plt.title('Figure 4.4: Precision-Recall Curve (Minority Class Focus)', fontsize=14, pad=15, fontweight='bold')
    plt.xlabel('Recall (Percentage of Churners Caught)', fontsize=12)
    plt.ylabel('Precision (Accuracy of Churn Alarms)', fontsize=12)
    plt.legend(loc='upper right', fontsize=12)
    plt.savefig('Figure_4_4_PR_Curve.png', bbox_inches='tight')
    plt.close()

    # --- DIAGRAM 4: CALIBRATION RELIABILITY CURVE ---
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy='uniform')
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(prob_pred, prob_true, marker='o', color='#2ca02c', lw=2, label='Isotonic Calibrated XGBoost')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=2, label='Perfectly Calibrated Baseline')
    plt.title('Figure 4.5: Probability Calibration Reliability Curve', fontsize=14, pad=15, fontweight='bold')
    plt.xlabel('Mean Predicted Probability (System Output)', fontsize=12)
    plt.ylabel('Fraction of Positives (Actual Churn Rate)', fontsize=12)
    plt.legend(loc='upper left', fontsize=12)
    plt.savefig('Figure_4_5_Calibration_Curve.png', bbox_inches='tight')
    plt.close()

    print("Success! All four high-resolution diagrams have been saved to your project folder.")

if __name__ == "__main__":
    train_and_calibrate_model()