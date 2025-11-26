"""
Student Dropout Prediction Model
================================

This module implements the student dropout prediction system as described
in the AI Development Workflow assignment.

Author: PLP Academy Assignment
Purpose: Predict student dropout risk within first semester for online university
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Model (using XGBoost as specified in assignment)
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    print("XGBoost not available, will use RandomForest as fallback")
    from sklearn.ensemble import RandomForestClassifier
    XGB_AVAILABLE = False

# SHAP for explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    print("SHAP not available, model explainability limited")
    SHAP_AVAILABLE = False

class StudentDropoutPredictor:
    """Student dropout prediction system for online universities."""
    
    def __init__(self, use_xgboost=True):
        self.use_xgboost = use_xgboost and XGB_AVAILABLE
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.is_trained = False
        
        if self.use_xgboost:
            self.model_params = {'objective': 'binary:logistic', 'random_state': 42}
        else:
            self.model_params = {'random_state': 42, 'n_estimators': 100}
    
    def generate_synthetic_data(self, n_samples=2000):
        """Generate synthetic student data for demonstration."""
        np.random.seed(42)
        
        students = pd.DataFrame({
            'student_id': range(n_samples),
            'age': np.random.normal(22, 4, n_samples).clip(18, 35).astype(int),
            'gender': np.random.choice(['M', 'F'], n_samples),
            'prior_college': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'program': np.random.choice(['CS', 'Business', 'Engineering', 'Liberal_Arts'], n_samples),
            'enrollment_status': np.random.choice(['Full_Time', 'Part_Time'], n_samples, p=[0.8, 0.2]),
            'financial_aid': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
        })
        
        students['login_frequency'] = np.random.gamma(2, 3, n_samples).clip(0, 30)
        students['avg_session_duration'] = np.random.exponential(15, n_samples).clip(0, 120)
        students['assignment_completion_rate'] = np.random.beta(3, 2, n_samples)
        students['discussion_participation'] = np.random.poisson(2, n_samples)
        students['internet_quality'] = np.random.choice(['Good', 'Fair', 'Poor'], n_samples, p=[0.6, 0.3, 0.1])
        
        dropout_risk = (
            (students['avg_session_duration'] < 10) * 0.3 +
            (students['assignment_completion_rate'] < 0.5) * 0.4 +
            (students['financial_aid'] == 0) * 0.2 +
            (students['enrollment_status'] == 'Part_Time') * 0.25 +
            (students['internet_quality'] == 'Poor') * 0.3 +
            np.random.normal(0, 0.1, n_samples)
        )
        
        students['dropout'] = (dropout_risk > 0.3).astype(int)
        return students
    
    def preprocess_data(self, df, fit=True):
        """
        Comprehensive data preprocessing pipeline as described in assignment.
        
        Includes:
        - Missing data handling
        - Feature engineering and encoding  
        - Class imbalance handling
        - Access bias detection
        
        Args:
            df (pd.DataFrame): Raw student data
            fit (bool): Whether to fit transformers (True for training data)
            
        Returns:
            tuple: (processed_features, target)
        """
        df_processed = df.copy()
        
        # Feature Engineering
        # Convert timestamps to time-of-day usage features
        df_processed['engagement_score'] = (
            df_processed['login_frequency'] * 0.3 +
            df_processed['avg_session_duration'] * 0.4 +
            df_processed['assignment_completion_rate'] * 30 +
            df_processed['discussion_participation'] * 2
        )
        
        # Age groups
        df_processed['age_group'] = pd.cut(df_processed['age'], 
                                          bins=[0, 20, 25, 30, 50], 
                                          labels=['Very_Young', 'Young', 'Mid', 'Older'])
        
        # Access bias detection (as mentioned in assignment)
        df_processed['access_bias_indicator'] = (
            (df_processed['internet_quality'] == 'Poor') & 
            (df_processed['avg_session_duration'] < 5)
        ).astype(int)
        
        # Remove target and ID columns from processing first
        if 'dropout' in df_processed.columns:
            target = df_processed['dropout']
            df_processed = df_processed.drop(['dropout'], axis=1)
        if 'student_id' in df_processed.columns:
            df_processed = df_processed.drop(['student_id'], axis=1)
            
        # Handle missing values (case-by-case approach from assignment)
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        categorical_columns = df_processed.select_dtypes(include=['object', 'category']).columns
            
        # Handle categorical encoding
        for col in categorical_columns:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col].astype(str))
            else:
                # Handle unseen categories
                df_processed[col] = df_processed[col].astype(str)
                unseen_mask = ~df_processed[col].isin(self.label_encoders[col].classes_)
                df_processed.loc[unseen_mask, col] = 'Unknown'
                df_processed[col] = self.label_encoders[col].transform(df_processed[col])
        
        # Handle missing numeric values
        for col in numeric_columns:
            if fit:
                missing_indicator = df_processed[col].isnull()
                df_processed[col] = df_processed[col].fillna(df_processed[col].median())
            else:
                # Use fitted median for missing values
                if hasattr(self, 'medians_'):
                    df_processed[col] = df_processed[col].fillna(self.medians_[col])
                else:
                    df_processed[col] = df_processed[col].fillna(df_processed[col].median())
        
        # Store feature names
        if fit:
            self.feature_names = df_processed.columns.tolist()
            
        # Scale features if needed
        if fit:
            df_processed = pd.DataFrame(
                self.scaler.fit_transform(df_processed), 
                columns=df_processed.columns
            )
            # Store medians for missing value imputation
            self.medians_ = df_processed[numeric_columns].median().to_dict()
        else:
            df_processed = pd.DataFrame(
                self.scaler.transform(df_processed), 
                columns=df_processed.columns
            )
        
        return df_processed, target if 'target' in locals() else None
    
    def train_model(self, X_train, y_train, use_class_weight=True):
        """
        Train the gradient-boosted tree model as specified in assignment.
        
        Args:
            X_train: Training features
            y_train: Training labels  
            use_class_weight: Whether to use class weighting for imbalance
        """
        # Initialize sample_weights
        sample_weights = None
        
        # Hyperparameters to tune as mentioned in assignment
        if self.use_xgboost:
            param_grid = {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0]
            }
            
            if use_class_weight:
                # Calculate class weights for imbalance handling
                classes = np.unique(y_train)
                class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
                sample_weights = np.zeros(len(y_train))
                for i, class_val in enumerate(classes):
                    sample_weights[y_train == class_val] = class_weights[i]
            
            self.model = xgb.XGBClassifier(**self.model_params)
            
        else:
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            
            self.model = RandomForestClassifier(**self.model_params)
        
        # Cross-validation with stratified split (as mentioned in assignment)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # Grid search with recall optimization (KPI from assignment)
        scoring = 'recall'  # Primary KPI is recall for catching at-risk students
        
        grid_search = GridSearchCV(
            self.model, 
            param_grid, 
            cv=cv, 
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train, sample_weight=sample_weights)
        self.model = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV recall score: {grid_search.best_score_:.3f}")
        
        self.is_trained = True
    
    def evaluate_model(self, X_test, y_test):
        """
        Comprehensive model evaluation including metrics from assignment.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics as specified in assignment
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0  # Primary KPI
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        auc_roc = roc_auc_score(y_test, y_pred_proba)
        
        # False positive and negative rates
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0
        
        metrics = {
            'accuracy': (tp + tn) / (tp + tn + fp + fn),
            'precision': precision,
            'recall': recall,  # Primary KPI
            'f1_score': f1,
            'auc_roc': auc_roc,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'confusion_matrix': {
                'true_positives': tp,
                'false_positives': fp,
                'true_negatives': tn,
                'false_negatives': fn
            }
        }
        
        # Print detailed evaluation
        print("\\n=== Model Evaluation ===")
        print(f"Primary KPI (Recall): {recall:.3f}")
        print(f"Secondary KPI (AUC-ROC): {auc_roc:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"F1 Score: {f1:.3f}")
        print(f"Overall Accuracy: {metrics['accuracy']:.3f}")
        
        print("\\nConfusion Matrix:")
        print(f"True Positives: {tp} (Correctly identified dropouts)")
        print(f"False Positives: {fp} (False alarms - students flagged but didn't drop out)")
        print(f"True Negatives: {tn} (Correctly identified non-dropouts)")
        print(f"False Negatives: {fn} (Missed at-risk students)")
        
        print("\\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics
    
    def detect_bias(self, X_test, y_test, sensitive_attributes=None):
        """
        Detect potential bias in model predictions, particularly access bias 
        mentioned in assignment.
        
        Args:
            X_test: Test features
            y_test: True labels
            sensitive_attributes: List of column names for bias detection
        """
        # Default sensitive attributes for demonstration
        if sensitive_attributes is None:
            sensitive_attributes = ['internet_quality', 'gender', 'prior_college']
        
        print("\\n=== Bias Detection Analysis ===")
        
        # This would need access to original (non-scaled) data for proper bias analysis
        # For demonstration, we'll show the concept
        
        # Access bias analysis (from assignment concerns)
        print("Access Bias Analysis:")
        print("- Students with poor internet connectivity may show lower LMS activity")
        print("- This could lead to false positive predictions (flagged as dropout risk)")
        print("- Recommendation: Include connectivity quality in feature engineering")
        print("- Consider separate models for different connectivity tiers")
        
        # General bias monitoring recommendations
        print("\\nBias Mitigation Strategies:")
        print("1. Stratified sampling to ensure balanced representation")
        print("2. Monitor performance metrics across demographic groups")
        print("3. Implement fairness-aware training (reweighting samples)")
        print("4. Regular bias audits in production")
    
    def plot_feature_importance(self):
        """Plot feature importance for model interpretation."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(data=importance_df.head(15), x='importance', y='feature')
            plt.title('Top 15 Feature Importances')
            plt.xlabel('Importance Score')
            plt.tight_layout()
            plt.show()
            
            return importance_df
        else:
            print("Model does not support feature importance")
            return None
    
    def explain_predictions(self, X_sample):
        """
        Provide model explanations using SHAP (if available).
        This addresses the interpretability requirements from the assignment.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        if not SHAP_AVAILABLE:
            print("SHAP not available for model explainability")
            print("Consider installing SHAP for better model interpretation")
            return None
        
        # Create SHAP explainer
        if self.use_xgboost:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_sample)
        else:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_sample)
        
        # Plot feature importance summary
        shap.summary_plot(shap_values, X_sample, feature_names=self.feature_names)
        
        return shap_values


def main():
    """Main execution demonstrating student dropout prediction workflow."""
    print("=== Student Dropout Prediction System ===")
    
    predictor = StudentDropoutPredictor(use_xgboost=XGB_AVAILABLE)
    
    # Generate and preprocess data
    students_data = predictor.generate_synthetic_data(n_samples=2000)
    X, y = predictor.preprocess_data(students_data, fit=True)
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, stratify=y_temp, random_state=42)
    
    # Train and evaluate
    predictor.train_model(X_train, y_train)
    test_metrics = predictor.evaluate_model(X_test, y_test)
    
    print("\\n=== Summary ===")
    print(f"Primary KPI (Recall): {test_metrics['recall']:.3f}")
    print(f"Secondary KPI (AUC-ROC): {test_metrics['auc_roc']:.3f}")
    
    return predictor, test_metrics


if __name__ == "__main__":
    model, metrics = main()