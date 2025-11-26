"""
Shared Utilities for AI Development Workflow Assignment
========================================================

This module contains common utilities and helper functions used across
both the student dropout prediction and hospital readmission prediction models.

Author: PLP Academy Assignment
Purpose: Shared functionality for education and healthcare AI models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from sklearn.model_selection import learning_curve
import warnings
warnings.filterwarnings('ignore')

class MLUtils:
    """
    Utility class containing common machine learning helper functions.
    """
    
    @staticmethod
    def plot_learning_curve(estimator, X, y, title="Learning Curve", cv=5, 
                           scoring='accuracy', save_path=None):
        """
        Plot learning curves to diagnose overfitting/underfitting.
        
        Args:
            estimator: Trained model
            X, y: Training data
            title: Plot title
            cv: Cross-validation folds
            scoring: Scoring metric
            save_path: Path to save plot (optional)
        """
        train_sizes, train_scores, val_scores = learning_curve(
            estimator, X, y, cv=cv, scoring=scoring, 
            train_sizes=np.linspace(0.1, 1.0, 10),
            random_state=42
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel(f'{scoring.title()} Score')
        plt.title(title)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return train_sizes, train_mean, val_mean
    
    @staticmethod
    def plot_roc_curve(y_true, y_scores, title="ROC Curve", save_path=None):
        """
        Plot ROC curve for binary classification.
        
        Args:
            y_true: True labels
            y_scores: Prediction probabilities
            title: Plot title
            save_path: Path to save plot
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        auc_score = np.trapz(tpr, fpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_precision_recall_curve(y_true, y_scores, title="Precision-Recall Curve", save_path=None):
        """
        Plot precision-recall curve for imbalanced datasets.
        
        Args:
            y_true: True labels
            y_scores: Prediction probabilities
            title: Plot title
            save_path: Path to save plot
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, linewidth=2, label='Precision-Recall Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(title)
        plt.legend(loc='lower left')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix_heatmap(y_true, y_pred, classes=['Negative', 'Positive'], 
                                    title="Confusion Matrix", save_path=None):
        """
        Create a heatmap visualization of confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            classes: Class names for visualization
            title: Plot title
            save_path: Path to save plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def calculate_cost_benefit_metrics(y_true, y_pred, cost_fp=100, cost_fn=1000):
        """
        Calculate cost-benefit analysis for business decision making.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            cost_fp: Cost of false positive
            cost_fn: Cost of false negative
            
        Returns:
            dict: Cost analysis metrics
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        total_cost = (fp * cost_fp) + (fn * cost_fn)
        
        # Calculate potential savings from true positives
        savings_per_tp = cost_fn  # Assuming preventing FN is main benefit
        total_savings = tp * savings_per_tp
        
        # Net benefit
        net_benefit = total_savings - total_cost
        
        return {
            'total_cost': total_cost,
            'total_savings': total_savings,
            'net_benefit': net_benefit,
            'cost_per_prediction': total_cost / len(y_true),
            'benefit_per_true_positive': total_savings / tp if tp > 0 else 0
        }


class DataAnalysisUtils:
    """
    Utility class for data analysis and exploration.
    """
    
    @staticmethod
    def analyze_class_balance(y, title="Class Distribution"):
        """
        Analyze class distribution in binary classification.
        
        Args:
            y: Target variable
            title: Plot title
        """
        class_counts = pd.Series(y).value_counts()
        
        plt.figure(figsize=(8, 6))
        class_counts.plot(kind='bar', color=['skyblue', 'lightcoral'])
        plt.title(title)
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.xticks([0, 1], ['No Event', 'Event'], rotation=0)
        
        # Add percentage labels
        for i, count in enumerate(class_counts):
            percentage = (count / len(y)) * 100
            plt.text(i, count + len(y) * 0.01, f'{count}\n({percentage:.1f}%)', 
                    ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        return {
            'class_0_count': class_counts[0],
            'class_1_count': class_counts[1],
            'imbalance_ratio': class_counts[0] / class_counts[1] if class_counts[1] > 0 else float('inf')
        }
    
    @staticmethod
    def detect_data_leakage(X, y, threshold=0.9):
        """
        Detect potential data leakage by checking feature correlations with target.
        
        Args:
            X: Feature matrix
            y: Target variable
            threshold: Correlation threshold for flagging
            
        Returns:
            list: Features with high correlation to target
        """
        if isinstance(X, pd.DataFrame):
            correlation_data = X.copy()
            correlation_data['target'] = y
            correlations = correlation_data.corr()['target'].abs().sort_values(ascending=False)
            
            leakage_features = correlations[correlations > threshold].index.tolist()
            if 'target' in leakage_features:
                leakage_features.remove('target')
                
            return leakage_features, correlations.drop('target')
        else:
            print("X must be a pandas DataFrame for leakage detection")
            return [], pd.Series()


class BiasDetectionUtils:
    """
    Utility class for bias detection and fairness analysis.
    """
    
    @staticmethod
    def analyze_bias_by_group(y_true, y_pred, sensitive_attribute, group_names=None):
        """
        Analyze model performance across different demographic groups.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            sensitive_attribute: Array of sensitive attribute values
            group_names: Optional mapping for group labels
            
        Returns:
            dict: Bias analysis results
        """
        results = {}
        unique_groups = np.unique(sensitive_attribute)
        
        for group in unique_groups:
            group_mask = sensitive_attribute == group
            group_y_true = y_true[group_mask]
            group_y_pred = y_pred[group_mask]
            
            if len(group_y_true) > 0:
                tn, fp, fn, tp = confusion_matrix(group_y_true, group_y_pred).ravel()
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                
                results[group] = {
                    'size': len(group_y_true),
                    'precision': precision,
                    'recall': recall,
                    'specificity': specificity,
                    'true_positives': tp,
                    'false_positives': fp,
                    'true_negatives': tn,
                    'false_negatives': fn
                }
        
        return results
    
    @staticmethod
    def calculate_fairness_metrics(bias_results):
        """
        Calculate fairness metrics across groups.
        
        Args:
            bias_results: Results from analyze_bias_by_group
            
        Returns:
            dict: Fairness metrics
        """
        if not bias_results:
            return {}
        
        # Extract metrics for comparison
        recalls = [results['recall'] for results in bias_results.values()]
        precisions = [results['precision'] for results in bias_results.values()]
        
        fairness_metrics = {
            'recall_range': max(recalls) - min(recalls),
            'precision_range': max(precisions) - min(precisions),
            'recall_parity': min(recalls) / max(recalls) if max(recalls) > 0 else 0,
            'precision_parity': min(precisions) / max(precisions) if max(precisions) > 0 else 0
        }
        
        return fairness_metrics


class ValidationUtils:
    """
    Utility class for model validation and testing.
    """
    
    @staticmethod
    def cross_validate_model(estimator, X, y, cv=5, scoring='roc_auc'):
        """
        Perform comprehensive cross-validation.
        
        Args:
            estimator: Model to validate
            X, y: Data
            cv: Number of folds
            scoring: Scoring metric
            
        Returns:
            dict: Cross-validation results
        """
        from sklearn.model_selection import cross_val_score, StratifiedKFold
        
        cv_folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(estimator, X, y, cv=cv_folds, scoring=scoring)
        
        return {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores,
            'confidence_interval_95': (scores.mean() - 1.96*scores.std(), 
                                     scores.mean() + 1.96*scores.std())
        }
    
    @staticmethod
    def validate_data_quality(X, y):
        """
        Comprehensive data quality validation.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            dict: Data quality report
        """
        report = {
            'shape': X.shape if hasattr(X, 'shape') else len(X),
            'missing_values': X.isnull().sum().sum() if hasattr(X, 'isnull') else 0,
            'target_distribution': pd.Series(y).value_counts().to_dict(),
            'features_with_missing': X.isnull().sum()[X.isnull().sum() > 0].to_dict() if hasattr(X, 'isnull') else {}
        }
        
        # Check for infinite values
        if hasattr(X, 'replace'):
            inf_count = np.isinf(X.select_dtypes(include=[np.number])).sum().sum()
            report['infinite_values'] = inf_count
        
        return report


def save_model_metadata(model, model_path, metadata):
    """
    Save model metadata for deployment and monitoring.
    
    Args:
        model: Trained model
        model_path: Path where model is saved
        metadata: Dictionary of metadata to save
    """
    import json
    import pickle
    
    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save metadata
    metadata_path = model_path.replace('.pkl', '_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Model saved to: {model_path}")
    print(f"Metadata saved to: {metadata_path}")


def load_model_with_metadata(model_path):
    """
    Load model and its metadata.
    
    Args:
        model_path: Path to saved model
        
    Returns:
        tuple: (model, metadata)
    """
    import json
    import pickle
    
    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Load metadata
    metadata_path = model_path.replace('.pkl', '_metadata.json')
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return model, metadata


# Example usage and testing
if __name__ == "__main__":
    print("AI Development Workflow - Shared Utilities")
    print("=" * 50)
    
    # Example: Basic functionality test
    print("\\nTesting utility functions...")
    
    # Test bias detection
    y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0])
    sensitive_attr = np.array(['A', 'B', 'A', 'B', 'A', 'B', 'A', 'B'])
    
    bias_results = BiasDetectionUtils.analyze_bias_by_group(y_true, y_pred, sensitive_attr)
    fairness_metrics = BiasDetectionUtils.calculate_fairness_metrics(bias_results)
    
    print("Bias analysis completed successfully")
    print("Fairness metrics:", fairness_metrics)
    
    print("\\nAll utility functions loaded and ready for use!")