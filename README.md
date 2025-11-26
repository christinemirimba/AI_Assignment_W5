# AI Development Workflow Assignment

This repository contains comprehensive Python implementations demonstrating the AI Development Workflow for two real-world case studies: student dropout prediction and hospital readmission risk prediction.

## 📋 Assignment Overview

This project implements the complete AI Development Workflow covering:

- **Problem Definition & Scope**
- **Data Collection & Preprocessing** 
- **Model Development & Training**
- **Evaluation & Deployment Considerations**
- **Ethics & Bias Analysis**
- **Critical Thinking & Trade-offs**

## 🎯 Case Studies

### 1. Student Dropout Prediction (Online University)
**Objective**: Predict student dropout risk within first semester

**Key Features**:
- LMS activity analysis (login frequency, session duration, assignment completion)
- Demographic and administrative data
- Access bias detection and mitigation
- Feature importance analysis with SHAP
- Comprehensive evaluation metrics

**Primary KPI**: Recall (True Positive Rate) - capturing at-risk students

### 2. Hospital Readmission Prediction (Healthcare AI)
**Objective**: Predict 30-day hospital readmission risk

**Key Features**:
- Electronic Health Records (EHR) integration simulation
- Clinical feature engineering (Charlson Comorbidity Index)
- HIPAA compliance considerations
- Healthcare-specific bias analysis
- Clinical interpretability for healthcare providers

**Primary KPI**: Recall (Sensitivity) - patient safety focus

## 📁 Repository Structure

```
├── AI_Development_Workflow_Assignment.md    # Main assignment document
├── AI_Development_Workflow_Assignment.pdf   # Generated PDF version
├── README.md                                 # This file
├── requirements.txt                          # Python dependencies
├── code/                                    # Python implementations
│   ├── student_dropout_prediction.py       # Student dropout model
│   └── hospital_readmission_prediction.py   # Hospital readmission model
└── tools/                                   # Utility scripts
    └── md_to_pdf.py                        # PDF generation tool
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (optional, for cloning)

### Installation

#### Option 1: Using Virtual Environment (Recommended)

1. **Clone or download the repository**
   ```bash
   git clone <repository-url>
   cd AI_Development_Workflow_Assignment
   ```

2. **Create a virtual environment**
   ```bash
   # On Windows
   python -m venv ai_workflow_env
   
   # On macOS/Linux
   python3 -m venv ai_workflow_env
   ```

3. **Activate the virtual environment**
   ```bash
   # On Windows
   ai_workflow_env\Scripts\activate
   
   # On macOS/Linux
   source ai_workflow_env/bin/activate
   ```

   **Note**: Your command prompt should now show `(ai_workflow_env)` indicating the virtual environment is active.

4. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Verify installation**
   ```bash
   python -c "import pandas, numpy, sklearn, xgboost; print('All packages installed successfully!')"
   ```

#### Option 2: Direct Installation (Alternative)

1. **Clone or download the repository**

2. **Install dependencies directly**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Running the Code

After setup, you can run the models:

#### Individual Models:

**Student Dropout Prediction Model:**
```bash
cd code/
python student_dropout_prediction.py
```

**Hospital Readmission Prediction Model:**
```bash
cd code/
python hospital_readmission_prediction.py
```

#### Complete Demonstration:

**Run Both Models with Comparison:**
```bash
python run_complete_demonstration.py
```

#### Utility Functions:

**Test Shared Utilities:**
```bash
python ml_utils.py
```

### Deactivating the Virtual Environment

When you're done working:

```bash
# Simply deactivate the environment
deactivate
```

### Troubleshooting

**Common Issues and Solutions:**

#### 1. Python Version Issues
If you encounter Python version errors:
```bash
# Check your Python version
python --version
python3 --version

# Ensure you're using Python 3.8+
```

#### 2. Package Installation Issues
If pip install fails:
```bash
# Upgrade pip first
pip install --upgrade pip

# Install packages individually if needed
pip install pandas numpy scikit-learn
pip install xgboost
```

#### 3. Virtual Environment Issues
If virtual environment activation fails:
```bash
# Try using python instead of python3
python -m venv ai_workflow_env

# On Windows, if PowerShell is blocked
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### 4. Import Errors
If you get import errors after installation:
```bash
# Verify installation in Python
python -c "import pandas; print(pandas.__version__)"

# Reinstall specific packages
pip install --upgrade <package-name>
```

#### 5. XGBoost Installation Issues
If XGBoost installation fails:
```bash
# Try conda installation
conda install -c conda-forge xgboost

# Or install precompiled wheel
pip install xgboost==1.6.0
```

## 📊 Code Usage Examples

### Student Dropout Prediction

```python
from student_dropout_prediction import StudentDropoutPredictor

# Initialize the predictor
predictor = StudentDropoutPredictor(use_xgboost=True)

# Generate synthetic data (simulating LMS + admin data)
students_data = predictor.generate_synthetic_data(n_samples=2000)

# Preprocess and train
X, y = predictor.preprocess_data(students_data)
predictor.train_model(X, y)

# Evaluate and analyze
metrics = predictor.evaluate_model(X_test, y_test)
print(f"Primary KPI (Recall): {metrics['recall']:.3f}")
```

### Hospital Readmission Prediction

```python
from hospital_readmission_prediction import HospitalReadmissionPredictor

# Initialize healthcare predictor
predictor = HospitalReadmissionPredictor(use_xgboost=True)

# Generate synthetic EHR data
ehr_data = predictor.generate_synthetic_ehr_data(n_samples=3000)

# Preprocess with HIPAA compliance
X, y = predictor.preprocess_healthcare_data(ehr_data)

# Train with overfitting prevention
predictor.train_with_early_stopping(X_train, y_train, X_val, y_val)

# Healthcare-specific evaluation
metrics = predictor.evaluate_healthcare_model(X_test, y_test)
```

## 🛠️ Key Technical Features

### Data Preprocessing
- **Missing Value Handling**: Clinical-aware imputation strategies
- **Feature Engineering**: Domain-specific feature creation
- **Bias Detection**: Systematic bias identification and mitigation
- **Class Imbalance**: SMOTE and class weighting techniques

### Model Development
- **Algorithm Selection**: XGBoost/LightGBM for tabular data
- **Hyperparameter Tuning**: Grid search with cross-validation
- **Early Stopping**: Overfitting prevention
- **Regularization**: L1/L2 regularization for model stability

### Evaluation & Explainability
- **Clinical Metrics**: Precision, recall, AUC-ROC, specificity
- **Bias Analysis**: Fairness-aware evaluation across subgroups
- **Feature Importance**: Clinical interpretability
- **SHAP Explanations**: Local and global model explanations

### Healthcare Compliance
- **HIPAA Considerations**: PHI handling and audit logging
- **Clinical Safety**: Patient-centric evaluation metrics
- **Regulatory Compliance**: Healthcare-specific requirements

## 📈 Expected Results

### Student Dropout Model
- **Recall**: > 0.75 (primary KPI)
- **AUC-ROC**: > 0.80
- **Feature Importance**: Session duration, assignment completion, prior enrollment

### Hospital Readmission Model  
- **Recall**: > 0.70 (patient safety focus)
- **AUC-ROC**: > 0.75
- **Key Predictors**: Prior admissions, Charlson Comorbidity Index, age

## 🔍 Model Interpretability

Both models provide comprehensive explainability:

- **Global Feature Importance**: Overall model insights
- **Local Explanations**: Individual prediction reasoning
- **Bias Analysis**: Fairness evaluation across demographics
- **Clinical Validation**: Domain expert review capabilities

## ⚖️ Ethical Considerations

### Bias Mitigation
- **Data Representation**: Stratified sampling for balanced representation
- **Fairness Metrics**: Subgroup performance monitoring
- **Clinical Oversight**: Human-in-the-loop validation

### Privacy & Security
- **Data Encryption**: PHI protection in healthcare model
- **Access Controls**: Role-based permissions
- **Audit Logging**: Compliance tracking

## 🔬 Assignment Requirements Compliance

### ✅ Part 1: Short Answer Questions (30 points)
- ✅ Problem definition with objectives and stakeholders
- ✅ Data collection strategy with bias identification  
- ✅ Model development with hyperparameter justification
- ✅ Evaluation metrics and concept drift monitoring

### ✅ Part 2: Case Study Application (40 points)
- ✅ Problem scope for hospital readmission
- ✅ Data strategy with EHR integration
- ✅ Model development with confusion matrix
- ✅ Deployment and HIPAA compliance
- ✅ Overfitting prevention methods

### ✅ Part 3: Critical Thinking (20 points)  
- ✅ Ethics & bias analysis in healthcare
- ✅ Trade-offs between interpretability and accuracy
- ✅ Resource-constrained model selection

### ✅ Part 4: Reflection & Workflow Diagram (10 points)
- ✅ Workflow challenges and improvements
- ✅ Complete AI development workflow diagram

## 📚 References & Citations

The implementations are based on established machine learning practices and healthcare AI literature:

1. **XGBoost Documentation**: https://xgboost.readthedocs.io/
2. **SHAP Model Explanations**: Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions.
3. **Healthcare AI Ethics**: Obermeyer, Z., et al. (2019). Dissecting racial bias in an algorithm used to manage the health of populations.
4. **Charlson Comorbidity Index**: Charlson, M. E., et al. (1987). A new method of classifying prognostic comorbidity in longitudinal studies.

## 🤝 Contributing

This is an academic assignment demonstration. For improvements or issues:

1. Document changes clearly
2. Maintain code documentation standards
3. Ensure ethical considerations are addressed
4. Test thoroughly with different data scenarios

## 📄 License

This project is for educational purposes as part of the PLP Academy AI Development Workflow assignment.

## 🎓 Learning Outcomes

By studying and running this code, you will understand:

1. **Complete AI Development Workflow** from problem definition to deployment
2. **Domain-Specific Considerations** for education and healthcare
3. **Bias Detection and Mitigation** in real-world AI systems
4. **Healthcare AI Compliance** and ethical requirements
5. **Model Interpretability** and clinical validation
6. **Production Deployment** considerations and challenges

---

**Note**: This code uses synthetic data for educational purposes. Real-world deployment requires actual healthcare data, proper IRB approval, and extensive clinical validation.