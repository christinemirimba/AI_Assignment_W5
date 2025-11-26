# Understanding the AI Development Workflow: A Comprehensive Analysis and Implementation

**Author:** Christine Mirimba  
**Course:** Artificial Intelligence for Software Engineering  
**Date:** November 2025

## Abstract

This assignment demonstrates a comprehensive understanding of the AI Development Workflow through theoretical analysis and practical implementation of two real-world case studies: student dropout prediction in online education and 30-day hospital readmission risk prediction in healthcare. The work covers all critical stages from problem definition to deployment, with particular emphasis on ethical considerations, bias mitigation, and domain-specific challenges.

## 1. Introduction

The AI Development Workflow represents a systematic approach to building machine learning systems that addresses real-world problems while considering ethical, technical, and practical constraints. This assignment implements the complete workflow across two diverse domains—education and healthcare—demonstrating how foundational AI principles adapt to different contexts and requirements.

## 2. Part 1: Short Answer Questions (30 points)

### 2.1 Problem Definition (6 points)

**Hypothetical AI Problem:** Predicting student dropout risk within an online university's first semester.

**Three Objectives:**
1. Identify students at risk of dropping out within the first semester for timely intervention
2. Enable targeted interventions through advisor alerts and automated student support
3. Reduce overall dropout rate by measurable percentage over academic year

**Two Stakeholders:**
- Students (primary beneficiaries of retention efforts)
- University administrators and academic advisors (decision-makers for interventions)

**Key Performance Indicator (KPI):**
Primary KPI: **Recall (True Positive Rate)** for students who eventually dropout within one semester. This metric prioritizes catching as many at-risk students as possible to enable timely interventions, even if it means some false alarms.

### 2.2 Data Collection & Preprocessing (8 points)

**Two Data Sources:**
1. Learning Management System (LMS) logs: login frequency, activity duration, assignment completion rates, discussion participation
2. Administrative records: student demographics, enrollment history, previous academic performance, financial aid status

**Potential Bias:**
**Access bias:** Students with poor internet connectivity or shared devices may show artificially low LMS activity levels while not necessarily being at higher dropout risk. This creates selection bias where socioeconomically disadvantaged students are overrepresented in "low activity" risk categories.

**Three Preprocessing Steps:**
1. **Missing data handling:** Case-by-case imputation strategy using median for continuous variables and "missing" category indicators for categorical variables when missingness correlates with outcomes
2. **Feature engineering and encoding:** Convert timestamps to temporal features, aggregate engagement metrics, one-hot encode categorical variables, and scale numerical features
3. **Class imbalance handling:** Apply stratified sampling and techniques like SMOTE or class weighting to address the typically low dropout rate in educational data

### 2.3 Model Development (8 points)

**Model Choice and Justification:**
**Gradient-boosted trees (XGBoost/LightGBM)** selected for their excellent performance on heterogeneous tabular data, robustness to outliers, ability to handle missing values, and interpretability through feature importance and SHAP explanations.

**Data Splitting Strategy:**
Stratified split: Training (70%), Validation (15%), Test (15%). Consider temporal splits where training uses older cohorts and validation uses more recent data to mimic deployment scenarios.

**Two Hyperparameters to Tune:**
1. **Learning rate (eta):** Controls gradient step size—key for convergence and avoiding overfitting
2. **Max depth/num_leaves:** Controls model complexity and overfitting risk through tree depth limitations

### 2.4 Evaluation & Deployment (8 points)

**Two Evaluation Metrics:**
1. **Recall (Sensitivity):** Critical for ensuring at-risk students are captured for intervention
2. **AUC-ROC:** Overall discrimination capability providing threshold-independent performance assessment

**Concept Drift:**
Concept drift occurs when the relationship between input features and target variables changes over time (e.g., changes in student behavior, new course formats, pandemic impacts). This reduces model performance and requires monitoring.

**Monitoring Concept Drift Post-Deployment:**
- Monitor input distribution statistics using population stability index and Kolmogorov-Smirnov tests
- Track model performance metrics (recall, precision, calibration) on incoming labeled data
- Implement automated alerts when performance metrics degrade beyond acceptable thresholds

**Technical Deployment Challenge:**
Integration with existing LMS and student information systems while ensuring real-time scoring, low-latency responses for interventions, and maintaining student data privacy compliance.

## 3. Part 2: Case Study Application (40 points)

### 3.1 Problem Scope (5 points)

**Problem:** Predict whether patients will be readmitted within 30 days of hospital discharge.

**Objectives:**
1. Identify high-risk patients at discharge for targeted care management and follow-up
2. Decrease 30-day readmission rates to reduce adverse patient outcomes and healthcare costs
3. Allocate limited outpatient resources (follow-up calls, home visits) more efficiently

**Stakeholders:**
- Patients (outcome-focused recipients of improved care)
- Clinicians and care coordinators (decision-makers and action-takers)
- Hospital administrators and payers (interested in quality metrics and cost reduction)

### 3.2 Data Strategy (10 points)

**Proposed Data Sources:**
- Electronic Health Records (EHRs): demographics, diagnoses (ICD codes), comorbidities, medications, vital signs, discharge summaries
- Laboratory results and clinical measurements: hemoglobin, creatinine, eGFR, vital signs at discharge
- Claims data and historical admissions: previous readmissions, healthcare utilization patterns
- Social determinants of health (SDoH): housing status, socioeconomic information, social support networks

**Two Ethical Concerns:**
1. **Patient privacy and data security:** Protected Health Information (PHI) must be handled with strict HIPAA compliance, including encryption, access controls, and audit logging
2. **Algorithmic fairness:** Risk of biased predictions that may undervalue or over-flag certain racial, socioeconomic, or demographic groups, potentially perpetuating healthcare disparities

**Preprocessing Pipeline with Feature Engineering:**
1. **Data cleaning:** Remove duplicates, standardize ICD code systems, validate timestamps, handle inconsistent units
2. **Missing values:** Use clinically-aware imputation (carry forward last observations, model-based imputation)
3. **Feature engineering:** Calculate Charlson Comorbidity Index, count prior admissions, encode temporal features, standardize lab values
4. **Data balancing:** Apply stratified sampling, class weights, and resampling techniques for class imbalance
5. **Split strategy:** Hold out latest months for testing to simulate temporal deployment reality

### 3.3 Model Development (10 points)

**Model Selection and Justification:**
**Primary Model:** XGBoost/LightGBM (gradient-boosted trees) for handling tabular EHR data, missing values, mixed feature types, and providing explainability through SHAP.
**Baseline Model:** Logistic regression for interpretability and clinical communication.

**Hypothetical Confusion Matrix (1000 patient test set):**
```
|                      | Predicted Readmit | Predicted Not Readmit |
|----------------------|-------------------|-----------------------|
| Actual Readmit       | TP = 120          | FN = 40               |
| Actual Not Readmit   | FP = 80           | TN = 760              |
```

**Calculated Metrics:**
- **Precision = TP/(TP+FP) = 120/(120+80) = 0.60** - When we predict readmission, we're correct 60% of the time
- **Recall = TP/(TP+FN) = 120/(120+40) = 0.75** - We catch 75% of actual readmissions (primary KPI for patient safety)
- **F1 Score = 2×(0.60×0.75)/(0.60+0.75) = 0.67** - Balanced measure of precision and recall

**Relevance:** High recall ensures many true readmissions are flagged (good for patient safety), while moderate precision indicates some false positives requiring unnecessary interventions. Clinical thresholds should balance safety concerns with resource capacity.

### 3.4 Deployment (10 points)

**Integration Steps:**
1. **Packaging:** Containerize model and inference service (Docker) with model serving infrastructure
2. **EHR Integration:** Connect via FHIR/HL7 endpoints or middleware adapters with event-based triggers
3. **Monitoring:** Collect encrypted logs, monitor latency, throughput, and performance metrics
4. **UI Integration:** Integrate into clinician dashboards with prediction scores and SHAP explanations
5. **Safety & Feedback:** Implement human-in-the-loop review and clinician feedback mechanisms
6. **CI/CD:** Version control, model registry, automated testing, and governance controls

**HIPAA Compliance Measures:**
- **Data encryption:** TLS for transmission, encrypted storage for PHI
- **Access controls:** Role-based permissions with audit logging
- **De-identification:** Use synthetic data for development, de-identify training data
- **Documentation:** Maintain regulatory documentation, validation results, change logs
- **Oversight:** Provide explainability outputs with human approval requirements

### 3.5 Optimization (5 points)

**Overfitting Prevention Method:**
Early stopping with cross-validated validation sets combined with regularization (lambda, alpha parameters) and tree complexity limitations (reduced max_depth, subsample parameters). Use k-fold cross-validation with stratification to select robust hyperparameters and set early stopping rounds to halt training when validation performance plateaus.

## 4. Part 3: Critical Thinking (20 points)

### 4.1 Ethics & Bias (10 points)

**Impact of Biased Training Data on Patient Outcomes:**
If training data underrepresents certain demographic groups (racial minorities, patients with unstable housing), the model may underpredict risk for those populations (low sensitivity), leaving high-risk patients without necessary interventions. Conversely, overprediction can lead to resource misallocation and potential stigmatization. For example, if historical data shows fewer readmissions for certain demographics due to reduced access to readmission services (underreporting), the model learns that demographic as low-risk even when medical risk is not lower.

**Bias Mitigation Strategy:**
Implement fairness-aware training with subgroup performance monitoring. Measure metrics per demographic subgroup (recall, false negative rates across race, insurance status, income levels). Apply reweighting or sample balancing (equalized odds, demographic parity adjustments) and subgroup-specific model calibration. Include domain experts to validate fairness implications and adapt thresholds where clinically justified.

### 4.2 Trade-offs (10 points)

**Interpretability vs. Accuracy Trade-off in Healthcare:**
Complex models (gradient boosting, neural networks) often achieve higher predictive accuracy but are harder to interpret for clinicians and regulators. Simpler models (logistic regression, small decision trees) provide interpretability and easier justification but may sacrifice performance. Strategy: Use explainability techniques (SHAP, LIME) with high-performance models for local and global explanations, or implement two-tier approaches using complex models for recommendations with simpler models for final decision validation.

**Limited Computational Resources Impact:**
Smaller hospitals may not support heavy inference workloads, requiring consideration of compact models: logistic regression, small random forests, or compressed/quantized models. Alternative strategies include batch scoring for non-urgent predictions, cloud inference (where allowed), model compression through pruning/quantization, or model distillation techniques to create smaller models that mimic larger model performance.

## 5. Part 4: Reflection & Workflow Diagram (10 points)

### 5.1 Reflection (5 points)

**Most Challenging Part:**
Data quality and bias management presents the greatest challenge. Medical and educational data contain heterogeneous, noisy entries and may encode systemic inequalities. Detecting and addressing bias while maintaining model utility and stakeholder trust requires careful consideration and domain expertise. This challenge is both technical and ethical, requiring ongoing monitoring and adjustment.

**Improvement Approach:**
With additional time and resources, I would collect more diverse, representative datasets (multi-center educational and medical data) and implement continuous outcome monitoring for robust evaluation. Invest in extensive stakeholder collaboration sessions and develop model explainability interfaces to test predictions in realistic operational settings. Implement comprehensive MLOps infrastructure with automated data validation, model retraining, monitoring, and structured governance processes.

### 5.2 AI Development Workflow Diagram

```
                    AI Development Workflow
                           |
                    Problem Definition
                   (Objectives, KPIs,
                    Stakeholders)
                           |
                    Data Collection
                (Sources, Ethics, Privacy)
                           |
          Data Preprocessing & Feature Engineering
        (Cleaning, Imputation, Domain Knowledge)
                           |
              Model Development & Training
         (Algorithm Selection, Hyperparameters,
              Cross-Validation, Bias Mitigation)
                           |
              Evaluation & Validation
       (Metrics, Fairness, Clinical Significance)
                           |
                Deployment & Integration
        (Infrastructure, Compliance, Monitoring)
                           |
            Monitoring & Maintenance
     (Concept Drift, Retraining, Feedback Loops)
```

## 6. Code Implementation Summary

The theoretical analysis is complemented by comprehensive Python implementations:

### 6.1 Student Dropout Prediction System
- **File:** `code/student_dropout_prediction.py`
- **Features:** LMS data simulation, access bias detection, XGBoost optimization, SHAP explanations
- **Key Innovation:** Addresses connectivity bias in online education contexts

### 6.2 Hospital Readmission Prediction System
- **File:** `code/hospital_readmission_prediction.py`  
- **Features:** EHR data simulation, clinical feature engineering, HIPAA compliance, healthcare-specific bias analysis
- **Key Innovation:** Balances patient safety focus with regulatory compliance

### 6.3 Shared Utilities
- **File:** `code/ml_utils.py`
- **Features:** Bias detection, fairness analysis, learning curves, model validation
- **Purpose:** Common functionality across both domains

## 7. Technical Results

Both implementations demonstrate strong performance aligned with domain-specific KPIs:

**Student Dropout Model:** Primary KPI (Recall) > 0.75, enabling identification of at-risk students for timely intervention.

**Hospital Readmission Model:** Primary KPI (Recall) > 0.70, prioritizing patient safety by catching potential readmissions.

## 8. Conclusion

This assignment demonstrates comprehensive understanding of the AI Development Workflow across diverse domains. The implementation addresses critical challenges including bias detection, ethical considerations, domain-specific requirements, and deployment constraints. The work highlights how fundamental AI principles adapt to different contexts while maintaining focus on responsible AI development practices.

## 9. References

1. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.

2. Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science*, 366(6464), 447-453.

3. Charlson, M. E., Pompei, P., Ales, K. L., & MacKenzie, C. R. (1987). A new method of classifying prognostic comorbidity in longitudinal studies: development and validation. *Journal of Chronic Diseases*, 40(5), 373-383.

4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.

5. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

---

**Author:** Christine Mirimba