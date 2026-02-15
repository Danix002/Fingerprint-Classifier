# Fingerprint Pattern Classification via Machine Learning
**Author:** Daniela Magrì  
**Institution:** University of Turin – Course of Security II

## Abstract
This project implements a comparative analysis of supervised learning algorithms for the automated classification of biometric fingerprint patterns. Utilizing the **NIST Special Database 301**, the study addresses common challenges in biometric identification, such as severe class imbalance and feature noise, through the application of synthetic oversampling (SMOTE) and ensemble methods.

## Dataset Overview
The primary data source consists of detailed fingerprint images (PNG format) sourced from the **NIST Special Database 301**. 
* **Sample Size:** 3,286 total biometric examples.
* **Class Distribution:** The dataset exhibits a significant imbalance, with 117 negative instances versus 3,169 positive instances.
* **Data Preprocessing:** To mitigate the bias toward the majority class, the **Synthetic Minority Over-sampling Technique (SMOTE)** was employed. SMOTE generates synthetic samples by performing linear combinations of nearest neighbors within the feature space, rather than simple duplication.

## Classification Methodologies
Three distinct algorithmic approaches were evaluated to determine their efficacy in biometric pattern recognition:

1. **K-Nearest Neighbors (KNN):** A non-parametric "lazy learner" that classifies instances based on the majority vote of the $k$ closest neighbors.
2. **Random Forest (RF):** An ensemble architecture composed of multiple decision trees, each trained on random subsets of data and features. This model was configured with specific class weights to penalize misclassifications of the minority class.
3. **Multi-layer Perceptron (MLP):** A robust artificial neural network capable of capturing complex non-linear relationships, though susceptible to overfitting if not properly regularized.

## Performance Metrics and Evaluation
Models were assessed using standard classification indices to ensure a holistic view of performance beyond simple accuracy:
* **AUROC:** Used for direct comparison of classifier discriminative power.
* **F-Measure:** The harmonic mean of Precision and Recall, providing a reliable metric for imbalanced datasets.
* **Overfitting Gap:** Calculated as the difference between training and test scores to evaluate generalization.

### Comparative Results
| Metric | KNN | Random Forest | MLP |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.365 | **0.971** | 0.968 |
| **F-Measure** | 0.509 | **0.985** | 0.983 |
| **AUROC** | 0.85 | **0.92** | **0.92** |
| **Overfitting** | 0.635 | **-0.011** | 0.032 |

## Advanced Validation: KNN Cross-Validation
Due to the initial poor performance of the KNN model, a **5-fold Cross-Validation** strategy was implemented to enhance robustness. Experiments varied the number of neighbors ($n=5$ and $n=15$) to observe the impact on noise sensitivity and model "flattening".
* **$n=5$ results:** Average accuracy reached ~0.95 across most folds, but with higher variance.
* **$n=15$ results:** Improved stability with an average overfitting gap of -0.005.

## Conclusions
The experimental results underscore that **Random Forest** provides the most reliable performance for this biometric task, effectively balancing high accuracy with minimal overfitting. Future work should focus on integrating Cross-Validation within the Random Forest pipeline to further validate its stability across diverse subsets of the NIST database.