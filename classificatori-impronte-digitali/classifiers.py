import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.metrics import confusion_matrix, f1_score, precision_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
import numpy as np
import images_sd301a as sd301a
import result as r

data, labels = sd301a.data, sd301a.labels  
print("Dataset caricato.")

# Suddivisione del dataset in training e test
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.3, random_state=32, stratify=labels)

# Controlla se y_test contiene entrambe le classi
if len(np.unique(y_test)) == 2:  
    print("Test OK: two classes detected")
else:
    print("Error: only one class detected")

# Bilanciamento del dataset di training con SMOTE
smote = SMOTE(random_state=32)
x_train_balanced, y_train_balanced = smote.fit_resample(x_train, y_train)
print("Dimensione training set bilanciato: ", len(x_train_balanced))
count_positive = np.sum(y_train_balanced == 1)
count_negative = np.sum(y_train_balanced == 0)
print("Esempi positivi: ", count_positive, " esempi negativi: ", count_negative)

# Inizializzazione dei classificatori con parametri pseudo-ottimizzati
# K-Nearest Neighbors 
clfA = KNeighborsClassifier(n_neighbors=31, weights='distance', metric='minkowski', p=2)
# Random Forest 
clfD = RandomForestClassifier(n_estimators=250, max_depth=None, min_samples_split=50, min_samples_leaf=50, bootstrap=False, random_state=96, class_weight={0: 1, 1: 5})
# Multi-layer Perceptron
clfR = MLPClassifier(hidden_layer_sizes=(100, ), activation='relu', solver='adam', alpha=0.0005, learning_rate='invscaling', max_iter=200, random_state=32)

# Addestramento dei modelli
clfA.fit(x_train_balanced, y_train_balanced)
clfD.fit(x_train_balanced, y_train_balanced)
clfR.fit(x_train_balanced, y_train_balanced)

# Etichette predette
y_pred_A = clfA.predict(x_test)
y_pred_D = clfD.predict(x_test)
y_pred_R = clfR.predict(x_test)

# Predizioni probabilistiche
y_pred_proba_A = clfA.predict_proba(x_test)[:, 1] 
y_pred_proba_D = clfD.predict_proba(x_test)[:, 1]
y_pred_proba_R = clfR.predict_proba(x_test)[:, 1]

# AUROC per ogni modello
auroc_A = metrics.roc_auc_score(y_test, y_pred_proba_A)
auroc_D = metrics.roc_auc_score(y_test, y_pred_proba_D)
auroc_R = metrics.roc_auc_score(y_test, y_pred_proba_R)

print('')

print("-----------------------------------------")
print("AUROC di KNN:", auroc_A)
print("AUROC di RandomForest:", auroc_D)
print("AUROC di MLP:", auroc_R)
print("-----------------------------------------")

print('')

# Curve ROC per ogni modello
fpr_A, tpr_A, thresholds_A = metrics.roc_curve(y_test, y_pred_proba_A)
fpr_D, tpr_D, thresholds_D = metrics.roc_curve(y_test, y_pred_proba_D)
fpr_R, tpr_R, thresholds_R = metrics.roc_curve(y_test, y_pred_proba_R)

print('')

print("-----------------------------------------")
print("Thresholds di KNN:", ', '.join([f"{t:.4f}" for t in thresholds_A]))
print("Thresholds di RandomForest:", ', '.join([f"{t:.4f}" for t in thresholds_D]))
print("Thresholds di MLP:", ', '.join([f"{t:.4f}" for t in thresholds_R]))
print("-----------------------------------------")

print('')

# Accuratezza per ogni modello sul test set
clfA_score = clfA.score(x_test, y_test)
clfD_score = clfD.score(x_test, y_test)
clfR_score = clfR.score(x_test, y_test)

# Accuratezza per ogni modello sul training set
clfA_score_training = clfA.score(x_train_balanced, y_train_balanced)
clfD_score_training = clfD.score(x_train_balanced, y_train_balanced)
clfR_score_training = clfR.score(x_train_balanced, y_train_balanced)

# Overfitting per ogni modello, se il valore differisce più di 0.1/0.2 c'è overfitting
clfA_overfitting = clfA_score_training - clfA_score
clfD_overfitting = clfD_score_training - clfD_score
clfR_overfitting = clfR_score_training - clfR_score

# Matrice di confusione per ogni modello
cm_A = confusion_matrix(y_test, y_pred_A)
cm_D = confusion_matrix(y_test, y_pred_D)
cm_R = confusion_matrix(y_test, y_pred_R)

# Misura di specificità per ogni modello
specificity_A = 1 - fpr_A
specificity_D = 1 - fpr_D
specificity_R = 1 - fpr_R

# F-measure per ogni modello
f_measure_A = f1_score(y_test, y_pred_A)
f_measure_D = f1_score(y_test, y_pred_D)
f_measure_R = f1_score(y_test, y_pred_R)

# Misura di precisione per ogni modello
precision_A = precision_score(y_test, y_pred_A, zero_division=0)
precision_D = precision_score(y_test, y_pred_D, zero_division=0)
precision_R = precision_score(y_test, y_pred_R, zero_division=0)

r.save_data(clfA_score, clfD_score, clfR_score, auroc_A, auroc_D, auroc_R, tpr_A, tpr_D, tpr_R, fpr_A, fpr_D, fpr_R, specificity_A, specificity_D, specificity_R,
            f_measure_A, f_measure_D, f_measure_R, precision_A, precision_D, precision_R, thresholds_A, thresholds_D, thresholds_R, clfA_overfitting, clfD_overfitting, clfR_overfitting)

# Tracciare la matrice di confusione
ConfusionMatrixDisplay(confusion_matrix=cm_A).plot()
plt.savefig('classificatori-impronte-digitali/res/plots/confusion_matrix_knn.png')  
plt.close()

ConfusionMatrixDisplay(confusion_matrix=cm_D).plot()
plt.savefig('classificatori-impronte-digitali/res/plots/confusion_matrix_randomforest.png')  
plt.close()

ConfusionMatrixDisplay(confusion_matrix=cm_R).plot()
plt.savefig('classificatori-impronte-digitali/res/plots/confusion_matrix_mlp.png')  
plt.close()

# Tracciare le ROC curves
plt.figure(figsize=(10, 8))
plt.plot(fpr_A, tpr_A, label=f'KNN (AUROC = {auroc_A:.2f})')
plt.plot(fpr_D, tpr_D, label=f'RandomForest (AUROC = {auroc_D:.2f})')
plt.plot(fpr_R, tpr_R, label=f'MLP (AUROC = {auroc_R:.2f})')

# Aggiungere una linea diagonale (classe casuale)
plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random (AUROC = 0.50)')

# Aggiungere etichette e titolo
plt.xlabel('FPR (False Positive Rate)')
plt.ylabel('TPR (True Positive Rate)')
plt.title('ROC Curve per i modelli')
plt.legend(loc='lower right')
plt.grid(True)
plt.savefig('classificatori-impronte-digitali/res/plots/roc_curve.png')
plt.show()
