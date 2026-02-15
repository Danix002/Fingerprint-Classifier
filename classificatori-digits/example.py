import matplotlib.pyplot as plt
from sklearn import datasets, metrics
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import regola_del_trapezio as t
import numpy as np

# Inizializzazione dei classificatori
clfA = KNeighborsClassifier(10)
clfD = RandomForestClassifier(max_depth=10, n_estimators=10)
clfR = MLPClassifier(alpha=1, max_iter=1000)

# Preparazione del dataset
digits = datasets.load_digits()
n_samples = len(digits.images)
data = digits.images.reshape((n_samples, -1))

# Modifica dei target (anomaly=3)
anomaly = 3 # i numeri 3 sono considerati come anomalie 
digits.target = np.where(digits.target == anomaly, 1, 0)

# Suddivisione del dataset in training e test
X_train, X_test, y_train, y_test = train_test_split(data, digits.target, test_size=0.3, random_state=42)

# Addestramento dei modelli
clfA.fit(X_train, y_train)
clfD.fit(X_train, y_train)
clfR.fit(X_train, y_train)

# Previsioni (probabilità)
y_pred_proba_A = clfA.predict_proba(X_test)[:, 1]  # Probabilità classe 1
y_pred_proba_D = clfD.predict_proba(X_test)[:, 1]
y_pred_proba_R = clfR.predict_proba(X_test)[:, 1]

# Calcolo AUC-ROC con il modulo metrics
auc_A_metrics = metrics.roc_auc_score(y_test, y_pred_proba_A)
auc_D_metrics = metrics.roc_auc_score(y_test, y_pred_proba_D)
auc_R_metrics = metrics.roc_auc_score(y_test, y_pred_proba_R)

print(f'AUC-ROC Metrics KNeighbors: {auc_A_metrics}')
print(f'AUC-ROC Metrics RandomForest: {auc_D_metrics}')
print(f'AUC-ROC Metrics MLP: {auc_R_metrics}')
print(' ')

auc_A, auc_D, auc_R = t.initialization_of_value(y_test=y_test, y_pred_proba_A=y_pred_proba_A, y_pred_proba_D=y_pred_proba_D, y_pred_proba_R=y_pred_proba_R)

# Calcolo della ROC curve e AUC-ROC per ciascun modello

fpr_A, tpr_A, _ = metrics.roc_curve(y_test, y_pred_proba_A)
fpr_D, tpr_D, _ = metrics.roc_curve(y_test, y_pred_proba_D)
fpr_R, tpr_R, _ = metrics.roc_curve(y_test, y_pred_proba_R)

# Plot delle ROC curves
plt.figure(figsize=(8, 6))
plt.plot(fpr_A, tpr_A, label=f'KNeighbors (AUC = {auc_A:.2f})', color='blue')
plt.plot(fpr_D, tpr_D, label=f'RandomForest (AUC = {auc_D:.2f})', color='green')
plt.plot(fpr_R, tpr_R, label=f'MLP (AUC = {auc_R:.2f})', color='red')

# Aggiungi una linea diagonale che rappresenta un classificatore casuale
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')

# Etichette e titoli
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')

# Mostra il grafico
plt.grid(True)
plt.show()
