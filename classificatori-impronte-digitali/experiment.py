import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
import json
import numpy as np
import images_sd301a as sd301a

data, labels = sd301a.data, sd301a.labels  
print("Dataset caricato.")
count_positive = np.sum(labels == 1)
count_negative = np.sum(labels == 0)
print("Esempi positivi: ", count_positive, " esempi negativi: ", count_negative)

# K-Nearest Neighbors 
n_neighbors = 5
clfA = KNeighborsClassifier(n_neighbors=n_neighbors, weights='distance')

clfA.fit(data, labels)

cv = StratifiedKFold(n_splits=5)

scores = cross_val_score(clfA, data, labels, cv=cv)
print(scores)

y_pred = cross_val_predict(clfA, data, labels, cv=cv, method='predict')
y_prob = cross_val_predict(clfA, data, labels, cv=cv, method='predict_proba')

# Salvataggio dei risultati per ogni fold
fig, axes = plt.subplots(3, 2, figsize=(12, 18))  # Layout per 5 fold
axes = axes.flatten()

# Per salvare i risultati
train_aurocs = []
test_aurocs = []

fold = 0

for train_idx, test_idx in cv.split(data, labels):
    # Etichette reali e previsioni per il fold corrente test e AUROC
    y_test = labels[test_idx]
    y_test_pred = y_pred[test_idx]
    y_test_prob = y_prob[test_idx, 1]  
    
    test_auroc = metrics.roc_auc_score(y_test, y_test_prob)
    print(f"Fold {fold + 1}: AUROC = {test_auroc:.4f}")
    test_aurocs.append(test_auroc)
    
    # Etichette reali e previsioni per il fold corrente training e AUROC
    y_train = labels[train_idx]
    y_train_pred = y_pred[train_idx]
    y_train_prob = y_prob[train_idx, 1] 

    train_auroc = metrics.roc_auc_score(y_train, y_train_prob)
    train_aurocs.append(train_auroc)

    # Matrice di confusione
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"Fold {fold + 1}: Confusion Matrix:\n{cm}")
    
    # Visualizzazione della matrice di confusione
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(labels))
    disp.plot(ax=axes[fold], cmap=plt.cm.Blues)
    axes[fold].set_title(f"Fold {fold + 1}: AUROC = {test_auroc:.4f}")
    
    fold += 1

# Disattiva eventuali sottotrame vuote
if fold < len(axes):
    for i in range(fold, len(axes)):
        axes[i].axis('off')

# Calcolo della media e deviazione standard delle AUROC
train_mean = np.mean(train_aurocs)
test_mean = np.mean(test_aurocs)

print(f"Overfitting gap (media): {train_mean - test_mean:.4f}")

# Salva la figura su file
plt.tight_layout()
plt.savefig("classificatori-impronte-digitali/res/plots/confusion_matrices_and_auroc_experiment.png")
print("Risultati salvati in 'confusion_matrices_and_auroc.png'")

# Dizionario per salvare i dati
risultati = {
    "number of neighbors": {
        "Neighbors": n_neighbors
    },
    "overfitting": {
        "fold 1": (train_aurocs[0] - test_aurocs[0]),
        "fold 2": (train_aurocs[1] - test_aurocs[1]),
        "fold 3": (train_aurocs[2] - test_aurocs[2]),
        "fold 4": (train_aurocs[3] - test_aurocs[3]),
        "fold 5": (train_aurocs[4] - test_aurocs[4]),
        "overfitting gap (media)": (train_mean - test_mean)
    },
    "scores": {
        "Fold i": [round(t, 5) for t in scores]
    }
}

# Salvataggio su file JSON
with open("classificatori-impronte-digitali/res/experiment_result.json", "w") as file:
    json.dump(risultati, file, indent=4)

print("Dati salvati in 'experiment_result.json'")