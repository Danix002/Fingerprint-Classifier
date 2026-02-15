import numpy as np

# Funzione per calcolare l'area del trapezio
def trapezoid(FPprev, FP, TPprev, TP):
    return ((FP - FPprev) * (TP + TPprev))/2 

# Funzione per calcolare manualmente l'AUC-ROC
def manual_auc_roc(y_true, y_scores):
    # Ordina i punteggi e i veri valori
    sorted_indices = np.argsort(y_scores)[::-1]  # Ordine decrescente
    y_true_sorted = y_true[sorted_indices]
    
    # Inizializzazione dei contatori
    FP = TP = 0
    FPprev = TPprev = 0
    A = 0  # Area
    P = sum(y_true)  # Numero di positivi
    N = len(y_true) - P  # Numero di negativi
    scoreprev = -np.inf  # Valore iniziale per il punteggio precedente

    # Ciclo attraverso il set di test ordinato
    for i in range(len(y_true_sorted)):
        if y_scores[sorted_indices[i]] != scoreprev:
            # Aggiungi l'area del trapezio se ci sono cambiamenti nei punteggi
            A += trapezoid(FPprev, FP, TPprev, TP)
            scoreprev = y_scores[sorted_indices[i]]  # Aggiorna il punteggio precedente
            FPprev = FP  # Aggiorna FP precedente
            TPprev = TP  # Aggiorna TP precedente

        # Aggiorna i contatori
        if y_true_sorted[i] == 1:  # Classe positiva
            TP += 1
        else:  # Classe negativa
            FP += 1

    # Aggiungi l'ultimo trapezio
    A += trapezoid(FPprev, FP, TPprev, TP)

    return A / (P * N) if P * N > 0 else 0  

def initialization_of_value(y_test, y_pred_proba_A, y_pred_proba_D, y_pred_proba_R):
# Utilizza le probabilità calcolate in precedenza
    manual_auc_A = manual_auc_roc(y_test, y_pred_proba_A)
    manual_auc_D = manual_auc_roc(y_test, y_pred_proba_D)
    manual_auc_R = manual_auc_roc(y_test, y_pred_proba_R)

    print(f'AUC-ROC Manuale KNeighbors: {manual_auc_A}')
    print(f'AUC-ROC Manuale RandomForest: {manual_auc_D}')
    print(f'AUC-ROC Manuale MLP: {manual_auc_R}')

    return manual_auc_A, manual_auc_D, manual_auc_R
