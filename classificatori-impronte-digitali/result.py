import json
import numpy as np

def save_data(clfA_score, clfD_score, clfR_score, auroc_A, auroc_D, auroc_R, tpr_A, tpr_D, tpr_R, fpr_A, fpr_D, fpr_R, specificity_A, specificity_D, specificity_R, 
              f_measure_A, f_measure_D, f_measure_R, precision_A, precision_D, precision_R, thresholds_A, thresholds_D, thresholds_R, clfA_overfitting, clfD_overfitting, clfR_overfitting):
    
    precision_A = precision_A.tolist() if isinstance(precision_A, np.ndarray) else precision_A
    precision_D = precision_D.tolist() if isinstance(precision_D, np.ndarray) else precision_D
    precision_R = precision_R.tolist() if isinstance(precision_R, np.ndarray) else precision_R  

    f_measure_A = f_measure_A.tolist() if isinstance(f_measure_A, np.ndarray) else f_measure_A
    f_measure_D = f_measure_D.tolist() if isinstance(f_measure_D, np.ndarray) else f_measure_D
    f_measure_R = f_measure_R.tolist() if isinstance(f_measure_R, np.ndarray) else f_measure_R

    # Dizionario per salvare i dati
    risultati = {
        "accuratezza": {
            "KNN": clfA_score,
            "RandomForest": clfD_score,
            "MLP": clfR_score
        },
        "auroc": {
            "KNN": auroc_A,
            "RandomForest": auroc_D,
            "MLP": auroc_R
        },
        "tpr": {
            "KNN": [round(t, 4) for t in tpr_A],
            "RandomForest": [round(t, 4) for t in tpr_D],
            "MLP": [round(t, 4) for t in tpr_R]
        },
        "fpr": {
            "KNN": [round(t, 4) for t in fpr_A],
            "RandomForest": [round(t, 4) for t in fpr_D],
            "MLP": [round(t, 4) for t in fpr_R]
        },
        "specificity": {
            "KNN": [round(t, 4) for t in specificity_A],
            "RandomForest": [round(t, 4) for t in specificity_D],
            "MLP": [round(t, 4) for t in specificity_R]
        },
        "precision": {
            "KNN": precision_A,
            "RandomForest": precision_D,
            "MLP": precision_R
        },
        "f-measure": {
            "KNN": f_measure_A,
            "RandomForest": f_measure_D,
            "MLP": f_measure_R
        },
        "thresholds": {
            "KNN": [round(t, 4) for t in thresholds_A],
            "RandomForest": [round(t, 4) for t in thresholds_D],
            "MLP": [round(t, 4) for t in thresholds_R]
        },
        "overfitting": {
            "KNN": clfA_overfitting,
            "RandomForest": clfD_overfitting,
            "MLP": clfR_overfitting
        }
    }

    # Salvataggio su file JSON
    with open("classificatori-impronte-digitali/res/model_results.json", "w") as file:
        json.dump(risultati, file, indent=4)

    print("Dati salvati in 'model_results.json'")
