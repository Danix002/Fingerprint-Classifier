from skimage.feature import hog
from collections import Counter
import numpy as np
import cv2
from pathlib import Path
import os
import glob

# Funzione per caricare e preprocessare le immagini
def load_and_preprocess_images(folder):
    images = []
    labels = []
    for filename in glob.glob(f'{folder}/*.png'):
        # Conversione del percorso per compatibilità multipiattaforma
        filename = str(Path(filename))
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Il file non esiste: {filename}")
        
        # Caricamento dell'immagine
        img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Immagine non leggibile o non supportata: {filename}")
        
        if '00002223' in filename:
            label = 0
        else:
            label = 1

        img = cv2.resize(img, (128, 128))
        
        # Estrazione Histogram of Oriented Gradients (HOG)
        img_hog = hog(img, pixels_per_cell=(8, 8), cells_per_block=(2, 2), orientations=9, feature_vector=True)
        
        images.append(img_hog)
        labels.append(label)
    
    return np.array(images), np.array(labels)

# Caricamento dei dati (con etichette 0 per normali, 1 per anomalie)
data_a, labels_a = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-A/500/roll/png') 
data_b, labels_b = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-B/500/roll/png') 
data_c, labels_c = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-C/500/slap/png')
data_d, labels_d = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-D/500/plain/png') 
data_e, labels_e = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-E/500/plain/png') 
data_f, labels_f = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-F/500/slap/png')
data_g, labels_g = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-G/500/slap/png')
data_h_slap, labels_h_slap = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-H/500/slap/png')
data_h_palm, labels_h_palm = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-H/500/palm/png')
data_j, labels_j = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-J/500/plain/png')
data_k, labels_k = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-K/500/slap/png') 
data_l, labels_l = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-L/500/plain/png') 
data_m, labels_m = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-M/500/plain/png') 
data_n, labels_n = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-N/500/plain/png') 
data_p, labels_p = load_and_preprocess_images('classificatori-impronte-digitali/Dataset-Nist/images-sd301a/friction-ridge/dryrun-P/500/slap/png') 

data = np.concatenate((data_a, data_b, data_c, data_d, data_e, data_f, data_j, data_l, data_m, data_n, data_g, data_h_palm, data_h_slap, data_k, data_p), axis=0)
labels = np.concatenate((labels_a, labels_b, labels_c, labels_d, labels_e, labels_f, labels_j, labels_l, labels_m, labels_n, labels_g, labels_h_palm, labels_h_slap, labels_k, labels_p), axis=0)

print('Esempi caricati: ', len(data))

# Conta gli esempi per classe
"""class_counts = Counter(labels)
for label, count in class_counts.items():
    print(f"Classe {label}: {count} esempi")"""