# Copiar este archivo a config.py (gitignored) y editar con las rutas locales.

# Datos crudos Neuralynx, montados desde el cluster (usado por scripts/01_load_from_cluster.py)
RAW_DATA_ROOT = "/network/lustre/iss02/epimicro/patients/raw/"

# .fif ya procesados, features catch22, reportes (usado por el resto de los scripts)
PROCESSED_DATA_DIR = "./data/"

# Archivo de texto con un ID de sujeto por línea (ver subject_list.example.txt)
SUBJECT_LIST_PATH = "./subject_list.txt"

# Etapas de sueño y su orden canónico (usado como base del stage_mapping en cross-night staging)
SLEEP_STAGES = ["W", "N1", "N2", "N3", "R"]

# Banda de filtrado y downsampling para la carga de EEG de superficie desde Neuralynx crudo
EEG_F_LO = 0.1
EEG_F_HI = 45
EEG_DOWNSAMPLE = 32
EEG_SAMPLE_RATE = 4096

# Duración de cada época de staging, en segundos
EPOCH_LEN_SEC = 30
