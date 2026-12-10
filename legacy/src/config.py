# add paths here and other variable stuff to make it easy to change
import os

#Paths
SRC = "/content/drive/Othercomputers/My PC/Thesis/thesis-code/src"
DATA = "/content/UrbanSound8K"
BASE = "/content/drive/MyDrive/thesis"
RAW = "/content/drive/Othercomputers/My PC/Thesis/thesis-code/data"

#in drive
OUTPUTS = os.path.join(BASE, "outputs")
FEATURES = os.path.join(OUTPUTS, "features")
RESULTS = os.path.join(OUTPUTS, "results")
MODELS = os.path.join(OUTPUTS, "models")
TABLES = os.path.join(OUTPUTS, "tables", "tidy")
FIGURES = os.path.join(OUTPUTS, "figures", "tidy")
TABLES_OLD = os.path.join(OUTPUTS, "tables")
FIGURES_OLD = os.path.join(OUTPUTS, "figures")

#gotten randomly from dice roll 
SEED = 12

#Parameters used
N_CLIPS = 8732
N_FOLDS = 10
CLASS_NAMES = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling", "engine_idling", "gun_shot", "jackhammer", "siren", "street_music",]
CLASS_NAMES_SHORT = ["AC", "CH", "CP", "DB", "DR", "EI", "GS", "JH", "SI", "SM",]

SR = 22050
CLIP_SAMPLES = 88200
N_FFT = 2048
HOP = 512
N_MELS = 128
N_FRAMES = 1 + int (CLIP_SAMPLES/HOP)

#for the SVM
N_MFCC = 20 

#Matplotlib
CMAP = "PuBu"
SVM_COLOUR = "#308CBE"
CNN_COLOUR = "#6A994E"
WRONG_COLOUR = "#A65755"
NEUTRAL_COLOUR = "#C4C4C4"
HIGHLIGHT_COLOUR = "#D9A404"
GENERAL_COLOUR = "#1D80B8"
DISCRETE_GRADIENT = ['#9AB8D8','#5B9FC9','#1D80B8','#04659E','#02466F']

#CNN
INPUT_SHAPE = (N_MELS, N_FRAMES, 1)
FILTERS = (32, 64, 128, 128)
KERNEL = 3
POOL  = 2
DROPOUT = 0.5 #Piczak
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_EPOCHS = 50
PATIENCE = 10
