import numpy as np
import keras
from keras import layers
from keras import ops
from src import config

#In the functional API, models are created by specifying their inputs and outputs in a graph of layers. 
# That means that a single graph of layers can be used to generate multiple models.

def convolution_block(x,filters):
    x = layers.Conv2D(filters, config.KERNEL, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(config.POOL)(x)
    return x

def build_cnn():
    inputs = keras.Input(shape=config.INPUT_SHAPE)
    x = inputs
    for filter in config.FILTERS:
        x = convolution_block(x,filter)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(config.DROPOUT)(x)
    
    outputs = layers.Dense(len(config.CLASS_NAMES),activation="softmax")(x) #soft max since multi-class calification
    model = keras.Model(inputs=inputs, outputs=outputs, name="cnn_model")
    return model


#    model.summary()


#    keras.utils.plot_model(model, "model.png")