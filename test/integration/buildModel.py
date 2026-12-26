import tensorflow as tf

def buildModel(workerData, inputShape):
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(workerData["phenotype"].get("hiddenLayerUnits", 8), activation="relu"),
        tf.keras.layers.Dense(1)])
    m.compile(optimizer=tf.keras.optimizers.Adam(workerData["phenotype"].get("learningRate", 0.01)), loss="mse")
    return m
