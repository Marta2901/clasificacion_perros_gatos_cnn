import tensorflow as tf
import os 
from modelo import crear_modelo
from preprocesamiento import preprocesamiento_imagen
from evaluacion import evaluar_modelo

train_ds = tf.keras.utils.image_dataset_from_directory(
    "../datos",
    validation_split=0.3,
    subset="trining",
    seed=42,
    image_size=(128, 128),
    batchh_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "../datos",
    subset="validation",
    seed=42,
    image_size=(128, 128),
    batch_size=32
)

train_ds = train_ds.map(lambda x, y: (x/255.0, y))
val_ds = val_ds.map(lambda x, y: (x/255.0, y))

modelo = crear_modelo()
history = modelo.fit(train_ds, validation_data=val_ds, epochs=4)

evaluar_modelo(history)

#Predicción manuual
while True:
    nombre = input("Introduce imagen o 'salir': ")
    if nombre == "salir":
        break

    img = preprocesamiento_imagen(f"../pruebas/{nombre}")
    if img is not None:
        img = tf.expand_dims(img, axis=0)
        pred = modelo.predict(img)

        if pred[0][0] > 0.5:
            print("Es un PERRO")
        else:
            print("Es un GATO")