import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

# Chargement des données MNIST
(bd_en, bd_te), info = tfds.load('mnist', split=['train', 'test'], with_info=True, as_supervised=True)

info 

# Fonction de normalisation
def normaliser(image, label):
    return tf.cast(image, tf.float32)/255, label

# Appliquer la normalisation
bd_en = bd_en.map(normaliser)
bd_te = bd_te.map(normaliser)
bd_en = bd_en.shuffle(info.splits['train'].num_examples)
bd_en = bd_en.batch(128)
bd_te = bd_te.batch(128)

# Fonction d'affichage de l'image
def afficher_image(image, label):
  plt.imshow(image, cmap='gray')
  plt.title(f'{label}')
  plt.show()

for image, label in bd_en.take(1): # image -> (128, 28, 28), label -> (128,)
    afficher_image(image[0], label[0])

# Définition du modèle
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28, 1)), # (28, 28, 1) -> (784,)
    tf.keras.layers.Dense(128, activation='relu'), # (784,) -> (128,)
    # w = x1*w1 + x2*w2 + ... + x784*w784 + b
    tf.keras.layers.Dense(10, activation='softmax') # (128,) -> (10,)
])
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(bd_en, epochs=5, validation_data=bd_te)

for image, label in bd_te.take(1):
    afficher_image(image[1], label[1])
    print(np.argmax(model.predict(image)[1]), model.predict(image)[1])