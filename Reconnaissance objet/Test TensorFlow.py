import tensorflow
import numpy 
import cv2

model = tensorflow.keras.applications.MobileNetV2(weights='imagenet')

image = cv2.imread('E:/Projet Python/Reconnaissance objet/image1.webp')

resized = cv2.resize(image, (224,224))
resized = tensorflow.keras.preprocessing.image.img_to_array(resized)
resized = tensorflow.keras.applications.mobilenet_v2.preprocess_input(resized)

prediction = model.predict(numpy.array([resized]))
decoded_predictions = tensorflow.keras.applications.mobilenet_v2.decode_predictions(prediction, top=3)

for _, label, score in decoded_predictions[0]:
    print(f"C'est probablement {label} : avec une proba de {score}")