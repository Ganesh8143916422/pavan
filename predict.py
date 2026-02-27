import numpy as np
import cv2
import random

labels = ['ht1', 'ht2', 'nt', 'pt']

def preprocess(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    return img

def run_prediction(path, model_name):
    """
    TEMPORARY DEMO MODE
    (No trained models required)
    """

    # fake prediction for demo
    predicted_class = random.choice(labels)
    confidence = round(random.uniform(0.85, 0.97), 2)

    return predicted_class, confidence
