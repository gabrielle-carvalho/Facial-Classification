from __future__ import print_function, division
import warnings
warnings.filterwarnings("ignore")
import os.path
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import torchvision
from torchvision import models, transforms
import dlib
import os
from datetime import datetime
import cv2
import time

SAVE_DETECTED_AT = "detected_faces"
NUM_FRAMES_MEDIA = 10 

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_models_once(device):
    """
    Carrega os modelos apenas uma vez no início para o script ser rápido no loop.
    """
    print("A carregar modelos de IA... (isto acontece só uma vez)")
    
    # Modelo 7 classes (Raça principal)
    model_fair_7 = models.resnet34(pretrained=True)
    model_fair_7.fc = nn.Linear(model_fair_7.fc.in_features, 18)
    model_fair_7.load_state_dict(torch.load('fair_face_models/fairface_alldata_20191111.pt', map_location=device))
    model_fair_7 = model_fair_7.to(device)
    model_fair_7.eval()

    # Modelo 4 classes (Opcional, mas carregamos para consistência)
    model_fair_4 = models.resnet34(pretrained=True)
    model_fair_4.fc = nn.Linear(model_fair_4.fc.in_features, 18)
    model_fair_4.load_state_dict(torch.load('fair_face_models/fairface_alldata_4race_20191111.pt', map_location=device))
    model_fair_4 = model_fair_4.to(device)
    model_fair_4.eval()
    
    return model_fair_7, model_fair_4

def analyze_single_frame(img_bgr, detector, sp, model7, device, trans):
    """
    Analisa um frame e retorna as PROBABILIDADES MATEMÁTICAS (números), não o texto final.
    """
    # Converter BGR (OpenCV) para RGB (Dlib/Torch)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # resize para detetar mais rápido se a imagem for gigante
    old_height, old_width, _ = img_rgb.shape
    max_size = 800
    scale = 1.0
    if old_width > max_size:
        scale = max_size / old_width
        img_small = cv2.resize(img_rgb, (0,0), fx=scale, fy=scale)
    else:
        img_small = img_rgb
    
    img_dlib = img_small 
    
    dets = detector(img_dlib, 1)
    if len(dets) == 0:
        return None

    # Pegamos a primeira face
    d = dets[0]
    rect = d.rect
    
    # Ajustar coordenadas se fizemos resize
    if scale != 1.0:
        l = int(rect.left() / scale)
        t = int(rect.top() / scale)
        r = int(rect.right() / scale)
        b = int(rect.bottom() / scale)
        rect_original = dlib.rectangle(l, t, r, b)
    else:
        rect_original = rect

    shape = sp(img_rgb, rect_original)
    
    face_chip = dlib.get_face_chip(img_rgb, shape, size=224, padding=0.25)
    
    face_pil = transforms.ToPILImage()(face_chip)
    input_tensor = trans(face_pil).view(1, 3, 224, 224).to(device)
    
    # Inferência
    outputs = model7(input_tensor).cpu().detach().numpy().squeeze()
    
    # Calcular probabilidades (Softmax)
    # outputs[:7] = Race 7
    # outputs[7:9] = Gender
    # outputs[9:18] = Age
    
    race_probs = np.exp(outputs[:7]) / np.sum(np.exp(outputs[:7]))
    gender_probs = np.exp(outputs[7:9]) / np.sum(np.exp(outputs[7:9]))
    age_probs = np.exp(outputs[9:18]) / np.sum(np.exp(outputs[9:18]))
    
    return {
        'race': race_probs,
        'gender': gender_probs,
        'age': age_probs,
        'bbox': [rect_original.left(), rect_original.top(), rect_original.right(), rect_original.bottom()]
    }

def save_final_result(img, bbox, avg_data, filename):
    races = ['White', 'Black', 'Latino_Hispanic', 'East Asian', 'Southeast Asian', 'Indian', 'Middle Eastern']
    genders = ['Male', 'Female']
    ages = ['0-2', '3-9', '10-19', '20-29', '30-39', '40-49', '50-59', '60-69', '70+']

    race_idx = np.argmax(avg_data['race'])
    gender_idx = np.argmax(avg_data['gender'])
    age_idx = np.argmax(avg_data['age'])
    
    text_race = races[race_idx]
    text_gender = genders[gender_idx]
    text_age = ages[age_idx]
    
    l, t, r, b = bbox
    cv2.rectangle(img, (l, t), (r, b), (0, 255, 0), 2)
    
    label = f"{text_race}, {text_gender}, {text_age}"
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thick = 2
    (w, h), _ = cv2.getTextSize(label, font, scale, thick)
    
    cv2.rectangle(img, (l, t - 25), (l + w, t), (0, 0, 0), -1)
    cv2.putText(img, label, (l, t - 5), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.imwrite(filename, img)
    print(f"\nResultado salvo em: {filename}")
    
    df = pd.DataFrame([{
        'filename': filename,
        'race': text_race,
        'gender': text_gender,
        'age': text_age,
        'confidence_race': avg_data['race'][race_idx]
    }])
    df.to_csv("last_detection.csv", index=False)

if __name__ == "__main__":
    ensure_dir(SAVE_DETECTED_AT)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_IMAGE_NAME = os.path.join(SAVE_DETECTED_AT, f"RESULTADO_{timestamp}.jpg")

    device = get_device()
    m7, m4 = load_models_once(device)
    
    cnn_face_detector = dlib.cnn_face_detection_model_v1('dlib_models/mmod_human_face_detector.dat')
    sp = dlib.shape_predictor('dlib_models/shape_predictor_5_face_landmarks.dat')
    
    trans = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("A ligar câmara...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro na câmara!")
        exit()
        
    for _ in range(15): cap.read()
    print(f"A capturar e analisar {NUM_FRAMES_MEDIA} frames")
    
    acc_race = np.zeros(7)
    acc_gender = np.zeros(2)
    acc_age = np.zeros(9)
    valid_count = 0
    last_frame = None
    last_bbox = None
    
    for i in range(NUM_FRAMES_MEDIA):
        ret, frame = cap.read()
        if not ret: continue
        
        result = analyze_single_frame(frame, cnn_face_detector, sp, m7, device, trans)
        
        if result:
            acc_race += result['race']
            acc_gender += result['gender']
            acc_age += result['age']
            
            last_frame = frame
            last_bbox = result['bbox']
            valid_count += 1
            print(".", end="", flush=True)
        else:
            print("x", end="", flush=True)
            
    cap.release()
    
    if valid_count > 0: # Calc Média
        avg_data = {
            'race': acc_race / valid_count,
            'gender': acc_gender / valid_count,
            'age': acc_age / valid_count
        }
        
        save_final_result(last_frame, last_bbox, avg_data, OUTPUT_IMAGE_NAME)
    else:
        print("\nNão foi possível detetar faces suficientes para uma média confiável.")