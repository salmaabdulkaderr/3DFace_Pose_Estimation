import cv2
import math
import numpy as np
import mediapipe as mp
import pickle

# Load trained model
multi_output_regressor = pickle.load(open("SVR_multi_output.sav", "rb"))

# MediaPipe FaceMesh
faceModule = mp.solutions.face_mesh

def preprocess(face, width=450, height=450):
    x_val = [lm.x * width for lm in face.landmark]
    y_val = [lm.y * height for lm in face.landmark]
    x_val = np.array(x_val) - np.mean(x_val)
    y_val = np.array(y_val) - np.mean(y_val)
    x_val = x_val / x_val.max()
    y_val = y_val / y_val.max()
    return np.concatenate([x_val, y_val])

def draw_axis(img, pitch, yaw, roll, tdx=None, tdy=None, size=100):
    yaw = -yaw
    if tdx is None or tdy is None:
        height, width = img.shape[:2]
        tdx = width / 2
        tdy = height / 2
    x1 = size*(math.cos(yaw)*math.cos(roll)) + tdx
    y1 = size*(math.cos(pitch)*math.sin(roll)+math.cos(roll)*math.sin(pitch)*math.sin(yaw)) + tdy
    x2 = size*(-math.cos(yaw)*math.sin(roll)) + tdx
    y2 = size*(math.cos(pitch)*math.cos(roll)-math.sin(pitch)*math.sin(yaw)*math.sin(roll)) + tdy
    x3 = size*(math.sin(yaw)) + tdx
    y3 = size*(-math.cos(yaw)*math.sin(pitch)) + tdy
    cv2.line(img, (int(tdx), int(tdy)), (int(x1), int(y1)), (0,0,255), 2)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2), int(y2)), (0,255,0), 2)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3), int(y3)), (255,0,0), 2)
    return img

def predict_and_draw(input_path, output_path):
    image = cv2.imread(input_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with faceModule.FaceMesh(static_image_mode=True) as face_mesh:
        results = face_mesh.process(image_rgb)
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0]
        h, w = image_rgb.shape[:2]
        tdx = int(landmarks.landmark[1].x * w)
        tdy = int(landmarks.landmark[1].y * h)
        X_img = preprocess(landmarks).reshape(1, -1)
        pred = multi_output_regressor.predict(X_img)[0]
        yaw, pitch, roll = pred[0], pred[1], pred[2]
        image = draw_axis(image, pitch, yaw, roll, tdx, tdy)
        cv2.imwrite(output_path, image)

def predict_and_draw_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    with faceModule.FaceMesh(static_image_mode=False, max_num_faces=1) as face_mesh:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(image_rgb)
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                h, w = image_rgb.shape[:2]
                tdx = int(landmarks.landmark[1].x * w)
                tdy = int(landmarks.landmark[1].y * h)
                X_img = preprocess(landmarks).reshape(1, -1)
                pred = multi_output_regressor.predict(X_img)[0]
                yaw, pitch, roll = pred[0], pred[1], pred[2]
                frame = draw_axis(frame, pitch, yaw, roll, tdx, tdy)
            out.write(frame)
    cap.release()
    out.release()
