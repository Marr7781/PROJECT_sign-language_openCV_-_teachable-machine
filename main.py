import cv2
from cvzone.HandTrackingModule import HandDetector
from mediapipe.tasks import python
import mediapipe as mp
import numpy as np
import math
from teachable_machine import TeachableMachine

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector_for_landmarks = mp.tasks.vision.HandLandmarker.create_from_options(options)

mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles
mp_hands_connection = mp.tasks.vision.HandLandmarksConnections

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

#define teachable machine
tm = TeachableMachine(
    model_path="model/keras_model.h5",
    labels_file_path="model/labels.txt"
)

labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']

def drawLandmarks(mp_img, detection_result):
    img_copy = np.copy(mp_img)
    for hand_landmarks in detection_result.hand_landmarks:
        mp_drawing.draw_landmarks(
            img_copy, hand_landmarks,
            mp_hands_connection.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )
    return img_copy

def detect_hands(img):
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    detection_result = detector_for_landmarks.detect(mp_img)
    drawn_img = drawLandmarks(mp_img.numpy_view(), detection_result)
    return cv2.cvtColor(drawn_img, cv2.COLOR_RGB2BGR)

offset = 20
imgSize = 300

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print('camera not working')
        break

    img_with_landmarks = detect_hands(frame)
    hands, img_final = detector.findHands(img_with_landmarks, draw=True)

    if hands:
        x, y, w, h = hands[0]['bbox']
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        H, W = img_final.shape[:2]

        imgCrop = img_final[max(0, y-offset):min(H, y+h+offset),
                            max(0, x-offset):min(W, x+w+offset)]

        if imgCrop.size > 0:
            ch, cw = imgCrop.shape[:2]

            if ch >= cw:
                new_h = imgSize
                new_w = max(1, math.ceil(imgSize*cw/ch))
            else:
                new_w = imgSize
                new_h = max(1, math.ceil(imgSize*ch/cw))

            imgResized = cv2.resize(imgCrop, (new_w, new_h))
            rh, rw = imgResized.shape[:2]
            yGap = (imgSize - rh)//2
            xGap = (imgSize - rw)//2
            imgWhite[yGap:yGap+rh, xGap:xGap+rw] = imgResized

            temp_path = "temp_crop.jpg"
            cv2.imwrite(temp_path, imgWhite)
            result = tm.classify_image(temp_path)
            print(result["class_name"], result["class_confidence"])

            cv2.imshow('crop', imgCrop)
            cv2.imshow('img', imgWhite)

    cv2.imshow('hand-sign', img_final)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()