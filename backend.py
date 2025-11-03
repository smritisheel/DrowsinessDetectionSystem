import streamlit as st
import cv2
import time

st.set_page_config(page_title="Simple Drowsiness Detection", layout="centered")

st.title("😴 Basic Drowsiness Detection")

run = st.checkbox("Start Detection")

# Load Haar cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

if run:
    cap = cv2.VideoCapture(0)
    stframe = st.empty()

    closed_eyes_counter = 0
    warning_threshold = 30  # Number of frames with eyes closed
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            st.error("Webcam not accessible.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        eyes_detected = False

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)

            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

            if len(eyes) >= 2:
                eyes_detected = True

        # Simple logic to simulate drowsiness
        if eyes_detected:
            closed_eyes_counter = 0
        else:
            closed_eyes_counter += 1

        if closed_eyes_counter >= warning_threshold:
            cv2.putText(frame, "DROWSINESS ALERT!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        stframe.image(frame, channels="BGR")

    cap.release()
else:
    st.info("👆 Check the box above to start webcam-based drowsiness detection.")
