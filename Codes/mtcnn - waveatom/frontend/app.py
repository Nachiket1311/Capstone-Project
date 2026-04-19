import sys
import os

# Fix backend import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import cv2
import numpy as np
from datetime import datetime

from backend.detector import detect_faces
from backend.recognizer import get_embedding
from backend.fusion import fuse_features
from backend.database import load_db, save_db
from backend.recognition import recognize_user, build_faiss_index
from backend.attendance import mark_attendance

st.title("CCTV Attendance System")

# Load database
users = load_db()

# Build FAISS index
build_faiss_index()

option = st.sidebar.selectbox(
    "Select Mode",
    ["Register User", "Delete User", "Modify User", "Live Camera", "Test Video"]
)

# ----------------------------------
# REGISTER USER
# ----------------------------------

if option == "Register User":

    st.header("Register New User")

    name = st.text_input("Enter Name")

    img_file = st.file_uploader("Upload Face Image", type=["jpg", "png", "jpeg"])

    if st.button("Register"):

        if name == "" or img_file is None:
            st.warning("Please provide name and image")
        else:

            file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, 1)

            faces = detect_faces(frame)

            if len(faces) == 0:
                st.error("No face detected")
            else:

                (x, y, w, h) = faces[0]
                face = frame[y:y+h, x:x+w]

                emb = get_embedding(face)
                fused = fuse_features(face, emb)

                users[name] = fused.tolist()
                save_db(users)

                build_faiss_index()

                st.success(f"{name} registered successfully")

# ----------------------------------
# DELETE USER
# ----------------------------------

elif option == "Delete User":

    st.header("Delete User")

    name = st.text_input("Enter name to delete")

    if st.button("Delete"):

        if name in users:

            del users[name]
            save_db(users)

            build_faiss_index()

            st.success(f"{name} deleted")

        else:

            st.error("User not found")

# ----------------------------------
# MODIFY USER
# ----------------------------------

elif option == "Modify User":

    st.header("Modify User")

    name = st.text_input("Enter name")

    img_file = st.file_uploader("Upload new image", type=["jpg", "png", "jpeg"])

    if st.button("Modify"):

        if name not in users:
            st.error("User not found")

        elif img_file is None:
            st.warning("Upload image")

        else:

            file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, 1)

            faces = detect_faces(frame)

            if len(faces) == 0:
                st.error("No face detected")

            else:

                (x, y, w, h) = faces[0]
                face = frame[y:y+h, x:x+w]

                emb = get_embedding(face)
                fused = fuse_features(face, emb)

                users[name] = [fused.tolist()]
                save_db(users)

                build_faiss_index()

                st.success("User updated")

# ----------------------------------
# LIVE CAMERA
# ----------------------------------
elif option == "Live Camera":

    st.header("Live Camera")

    run = st.checkbox("Start Camera")

    frame_window = st.image([])

    camera = cv2.VideoCapture(0)

    while run:

        ret, frame = camera.read()

        if not ret:
            break

        faces = detect_faces(frame)

        for (x,y,w,h) in faces:

            face = frame[y:y+h, x:x+w]

            # check valid face crop
            if face is None or face.size == 0:
                continue

            if face.shape[0] < 20 or face.shape[1] < 20:
                continue

            emb = get_embedding(face)

            fused = fuse_features(face, emb)

            name, score, second_score = recognize_user(fused)

            # draw box
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            cv2.putText(frame,
                        f"{name} ({score:.2f})",
                        (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,0),
                        2)

            if name != "Unknown" and score > 0.85 and (score - second_score) > 0.1:
                # Save proof image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                proof_filename = f"{name}_{timestamp}.jpg"
                proof_path = os.path.join(os.path.dirname(__file__), "..", "attendance_proofs", proof_filename)
                cv2.imwrite(proof_path, face)  # Save the face crop
                mark_attendance(name, proof_path)

        frame_window.image(frame, channels="BGR")

    camera.release()
# ----------------------------------
# VIDEO TESTING
# ----------------------------------

elif option == "Test Video":

    st.header("Test Video")

    video = st.file_uploader("Upload Video", type=["mp4","avi","mov"])

    if video is not None:

        tfile = open("temp.mp4","wb")
        tfile.write(video.read())

        cap = cv2.VideoCapture("temp.mp4")

        stframe = st.empty()

        from backend.attendance import mark_attendance

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            faces = detect_faces(frame)

            for (x,y,w,h) in faces:

                face = frame[y:y+h, x:x+w]

                # check valid face crop
                if face is None or face.size == 0:
                    continue

                if face.shape[0] < 20 or face.shape[1] < 20:
                    continue

                emb = get_embedding(face)
                fused = fuse_features(face, emb)

                name, score, second_score = recognize_user(fused)

                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

                cv2.putText(frame,
                            f"{name} ({score:.2f})",
                            (x,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0,255,0),
                            2)

                if name != "Unknown" and score > 0.85 and (score - second_score) > 0.1:
                    # Save proof image
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    proof_filename = f"{name}_{timestamp}.jpg"
                    proof_path = os.path.join(os.path.dirname(__file__), "..", "attendance_proofs", proof_filename)
                    cv2.imwrite(proof_path, face)  # Save the face crop
                    mark_attendance(name, proof_path)

                if name != "Unknown":
                    mark_attendance(name)

            stframe.image(frame, channels="BGR")

        cap.release()