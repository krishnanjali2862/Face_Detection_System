import cv2
import mediapipe as mp
import numpy as np
import os
import time
from datetime import datetime

# =========================================================
# INITIALIZE MEDIAPIPE
# =========================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =========================================================
# OUTPUT FOLDERS
# =========================================================

output_folder = "detected_output"
face_folder = os.path.join(output_folder, "faces")

os.makedirs(output_folder, exist_ok=True)
os.makedirs(face_folder, exist_ok=True)

# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("========================================")
print("AI FACE + EYE + IRIS TRACKING SYSTEM")
print("========================================")
print("Controls:")
print("F -> Toggle Face Detection")
print("E -> Toggle Eye Detection")
print("I -> Toggle Iris Detection")
print("S -> Save Image")
print("Q -> Quit")
print("========================================")

# =========================================================
# COLORS
# =========================================================

FACE_COLOR = (180, 120, 255)
EYE_COLOR = (120, 220, 180)
IRIS_COLOR = (255, 190, 120)

FACE_COUNT_COLOR = (255, 220, 120)
BLINK_COLOR = (255, 120, 120)
MOVE_COLOR = (120, 255, 220)

DATE_COLOR = (255, 210, 170)
TIME_COLOR = (170, 220, 255)

SAVE_COLOR = (120, 255, 120)

# =========================================================
# LANDMARKS
# =========================================================

LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]

LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]

LEFT_TOP = 159
LEFT_BOTTOM = 145

RIGHT_TOP = 386
RIGHT_BOTTOM = 374

# =========================================================
# VARIABLES
# =========================================================

blink_count = 0
blink_detected = False

show_saved = False
saved_time = 0

show_face = True
show_eye = True
show_iris = True

# =========================================================
# MAIN LOOP
# =========================================================

while True:

    success, frame = cap.read()

    if not success:
        print("Camera Error")
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    # Smooth frame
    frame = cv2.GaussianBlur(frame, (3, 3), 0)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Process frame
    results = face_mesh.process(rgb_frame)

    frame_height, frame_width, _ = frame.shape

    face_count = 0
    saved_faces = []

    movement = "Looking Center"

    # =====================================================
    # DATE & TIME
    # =====================================================

    current_date = datetime.now().strftime(
        "%d-%m-%Y"
    )

    current_time = datetime.now().strftime(
        "%I:%M:%S %p"
    )

    # =====================================================
    # FACE DETECTION
    # =====================================================

    if results.multi_face_landmarks:

        face_count = len(results.multi_face_landmarks)

        for face_landmarks in results.multi_face_landmarks:

            mesh_points = np.array([

                np.multiply(
                    [p.x, p.y],
                    [frame_width, frame_height]
                ).astype(int)

                for p in face_landmarks.landmark

            ])

            # =================================================
            # FACE BOX
            # =================================================

            x_min = np.min(mesh_points[:, 0])
            y_min = np.min(mesh_points[:, 1])

            x_max = np.max(mesh_points[:, 0])
            y_max = np.max(mesh_points[:, 1])

            padding = 20

            x_min = max(x_min - padding, 0)
            y_min = max(y_min - padding, 0)

            x_max = min(x_max + padding, frame_width)
            y_max = min(y_max + padding, frame_height)

            # Save face crop
            face_crop = frame[
                y_min:y_max,
                x_min:x_max
            ]

            saved_faces.append(face_crop)

            # =================================================
            # FACE DISPLAY
            # =================================================

            if show_face:

                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    FACE_COLOR,
                    2
                )

                cv2.putText(
                    frame,
                    "Face",
                    (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    FACE_COLOR,
                    2
                )

            # =================================================
            # EYE DETECTION
            # =================================================

            left_eye_left = mesh_points[LEFT_EYE[0]]
            left_eye_right = mesh_points[LEFT_EYE[1]]

            right_eye_left = mesh_points[RIGHT_EYE[0]]
            right_eye_right = mesh_points[RIGHT_EYE[1]]

            if show_eye:

                # Left Eye
                cv2.rectangle(
                    frame,
                    (left_eye_left[0] - 20, left_eye_left[1] - 20),
                    (left_eye_right[0] + 20, left_eye_right[1] + 20),
                    EYE_COLOR,
                    2
                )

                cv2.putText(
                    frame,
                    "Eye",
                    (left_eye_left[0] - 20, left_eye_left[1] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    EYE_COLOR,
                    2
                )

                # Right Eye
                cv2.rectangle(
                    frame,
                    (right_eye_left[0] - 20, right_eye_left[1] - 20),
                    (right_eye_right[0] + 20, right_eye_right[1] + 20),
                    EYE_COLOR,
                    2
                )

                cv2.putText(
                    frame,
                    "Eye",
                    (right_eye_left[0] - 20, right_eye_left[1] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    EYE_COLOR,
                    2
                )

            # =================================================
            # IRIS DETECTION
            # =================================================

            left_iris = mesh_points[LEFT_IRIS]
            right_iris = mesh_points[RIGHT_IRIS]

            (l_cx, l_cy), l_radius = cv2.minEnclosingCircle(
                left_iris
            )

            (r_cx, r_cy), r_radius = cv2.minEnclosingCircle(
                right_iris
            )

            left_center = (int(l_cx), int(l_cy))
            right_center = (int(r_cx), int(r_cy))

            if show_iris:

                # Left Iris
                cv2.circle(
                    frame,
                    left_center,
                    int(l_radius),
                    IRIS_COLOR,
                    2
                )

                cv2.putText(
                    frame,
                    "Iris",
                    (left_center[0] - 20, left_center[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    IRIS_COLOR,
                    2
                )

                # Right Iris
                cv2.circle(
                    frame,
                    right_center,
                    int(r_radius),
                    IRIS_COLOR,
                    2
                )

                cv2.putText(
                    frame,
                    "Iris",
                    (right_center[0] - 20, right_center[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    IRIS_COLOR,
                    2
                )

            # =================================================
            # BLINK DETECTION
            # =================================================

            left_top = mesh_points[LEFT_TOP]
            left_bottom = mesh_points[LEFT_BOTTOM]

            right_top = mesh_points[RIGHT_TOP]
            right_bottom = mesh_points[RIGHT_BOTTOM]

            left_eye_height = np.linalg.norm(
                left_top - left_bottom
            )

            right_eye_height = np.linalg.norm(
                right_top - right_bottom
            )

            avg_eye_height = (
                left_eye_height + right_eye_height
            ) / 2

            blink_threshold = 10

            if avg_eye_height < blink_threshold:

                cv2.putText(
                    frame,
                    "BLINK",
                    (10, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    BLINK_COLOR,
                    3
                )

                if not blink_detected:
                    blink_count += 1
                    blink_detected = True

            else:
                blink_detected = False

            # =================================================
            # ADVANCED EYE MOVEMENT DETECTION
            # =================================================

            # Left eye corners
            left_corner = mesh_points[33]
            right_corner = mesh_points[133]

            # Iris center
            iris_x = left_center[0]

            # Eye width
            eye_width = right_corner[0] - left_corner[0]

            # Iris position inside eye
            iris_position = (
                iris_x - left_corner[0]
            ) / eye_width

            # Eye movement
            if iris_position < 0.40:
                movement = "Looking Left"

            elif iris_position > 0.60:
                movement = "Looking Right"

            else:
                movement = "Looking Center"

    # =====================================================
    # DISPLAY DETAILS
    # =====================================================

    cv2.putText(
        frame,
        f"Faces: {face_count}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        FACE_COUNT_COLOR,
        2
    )

    cv2.putText(
        frame,
        f"Blinks: {blink_count}",
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        BLINK_COLOR,
        2
    )

    cv2.putText(
        frame,
        movement,
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        MOVE_COLOR,
        2
    )

    # =====================================================
    # DATE & TIME
    # =====================================================

    cv2.putText(
        frame,
        current_date,
        (420, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        DATE_COLOR,
        2
    )

    cv2.putText(
        frame,
        current_time,
        (420, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        TIME_COLOR,
        2
    )

    # =====================================================
    # SAVE MESSAGE
    # =====================================================

    if show_saved:

        if time.time() - saved_time < 2:

            cv2.putText(
                frame,
                "Saved Successfully",
                (10, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                SAVE_COLOR,
                2
            )

        else:
            show_saved = False

    # =====================================================
    # SHOW WINDOW
    # =====================================================

    cv2.imshow(
        "AI Face Eye Iris Tracking",
        frame
    )

    # =====================================================
    # KEYBOARD CONTROLS
    # =====================================================

    key = cv2.waitKey(1) & 0xFF

    # FACE TOGGLE
    if key == ord('f'):
        show_face = not show_face

    # EYE TOGGLE
    elif key == ord('e'):
        show_eye = not show_eye

    # IRIS TOGGLE
    elif key == ord('i'):
        show_iris = not show_iris

    # SAVE IMAGE
    elif key == ord('s'):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        full_path = os.path.join(
            output_folder,
            f"{timestamp}_full.jpg"
        )

        cv2.imwrite(
            full_path,
            frame
        )

        # Save face crops
        for i, face in enumerate(saved_faces):

            face_path = os.path.join(
                face_folder,
                f"{timestamp}_face_{i}.jpg"
            )

            cv2.imwrite(
                face_path,
                face
            )

        print("Saved Successfully")

        show_saved = True
        saved_time = time.time()

    # QUIT
    elif key == ord('q'):
        break

# =========================================================
# RELEASE CAMERA
# =========================================================

cap.release()
cv2.destroyAllWindows()