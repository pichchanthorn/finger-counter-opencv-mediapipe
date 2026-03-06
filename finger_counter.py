import cv2
import mediapipe as mp

# Fingertip landmark indexes in MediaPipe Hands
TIP_IDS = [4, 8, 12, 16, 20]


def count_raised_fingers(landmark_list, hand_label):
    """Return the number of raised fingers from a hand landmark list."""
    fingers = []

    # Thumb detection for mirrored webcam view
    thumb_tip_x = landmark_list[4][1]
    thumb_ip_x = landmark_list[3][1]

    if hand_label == "Right":
        fingers.append(1 if thumb_tip_x < thumb_ip_x else 0)
    else:
        fingers.append(1 if thumb_tip_x > thumb_ip_x else 0)

    # Index, middle, ring, pinky
    for tip_id in TIP_IDS[1:]:
        tip_y = landmark_list[tip_id][2]
        pip_y = landmark_list[tip_id - 2][2]
        fingers.append(1 if tip_y < pip_y else 0)

    return sum(fingers)


def draw_ui(frame, finger_count, hand_label):
    """Draw a clean, professional overlay with title and detection info."""
    frame_height, frame_width, _ = frame.shape

    # Top title bar
    cv2.rectangle(frame, (0, 0), (frame_width, 70), (24, 24, 24), cv2.FILLED)
    cv2.putText(
        frame,
        "Finger Counter",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Finger count panel
    panel_x, panel_y, panel_w, panel_h = 20, 90, 260, 145
    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (245, 245, 245),
        cv2.FILLED,
    )
    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (60, 60, 60),
        2,
    )

    cv2.putText(
        frame,
        "Raised Fingers",
        (panel_x + 16, panel_y + 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        str(finger_count),
        (panel_x + 16, panel_y + 118),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.2,
        (32, 93, 199),
        4,
        cv2.LINE_AA,
    )

    # Hand label panel on the right
    hand_text = f"Hand: {hand_label}" if hand_label else "Hand: Not Detected"
    type_color = (60, 179, 113) if hand_label else (80, 80, 80)

    type_panel_w = 330
    type_panel_x = frame_width - type_panel_w - 20
    type_panel_y = 90

    cv2.rectangle(
        frame,
        (type_panel_x, type_panel_y),
        (type_panel_x + type_panel_w, type_panel_y + 70),
        (245, 245, 245),
        cv2.FILLED,
    )
    cv2.rectangle(
        frame,
        (type_panel_x, type_panel_y),
        (type_panel_x + type_panel_w, type_panel_y + 70),
        (60, 60, 60),
        2,
    )
    cv2.putText(
        frame,
        hand_text,
        (type_panel_x + 16, type_panel_y + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        type_color,
        2,
        cv2.LINE_AA,
    )

    # Footer hint
    cv2.putText(
        frame,
        "Press 'q' to quit",
        (20, frame_height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )


def main():
    # MediaPipe setup
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        hands.close()
        return

    failed_reads = 0
    max_failed_reads = 30

    try:
        while True:
            success, frame = cap.read()

            if not success or frame is None:
                failed_reads += 1
                if failed_reads >= max_failed_reads:
                    print("Error: Unable to read frames from webcam.")
                    break
                continue

            failed_reads = 0

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            finger_count = 0
            detected_hand_label = ""

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, hand_info in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    detected_hand_label = hand_info.classification[0].label

                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                    frame_height, frame_width, _ = frame.shape
                    landmark_list = []

                    for landmark in hand_landmarks.landmark:
                        x_pos = int(landmark.x * frame_width)
                        y_pos = int(landmark.y * frame_height)
                        landmark_list.append((0, x_pos, y_pos))

                    indexed_landmarks = [
                        (idx, point[1], point[2]) for idx, point in enumerate(landmark_list)
                    ]

                    if len(indexed_landmarks) == 21:
                        finger_count = count_raised_fingers(
                            indexed_landmarks, detected_hand_label
                        )

            draw_ui(frame, finger_count, detected_hand_label)
            cv2.imshow("Finger Counter", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()