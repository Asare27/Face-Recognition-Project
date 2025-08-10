import cv2
import face_recognition


# Load know face encodings and names
known_face_encodings = []
known_face_names = []


def get_face_encoding(image_path):
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if len(encodings) > 0:
        return encodings[0]
    else:
        print(f"No face found in {image_path}")
        return None


known_person1_encoding = get_face_encoding(
    r"C:\Users\Tommy\Desktop\NLP_Mini\Tom.jpg")
known_person2_encoding = get_face_encoding(
    r"C:\Users\Tommy\Desktop\NLP_Mini\Jessica.jpg")
known_person3_encoding = get_face_encoding(
    r"C:\Users\Tommy\Desktop\NLP_Mini\REGINA.jpg")

# Only add encodings if they are found
if known_person1_encoding is not None:
    known_face_encodings.append(known_person1_encoding)
    known_face_names.append("Kofi Tommy")
if known_person2_encoding is not None:
    known_face_encodings.append(known_person2_encoding)
    known_face_names.append("Jesica Donkor")
if known_person3_encoding is not None:
    known_face_encodings.append(known_person3_encoding)
    known_face_names.append("Regina Torgbu")

# Initialize Webcam
video_capture = cv2.VideoCapture(0)

while True:
    # Capture frame-by-frame
    ret, frame = video_capture.read()

    # find all face locations in the current frame
    face_locations = face_recognition.face_locations(frame)
    face_encodings = face_recognition.face_encodings(frame, face_locations)

    # Loop through each face found in the frame
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # check if the face matches any known faces
        matches = face_recognition.compare_faces(
            known_face_encodings, face_encoding)
        name = "unknown"

        if True in matches:
            first_match_index = matches.index(True)
            name = known_face_names[first_match_index]

        # Draw a box around the face and label with name
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    # Display the resulting frame
    cv2.imshow("video", frame)

    # Break the loop when 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
# Release the webcam and close OpenCV windows
video_capture.release()
cv2.destroyAllWindows()
