"""
problem tanimi: web cam ile insan yuzunu alalim duygu tanima: mutlu, notr, sasirmis

veri seti: kendi yuzumuz web cam ile

"""

# import libraries
import cv2 # open cv
import mediapipe as mp 
import numpy as np

# yardimci fonksiyonlarin tanimlanmasi
# mediapipe face mesh modulunu baslat
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode = False,
                                  max_num_faces = 1, 
                                  refine_landmarks = True, 
                                  min_detection_confidence = 0.5,
                                  min_tracking_confidence = 0.5)

# opencv ile kamera baslat
cap = cv2.VideoCapture(0)

# yuz meshinden kullilacak oneli landmark indexlerini al 
LEFT_EYE = [159, 145] # ust ve alt goz kapagi
MOUTH = [13, 14] # ust ve alt dudak
MOUTH_LEFT_RIGHT = [69, 291] # dudagin solu ve sagi
LEFT_BROW = [65, 158] # kas ile goz arasi

# goz acikligi ve agiz acikligi metriklerine gore duygu belirle
def detect_emotion(landmarks, image_width, image_height):

    def get_point(index):
        lm = landmarks[index]
        return np.array([int(lm.x*image_width), int(lm.y*image_height)])
    
    # kas ve goz noktalari (sol taraf)
    brow_point = get_point(65)
    eye_point = get_point(159)
    brow_lift = np.linalg.norm(brow_point-eye_point)

    # dudak sol ve sag noktalari
    mouth_left = get_point(61)
    mouth_right = get_point(291)
    mouth_width = np.linalg.norm(mouth_left-mouth_right)

    if brow_lift > 25:
        return "Saskin"
    elif mouth_width > 60:
        return "Mutlu"
    else: 
        return "Notr"

# web cam uzerinden duygu tanima
while True:
    success, frame = cap.read()   # frame capture
    if not success:
        break

    # goruntuyu rgb ye cevir bunu mediapipe icin yapiyoruz
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    # ekran boyutlari
    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # duyguyu tespit et
            emotion = detect_emotion(face_landmarks.landmark, w, h)

            # ekrana yaz
            cv2.putText(frame, f"Duygu: {emotion}", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # yuz mesh noktalarini cizdir
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                face_landmarks, 
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec = None,
                connection_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(color=(0,255,0), thickness = 1)
            )

    cv2.imshow("Canli mimik ve duygu takibi", frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()