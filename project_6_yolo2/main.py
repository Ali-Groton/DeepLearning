"""
araclarin takibi: yolo kullanalim, training yapmayalim zaten yolo default olarak araclarin tespitini yapabiliyor.

odev video: https://www.kaggle.com/datasets/pkdarabi/vehicle-detection-image-dataset

veri seti: https://www.kaggle.com/datasets/benjaminguerrieri/car-detection-videos?select=IMG_5268.MOV
"""
from ultralytics import YOLO
import cv2

# veri seti incele

# yolo modeli yukle
model = YOLO("yolov8n.pt") # yolov8s, m, l da kullanabilirsiniz

# video giris kaynagi alalim
video_path = "IMG_5269.MOV"
cap = cv2.VideoCapture(video_path)

# cikis videosunu yazma icin ayar
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
out = cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))

while cap.isOpened(): # video bitene kadar devam et
    succes, frame = cap.read() # bir kare oku
    if not succes: # video bittiye = okuma basarısız while dongusunden cık
        break

    # yolo ile tracking
    results = model.track(
        frame, #giris goruntusu
        persist = True, # takip idlerinin aynı nesne icin korunmasini saglar
        conf = 0.3, # guven skoru 0-1 arasında secilir, 1 mukemmel, 0 kotu
        iou = 0.5, # iou intersection over union: nesne kutularinin ne kadar ortusmesi gerektigi
        tracker="bytetrack.yaml",  # takip algoritmasi konfigurasyonu byte track
        classes=[2]  # sadece o classin idsini takip eder 2 numara araba icin
    )

    # kutulari ve id leri ekran uzuerine cizdir
    annotated_frame = results[0].plot() # yolo sonuclarinini kutular ve id lerle cizilmesi

    # goster ve kaydet
    cv2.imshow("YOLO v8 Tracking", annotated_frame)  # annotated goruntuyu ekranda goster
    out.write(annotated_frame)  # annoated goruntuyu cikti olarak video kaydet

    if cv2.waitKey(1) & 0xFF == ord('q'): # q harfine basınca cik
        break


cap.release() # video kaynagini kapat
out.release() # video yazicisini kapat
cv2.destroyAllWindows() # acik tum pencereleri kapat