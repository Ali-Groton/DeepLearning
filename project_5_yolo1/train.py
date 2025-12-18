"""
eo sensor: kamera, trafik kurallari, trafik isaretlerinin taninmasi
otonom aracin en temel gorevi cevreyi tanimak: isaretler (trafik levhalari)

plan program: veri bulma, veriyi yukleme, training, testing

data: https://universe.roboflow.com/university-km5u7/traffic-sign-detection-yolov8-awuus/dataset/11/download/yolov8
"""
from ultralytics import YOLO

# modeli sec yolov nano modeli
model = YOLO("yolov8n.pt")

model.train(
    data = "traffic-sign-detection/data.yaml", # yaml dosyasinda veri yollari ve sinif isimleri tanimli
    epochs = 2, # egeitim dongu sayisi
    imgsz = 640, # gorsel boyutu
    batch = 16, # mini batch boyutu donanima bagli ayarlanir
    name = "traffic-sign-model", # output folder name
    lr0 = 0.01, # baslangicta ki ogrenme orani
    optimizer = "SGD", # optimizer alternatif ADAM
    weight_decay = 0.0005, # agirlik cezasi overfitting i engellemek icin
    momentum = 0.935, # SGD momentum
    patience = 50, # early stopping icin sabir suresi
    workers = 2, # data loader worker sayisi
    device = "cpu", #  cpu veya cuda
    save = True, # modelleri kaydet
    save_period = 1, # kac epoch da bir kayit yapilacagi
    val = True, # her epoch sonuncunda validasyon gerceklestilecek
    verbose = True, # egitim sureci terminale detayli bir sekilde yazilir
)

"""
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
1/2         0G     0.8809      4.049      1.275         41          640:  17%|█▋        | 25/147 [03:13<14:45,  7.26s/it]

box_loss = 0.1 - 0.3
cls_loss 1'in altina inmeli
dfl_loss 0.5-1 civarinda olsa yeterli

                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 7/7 [00:28<00:00,  4.06s/it]
                   all        217        258      0.762      0.731      0.768      0.612
                  hump         21         21      0.769      0.714      0.734      0.487
              no entry         30         34       0.67      0.412      0.584      0.437
         no overtaking         21         21      0.788       0.71      0.726      0.646
           no stopping         30         30      0.823      0.667      0.722      0.619
             no u turn         19         20      0.884        0.6      0.746      0.668
               parking         21         32       0.59      0.812      0.799      0.636
              roadwork         22         26      0.749      0.654      0.689      0.447
            roundabout         22         23      0.701      0.918      0.849      0.678
        speed limit 40         29         30      0.729      0.867      0.847      0.735
                  stop         20         21      0.921      0.952      0.989      0.771

"""

