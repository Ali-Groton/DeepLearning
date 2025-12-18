"""
zatürre sınıflandırma için transfer öğrenme uygulaması
zatürre: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

transfer learning model: densenet121
"""
from gc import callbacks

# import libraries
from tensorflow.keras.preprocessing.image import ImageDataGenerator # goruntu verisi yukleme ve data augmentation
from tensorflow.keras.applications import DenseNet121 # onceden egitilmis model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout # model katmanlari
from tensorflow.keras.models import Model # model olusturma
from tensorflow.keras.optimizers import Adam # optimizer
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau # callbacklar

import matplotlib.pyplot as plt # goruntu gosterme
import numpy as np # sayisal islemler icin
import os # dosya islemleri icin
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay # karisiklik matrisi ve gorsellestirme

# laod data and data augmentation and preprocessing
train_datagen = ImageDataGenerator(
    rescale=1./255, # normalization 0-1 arasina getirme
    horizontal_flip = True, # yatayda cevirme
    rotation_range = 10, # +-10 derece cevirme
    brightness_range = (0.8, 1.2), # parlaklik ayari
    validation_split = 0.1, # validation icin %10 ayirma
) # train data = train +validation

test_datagen = ImageDataGenerator(rescale=1./255) # test icin sadece normalization

DATA_DIR = "chest_xray" # veri seti dizisi
IMG_SIZE = (224, 224) # modelin bekledigi input boyutu
BATCH_SIZE = 64 #BATCH boyutu
CLASS_MODE = "binary" # ikili siniflandirma

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"), # egitim verisinin bulundugu klasor
    target_size = IMG_SIZE, # goruntuleri image size boyutuna getirme
    batch_size = BATCH_SIZE, # batch boyutu
    class_mode = CLASS_MODE, # ikili siniflandirma (zaturre yok/var)
    subset = "training", #egitim verisi
    shuffle = True, # veriyi karisitrma
)

val_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size = IMG_SIZE,
    batch_size = BATCH_SIZE,
    class_mode = CLASS_MODE,
    subset = "validation",
    shuffle = False,
)

test_gen = test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "test"),
    target_size = IMG_SIZE,
    batch_size = BATCH_SIZE,
    class_mode = CLASS_MODE,
    shuffle = False,
)



# basic visualization
class_names = list(train_gen.class_indices.keys()) # sinif isimleri [normal, pneumonia]
images, labels = next(train_gen) # bir batch veri al

plt.figure(figsize=(10, 4))
for i in range(4):
    ax = plt.subplot(1, 4, i + 1)
    ax.imshow(images[i])
    ax.set_title(class_names[int(labels[i])])
    ax.axis('off')
plt.tight_layout()
plt.show()

# transfer learning modelin tanimlanmasi: densenet121
base_model = DenseNet121(
    weights = "imagenet", # onceden egitilmis modelin agirliklar
    include_top = False, # son katmanlari dahil etme
    input_shape = (*IMG_SIZE, 3) # ınput boyutu (224, 224, 3)
)
base_model.trainable = False # base modeli dondur yani base model train edilmeyecek
x = base_model.output # base modelin ciktisi
x = GlobalAveragePooling2D()(x) #
x = Dense(128, activation="relu")(x) # 128 nöronlu gizli katman
x = Dropout(0.5)(x) # dropout katmani
pred = Dense(1, activation="sigmoid")(x) # 1 nöronlu cikti katmani (ikili siniflandirma)

model = Model(inputs = base_model.input, outputs = pred)

# modelin derlenmesi ve callback ayarlari

model.compile(
    optimizer = Adam(learning_rate = 1e-3), # optimizer
    loss = "binary_crossentropy", # ikili siniflandirma kaybi
    metrics = ["accuracy"], # metrikler
)

callbacks = [
    EarlyStopping(monitor = "val_loss", patience = 3, restore_best_weights = True), # erken durdurma
    ReduceLROnPlateau(monitor = "val_loss", factor = 0.2, patience = 2, min_lr = 1e-6), # ogrenme oranini azaltma
    ModelCheckpoint("best_model.h5", monitor = "val_loss", save_best_only = True) # en iyi modeli kaydetme
]

print("MOdel Summary:")
print(model.summary())

# modelin egitilmesi ve sonuclarin degerlendirilmesi
history = model.fit(
    train_gen,
    validation_data = val_gen,
    epochs = 2,
    callbacks = callbacks,
    verbose = 1, # egitim ilerlemesini goster
)

pred_probs = model.predict(test_gen, verbose = 1)
pred_labels = (pred_probs > 0.5).astype(int).ravel() # olasiliklardan etiket uretme orn: 0.7 > 0.5 ise 1, 0.3 < 0.5 ise 0
true_labels = test_gen.classes # gercek etiket verilerimiz

cm = confusion_matrix(true_labels, pred_labels)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

plt.figure(figsize = (8,8))
disp.plot(cmap = "Blues", colorbar=False)
plt.title("Test Seti Confusion Matrix")
plt.show()


