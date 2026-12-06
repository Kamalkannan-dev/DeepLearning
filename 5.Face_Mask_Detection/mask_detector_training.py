import argparse
import os

from imutils import paths
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import AveragePooling2D
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import numpy as np

# construct the argument parser and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument("-d", "--dataset", type=str, default="dataset",
	help="path to input dataset")
ap.add_argument("-p", "--plot", type=str, default="plot.png",
	help="path to output loss/accuracy plot")

args = vars(ap.parse_args())

print("[INFO] loading images...")
imagePaths = list(paths.list_images(args["dataset"]))

data = []
labels = []

for image in imagePaths:
	# extract the class label from the filename and update the
	# labels list
	label = image.split(os.path.sep)[-2]

	# dataset images may be of different size, so we need to resize them all to a fixed size
	# target size is 224x224 pixels, the input size of MobileNetV2
	image =load_img(image, target_size=(224, 224)) # --> PIL.Image.Image
	# image is a PIL.Image.Image object. For Neural networks nd arrays shloud be used
	image = img_to_array(image) # --> numpy.ndarray

	image = preprocess_input(image) # --> does all the pre-processing steps done for MobilenetV2 model.

	data.append(image)
	labels.append(label)

data = np.array(data, dtype="float32")
labels = np.array(labels)

# perform one-hot encoding on the labels
lb = LabelBinarizer()
labels = lb.fit_transform(labels) # Label encoding, without mask -> 1, with mask -> 0
labels = to_categorical(labels) # One-hot encoding, without mask -> [0, 1], with mask -> [1, 0]

# partition the data into training and testing splits using 80% of
# the data for training and the remaining 20% for testing
(trainX, testX, trainY, testY) = train_test_split(data, labels,
	test_size=0.20, stratify=labels, random_state=42)

# it uses the weights of the MobileNetV2 model trained on ImageNet dataset,
# but without the top layer (include_top=False)

# if weights=None, then the model is initialized with random weights and needs to be trained from scratch.
baseModel = MobileNetV2(weights="imagenet", include_top=False,
	input_tensor=Input(shape=(224, 224, 3)))

baseModel.trainable = False #--> This makes all pretrained ImageNet weights Frozen.

print(baseModel.output.shape) # --> (None, 7, 7, 1280) 1280 feature maps of size 7x7 pixels.
# The output of the base model is a 4D tensor with shape (batch_size, height, width, channels).

headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel) #--> converts the 7x7 feature maps into a single feature 1X1 feature maps
headModel = Flatten(name="flatten")(headModel) #--> converts the 1X1 feature maps into a 1D feature vector of size 1280
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel)

model = Model(inputs=baseModel.input, outputs=headModel)

INIT_LR = 1e-4
EPOCHS = 20
BS = 32

print("[INFO] compiling model...")
opt = Adam(learning_rate=INIT_LR, decay=INIT_LR / EPOCHS)
#--> optimizer updates the weights of the model during training and backpropagation based on loss, gradient, and learning rate.
#--> decay - The learning rate will decrease over time. The learning rate will decrease linearly from INIT_LR to 0 over the course of EPOCHS epochs.


model.compile(loss="categorical_crossentropy", optimizer=opt,
	metrics=["accuracy"])

# construct the training image generator for data augmentation
aug = ImageDataGenerator(
	rotation_range=20,
	zoom_range=0.15,
	width_shift_range=0.2,
	height_shift_range=0.2,
	shear_range=0.15,
	horizontal_flip=True,
	fill_mode="nearest")

from tensorflow.keras.callbacks import EarlyStopping

# If validation loss doesn't improve
# for 3 consecutive epochs,
# stop training automatically.
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

print("[INFO] training the model...")
H = model.fit(
	aug.flow(trainX, trainY, batch_size=BS), #--> Apply data augmentation to the training data
	steps_per_epoch=len(trainX) // BS,
	validation_data=(testX, testY),
	epochs=EPOCHS,
	callbacks=[early_stop]
)

#Evaluvation of the model
predIdxs = model.predict(testX, batch_size=BS)

predIdxs = np.argmax(predIdxs, axis=1)

print(classification_report(testY.argmax(axis=1), predIdxs,
	target_names=lb.classes_))

#Saving the model
print("[INFO] saving mask detector model...")

model.save("mask_detector.keras")