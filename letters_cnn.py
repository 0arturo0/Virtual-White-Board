import os
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.layers import *
from tensorflow.keras.losses import *
from tensorflow.keras.activations import *
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau,ReduceLROnPlateau, ModelCheckpoint
import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

#process each file
def get_array_of_imgs(filepath):
  images = []
  for root, _, files in os.walk(filepath):
    for filename in files:
      if filename.endswith('.png'): #all images are .pngs in the dataset
        full_path = os.path.join(root, filename)
        try:
          #load img data to
          img = Image.open(full_path)
          img_array = np.array(img)
          images.append(img_array)
        except Exception as e:
          print(f"error loading {full_path}: {e}")
  return np.array(images)

#resize images for faster processing
def resize_imgs(imgs, target_height = 224):
  resized =[]
  og_height, og_width = imgs[0].shape[:2]
  aspect_ratio = og_width / og_height
  #get new width
  target_width = int(target_height * aspect_ratio)
  for img in imgs:
    img_pil = Image.fromarray(img)
    img_resized = img_pil.resize((target_width, target_height), Image.LANCZOS)
    resized.append(np.array(img_resized))
  return np.array(resized)



def get_labels(filepath):
  try:
    #load labels from csv file
    return np.loadtxt(filepath, delimiter= ',', skiprows = 1,  usecols = 1, dtype= str)
  except Exception as e:
    print(f"Error reading CSV: {e}")
    return np.array([])

#converts string labels to one hot encoded vectors for training (neural network needs numerical data)
def prep_labels(string_labels):
  label_encoder = LabelEncoder()
  numeric_labels = label_encoder.fit_transform(string_labels)

  #store label mapping
  class_names = label_encoder.classes_
  label_mapping = dict(zip(class_names,range(len(class_names))))
  #convert to one hot vectors
  one_hot_labels = to_categorical(numeric_labels)
  return one_hot_labels, label_mapping, class_names

class LettersCNN:

  def __init__(self, imgs_dir = 'archive\\Img', labels_dir = 'archive\\english.csv', target_height = 224, epochs = 30, batch_size = 8, validation_split = .3, load_pretrained = False):
    self.imgs_dir = imgs_dir
    self.labels_dir = labels_dir
    self.target_height = target_height
    self.epochs = epochs
    self.batch_size = batch_size
    self.validation_split = validation_split


    if load_pretrained:
      success = self.load_model()
      if not success:
        print("Failed to load pretrained model")
        self.load_data()
        self.build_model()
        self.train_model()
    
    #train new model
    else: 
      #load and preprocess data
      self.load_data()

      #build and train the model
      self.build_model()
      self.train_model()

  def load_data(self):
    self.train_data = get_array_of_imgs(self.imgs_dir)
    self.train_data = resize_imgs(self.train_data, self.target_height)
    print(f"images shape: {self.train_data.shape}")
    train_labels_str = get_labels(self.labels_dir)
    self.train_labels_encoded, self.label_mapping, self.class_names = prep_labels(train_labels_str)

    #get indices for each class
    label_indices = np.argmax(self.train_labels_encoded, axis=1)

    self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
        self.train_data, 
        self.train_labels_encoded, 
        test_size=self.validation_split, 
        stratify=label_indices,  #This makes sure the training and validation set are split with a good ratio of every letter
        random_state=42
    )

  #cnn model
  def build_model(self, input_shape= None):
    if not input_shape:
      input_shape = self.train_data.shape[1:]

    self.model = tf.keras.models.Sequential()
    self.model.add(InputLayer(input_shape))
    self.model.add(Conv2D(16, kernel_size=(3, 3),  padding='same', activation="relu"))
    self.model.add(MaxPooling2D(pool_size=(2, 2)))

    self.model.add(Conv2D(32, kernel_size=(3, 3),  padding='same', activation="relu"))
    self.model.add(MaxPooling2D(pool_size=(2, 2)))

    self.model.add(Conv2D(64, kernel_size=(3, 3),  padding='same', activation="relu"))
    self.model.add(MaxPooling2D(pool_size=(2, 2)))

    self.model.add(Conv2D(128, kernel_size=(3, 3), padding='same', activation="relu"))
    self.model.add(MaxPooling2D(pool_size=(2, 2)))


    self.model.add(Flatten())
    self.model.add(Dense(100, activation='relu'))
    self.model.add(Dropout(0.2))
    self.model.add(Dense(62, activation='softmax')) #the number of classes in out dataset
    

    #compile model
      
    self.model.compile(
        optimizer = 'adam',
        loss = 'categorical_crossentropy',  #loss for one-hot encoded labels
        metrics = ['accuracy']
    )


    #print model summary
    self.model.summary()

  def train_model(self):
    print("Training model...")
    #model chekpoint keeps best model accuracy and early stopping to avoid overfitting
    callbacks = [
      ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=3, verbose=1, min_lr=1e-3),
      EarlyStopping(monitor = 'val_accuracy', patience=5, restore_best_weights=True),
      ModelCheckpoint(
      "best_cnn_model.h5",
      monitor="val_accuracy",
      save_best_only=True,
      verbose=1
      )
    ]

    #adds data augmenatation easily with rotation, shifting, zooming, and brightness changes. 
    datagen = ImageDataGenerator(
      rotation_range = 10,
      width_shift_range = .08,
      height_shift_range = .08,
      zoom_range = .05,
      horizontal_flip = False,
      brightness_range = [.9, 1.1],
      fill_mode = 'nearest',
    )

    # Fit the generator on the training data
    datagen.fit(self.X_train)
    
    # Create separate training and validation generators
    train_generator = datagen.flow(
        self.X_train, 
        self.y_train, 
        batch_size=self.batch_size,
    )


    self.history = self.model.fit(train_generator, validation_data = (self.X_val, self.y_val), epochs = self.epochs, callbacks = callbacks)
    print("Training complete!")


  #predict the class of input images
  def predict(self, images, labels):
    pred = self.model.predict(images)
    pred_classes = np.argmax(pred, axis = 1)

    # Reverse the label mapping to get letters from numeric labels
    reversed_mapping = {v: k for k, v in self.label_mapping.items()}
    predicted_letters = [reversed_mapping[cls_idx] for cls_idx in pred_classes]

    if labels is not None:
      accuracy = accuracy_score(pred_classes, labels)
      print('Model accuracy: {:.4f}'.format(accuracy))
      return accuracy, predicted_letters
    else:
      return predicted_letters


  def save_model_mapping(self):
    
    #save label mapping
    with open("label_mapping.json", 'w') as f:
      json.dump(self.label_mapping, f)
    
  
  def load_model(self):
    #load model and label mapping
    try:
      self.model = tf.keras.models.load_model("best_cnn_model.h5")
      with open("label_mapping.json", 'r') as f:
        self.label_mapping = json.load(f)
      return True
    except Exception as e:
      print("error loading model")
      return False

# model = LettersCNN()
# model.save_model_mapping()