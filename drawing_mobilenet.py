import os
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras import Input

# --- Configuration ---
CSV_PATH = 'doodle-dataset/master_doodle_dataframe.csv'
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 20
MODEL_DIR = './drawing_model'
MODEL_PATH = os.path.join(MODEL_DIR, 'drawing_classifier_mobilenet_70Easy.keras')
INPUT_SHAPE = (64, 64, 3)

# --- Define target classes ---
SELECTED_CLASSES = [
    "airplane", "alarm clock", "ant", "apple", "axe", "backpack", "banana", "baseball", "baseball bat",
    "basket", "basketball", "bat", "bee", "bicycle", "bird", "book", "boomerang", "broom", "bucket",
    "bus", "butterfly", "cactus", "cake", "calculator", "camera", "car", "carrot", "cat", "chair",
    "circle", "cloud", "cup", "diamond", "dog", "door", "duck", "ear", "elephant", "envelope",
    "eye", "face", "fan", "fish", "flower", "fork", "frog", "guitar", "hammer", "hand", "hat",
    "hexagon", "house", "ice cream", "key", "leaf", "light bulb", "line", "lion", "moon", "mug",
    "pencil", "pig", "pizza", "rabbit", "rainbow", "shoe", "smiley face", "snake", "snowman",
    "soccer ball", "spoon", "square", "star", "sun", "tree", "triangle"
]

# --- Load and preprocess dataset ---
def load_datasets_from_csv(csv_path, selected_classes, image_size=(64, 64), batch_size=32, seed=123):
    df = pd.read_csv(csv_path)
    df = df[df['word'].isin(selected_classes)]

    # Limit number of samples per class
    df = df.groupby('word').apply(
        lambda x: x.sample(min(len(x), 500), random_state=seed)
    ).reset_index(drop=True)

    class_names = sorted(df['word'].unique())
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    df['label'] = df['word'].map(class_to_index)
    df['image_path'] = df.apply(
        lambda row: f'doodle-dataset/{row["word"]}/{row["key_id"]}.png', axis=1
    )

    # Train-validation split
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    df_train, df_val = df[:split_idx], df[split_idx:]

    def process_path(file_path, label):
        image = tf.io.read_file(file_path)
        image = tf.image.decode_png(image, channels=1)
        image = tf.image.resize(image, image_size, method=tf.image.ResizeMethod.AREA)
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.image.grayscale_to_rgb(image)  # Convert to 3 channels
        return image, label

    train_ds = tf.data.Dataset.from_tensor_slices((df_train['image_path'].values, df_train['label'].values))
    val_ds = tf.data.Dataset.from_tensor_slices((df_val['image_path'].values, df_val['label'].values))

    train_ds = train_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE).shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names

# Load data
train_ds, val_ds, class_names = load_datasets_from_csv(
    csv_path=CSV_PATH,
    selected_classes=SELECTED_CLASSES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# --- Define MobileNetV2-based model ---
def create_mobilenet_model(input_shape, num_classes):
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False  # Freeze base model initially

    model = Sequential([
        Input(shape=input_shape),
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])

    base_model.trainable = True  # Fine-tune the whole model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Build and summarize model
print("Loaded classes:", class_names)
model = create_mobilenet_model(INPUT_SHAPE, len(class_names))
model.summary()

# Setup callbacks
os.makedirs(MODEL_DIR, exist_ok=True)
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max')
early_stop_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb, early_stop_cb]
)
print(f"Model saved to {MODEL_PATH}")

# --- Evaluate on validation set ---
for images, labels in val_ds.take(1):
    preds = model.predict(images)
    for i in range(min(9, len(images))):
        pred_class = class_names[tf.argmax(preds[i]).numpy()]
        true_class = class_names[labels[i].numpy()]
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().squeeze(), cmap='gray')
        plt.title(f"True: {true_class}\nPred: {pred_class}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

# --- Plot accuracy and loss ---
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Model Accuracy')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Model Loss')
plt.legend()
plt.grid(True)
plt.show()
