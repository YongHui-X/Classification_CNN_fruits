import tensorflow as tf 
import numpy as np 
import math
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from PIL import Image

target_count = 120

def generate_images(target_dir, target_count):
    datagen = ImageDataGenerator(
    rotation_range=8,
    width_shift_range=0.05, #move left/right
    height_shift_range=0.05, #move up/down
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.7, 1.2]) 
    
    classes = ['apple', 'banana', 'mixed','orange']

    #loop thru each class
    for cls in classes:
        class_dir =os.path.join(target_dir, cls)
        all_files = os.listdir(class_dir) #read only valid image files
        image_files = []

        for filename in all_files:
            if filename.lower().endswith((".jpg",".png",".jpeg")) and "_aug_" not in filename:
                image_files.append(filename)
        
        print(f"\n[{cls.upper()}] Found {len(image_files)} images")

        all_count = len([f for f in all_files if f.lower().endswith((".jpg",".png",".jpeg"))])
        needed = max(0, target_count - all_count)

        if needed == 0:
            print(f"{cls} already has {all_count} images. Skip...")
            continue

        print(f"Generate {needed} new images for class: {cls}")

        generated = 0
        file_index = 0
        while generated < needed:

            #load img
            img_path = os.path.join(class_dir, image_files[file_index])
            image = load_img(img_path,target_size=(256, 256), color_mode='rgb')
            image_array = img_to_array(image)
            image_array = image_array.reshape((1,) + image_array.shape)

            aug_iter = datagen.flow(image_array, batch_size = 1)

            augmented = next(aug_iter)[0].astype("uint8")

            save_path = os.path.join(
                class_dir,
                f"{image_files[file_index].split('.')[0]}_aug_{all_count + generated}.jpg"
            )

            #skip if this augmented file already exists
            if os.path.exists(save_path):
                file_index += 1
                if file_index >= len(image_files):
                    file_index = 0
                continue

            #save with PIL
            Image.fromarray(augmented).save(save_path)

            generated +=1

            file_index +=1
            if file_index >= len(image_files):
                file_index = 0

            print(f"Generated {generated} images for {cls}")

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.3),
    tf.keras.layers.RandomZoom(0.3),
    tf.keras.layers.RandomContrast(0.4),
    tf.keras.layers.RandomBrightness(factor=0.3)
])


def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(256,256,3)),
        #data_augmentation,

        tf.keras.layers.Conv2D(filters=32,
        kernel_size=(3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(filters=64,
        kernel_size=(3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(filters=128,
        kernel_size=(3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(filters=256,
        kernel_size=(3,3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),
        
        #flatten layer
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.4),

        #output layer, 4 units because 4 classes
        tf.keras.layers.Dense(units=4, activation='softmax')
    ])

    optimizer = Adam(learning_rate=0.001)
    #build model
    model.compile(loss='categorical_crossentropy', optimizer=optimizer,
                    metrics=['accuracy'])

    return model

def plot(history):
    # --- LOSS PLOT ---
    plt.figure(figsize=(8,5))
    plt.plot(history.history['loss'], label="Training Loss")
    plt.plot(history.history['val_loss'], label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

    # --- Accuracy PLOT ---
    plt.figure(figsize=(8,5))
    plt.plot(history.history['accuracy'], label="Training Accuracy")
    plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()


'''Main'''

def main():
    generate_images(target_dir = r"C:\Users\User\OneDrive - National University of Singapore\ALL Lessons\Machine Learning\Workshop_Projects\Classification_CNN_fruits\Train_final", 
    target_count=target_count)

    model = create_model()

    #model architecture
    print(model.summary())

    #training (70%) and testing (30%)
    ImageFlow = ImageDataGenerator(
        rescale=1/255, 
        validation_split=0.3,
    )

    #no aug here for validation
    ImageFlow_val = ImageDataGenerator(
        rescale=1/255,
        validation_split=0.3
    )


    #train data read
    train_generator = ImageFlow.flow_from_directory(
        directory=r"C:\Users\User\OneDrive - National University of Singapore\ALL Lessons\Machine Learning\Workshop_Projects\Classification_CNN_fruits\Train_final",
        color_mode="rgb",
        target_size=(256,256),
        batch_size=16,
        class_mode='categorical',
        subset="training",
        seed=42
        )
    

    #validate data read
    valid_generator = ImageFlow_val.flow_from_directory(
        directory=r"C:\Users\User\OneDrive - National University of Singapore\ALL Lessons\Machine Learning\Workshop_Projects\Classification_CNN_fruits\Train_final",
        color_mode="rgb",
        target_size=(256,256),
        batch_size=16,
        class_mode='categorical',
        subset="validation",
        seed=42
        )

    test_data = ImageDataGenerator(rescale=1/255)
    test_generator = test_data.flow_from_directory(
        directory=r"C:\Users\User\OneDrive - National University of Singapore\ALL Lessons\Machine Learning\Workshop_Projects\Classification_CNN_fruits\test",
        color_mode="rgb",
        target_size=(256,256),
        batch_size=32,
        class_mode='categorical',
        shuffle=False)
    '''
    imgs, labels = next(train_generator)
    plt.imshow(imgs[0])
    plt.title(np.argmax(labels[0]))
    plt.show() 
    '''

    #see actual class counts
    print("\n--- CLASS DISTRIBUTION ---")
    for class_name, class_idx in train_generator.class_indices.items():
        count = np.sum(train_generator.classes == class_idx)
        print(f"{class_name}: {count} images")

    #Every epoch, if the validation accuracy improves, it saves the current model to best_model.h5
    checkpoint = ModelCheckpoint(
        filepath='best_model.h5',
        monitor='val_accuracy',
        verbose=1, # choose 1 to print msg
        save_best_only=True,
        mode="max"
    )

    early_stop = EarlyStopping(
        monitor='val_accuracy',
        patience=7,               # stop if val_accuracy doesnt improve for 5 epochs
        restore_best_weights=True # load the best weights at the end
    )

    #compute number of batches per epoch
    steps_per_epoch = math.ceil(train_generator.n / train_generator.batch_size)

    history = model.fit(x=train_generator, 
        validation_data=valid_generator,
        steps_per_epoch=steps_per_epoch, 
        epochs=25,
        callbacks=[checkpoint,early_stop]
    )

    #load best model that was saved.
    best_model = load_model('best_model.h5')

    # Evaluate on test data
    test_loss, test_acc = best_model.evaluate(test_generator)
    print(f"Test Accuracy of best model: {test_acc * 100:.2f}%")

    #model.evaluate(x=test_generator)

    plot(history)

if __name__ == "__main__":
    main()



