def load_data(data_dir):
    images = []
    labels = []

    for category in range(NUM_CATEGORIES):
        category_path = os.path.join(data_dir, str(category))

        for filename in os.listdir(category_path):
            file_path = os.path.join(category_path, filename)

            # اقرأ الصورة
            img = cv2.imread(file_path)

            # ممكن تكون الصورة بايظة
            if img is None:
                continue

            # غير حجمها
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))

            images.append(img)
            labels.append(category)

    return images, labels


def get_model():
    model = tf.keras.models.Sequential()

    # أول طبقة: convolution + relu
    model.add(tf.keras.layers.Conv2D(
        32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)
    ))

    # طبقة max pooling
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # كمان convolution + relu
    model.add(tf.keras.layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # افرد الصورة لمصفوفة 1D
    model.add(tf.keras.layers.Flatten())

    # طبقة مخفية fully connected
    model.add(tf.keras.layers.Dense(128, activation='relu'))

    # dropout لتقليل الـ overfitting
    model.add(tf.keras.layers.Dropout(0.5))

    # الطبقة النهائية: عدد الخانات = عدد الفئات
    model.add(tf.keras.layers.Dense(NUM_CATEGORIES, activation='softmax'))

    # كمبايل الموديل
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
