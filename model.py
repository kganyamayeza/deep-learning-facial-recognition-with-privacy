import tensorflow as tf
from tensorflow.keras import layers, models


class FaceRecognitionModel:
    def __init__(self, input_shape=(96, 96, 3), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = self._build_model()

    def _build_model(self):
        # Simple convolutional network for embeddings/classification
        model = models.Sequential()
        model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape))
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Conv2D(64, (3, 3), activation='relu'))
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Conv2D(128, (3, 3), activation='relu'))
        model.add(layers.Flatten())
        model.add(layers.Dense(128, activation='relu'))
        model.add(layers.Dense(self.num_classes, activation='softmax'))
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        # create a second model that outputs the penultimate layer as an embedding
        self.embedding_model = models.Model(inputs=model.input,
                                            outputs=model.layers[-2].output)
        return model

    def train(self, x_train, y_train, epochs=10, batch_size=32, validation_data=None):
        return self.model.fit(x_train, y_train,
                              epochs=epochs,
                              batch_size=batch_size,
                              validation_data=validation_data)

    def predict(self, x):
        return self.model.predict(x)

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model = tf.keras.models.load_model(path)
        # rebuild embedding model after loading
        self.embedding_model = models.Model(inputs=self.model.input,
                                            outputs=self.model.layers[-2].output)

    def get_embedding(self, face_array):
        """Return the embedding vector for a single preprocessed face.

        `face_array` should be shaped (1, height, width, channels) and
        normalized between 0 and 1.
        """
        return self.embedding_model.predict(face_array)
