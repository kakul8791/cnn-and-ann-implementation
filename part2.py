import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

classes = ["Airplane","Automobile","Bird","Cat","Deer",
           "Dog","Frog","Horse","Ship","Truck"]

model = Sequential()

model.add(Conv2D(32, (3,3), activation="relu", input_shape=(32,32,3)))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64, (3,3), activation="relu"))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(128, activation="relu"))
model.add(Dense(10, activation="softmax"))

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

history = model.fit(x_train,
                    y_train,
                    epochs=10,
                    validation_split=0.2)

loss, acc = model.evaluate(x_test, y_test)

print("Test Accuracy:", acc)
print("Test Loss:", loss)

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train","Validation"])
plt.show()

plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train","Validation"])
plt.show()

pred = model.predict(x_test)
pred_class = np.argmax(pred, axis=1)

cm = confusion_matrix(y_test, pred_class)

disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=classes)

disp.plot(cmap="Blues")
plt.show()

plt.figure(figsize=(12,6))

for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i])
    plt.title("P:"+classes[pred_class[i]]+"\nA:"+classes[y_test[i][0]])
    plt.axis("off")

plt.tight_layout()
plt.show()