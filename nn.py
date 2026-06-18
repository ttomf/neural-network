#!/usr/bin/python3
import numpy as np
import pickle


class Activation:
    class sigmoid:
        @staticmethod
        def out(x):
            return 1 / (1 + np.exp(-x))

        @staticmethod
        def der(x):
            s = Activation.sigmoid.out(x)
            return s * (1 - s)

    class tanh:
        @staticmethod
        def out(x):
            return np.tanh(x)

        @staticmethod
        def der(x):
            return 1 - np.tanh(x) ** 2

    class relu:
        @staticmethod
        def out(x):
            return np.maximum(0, x)

        @staticmethod
        def der(x):
            return (x > 0).astype(float)

    class softmax:
        @staticmethod
        def out(x):
            e = np.exp(x - np.max(x, axis=1, keepdims=True))
            return e / np.sum(e, axis=1, keepdims=True)

    class identity:
        @staticmethod
        def out(x):
            return x

        @staticmethod
        def der(x):
            return np.ones_like(x)


class Net:
    def __init__(self):
        pass

    def build(self, layers, activations, seed=0):
        self.seed = seed
        rng = np.random.default_rng(self.seed)
        self.activations = activations
        self.W = [rng.normal(0, 0.1, (o, i)) for i, o in zip(layers[:-1], layers[1:])]
        self.b = [np.zeros(o) for o in layers[1:]]

    def forward(self, input):
        self.a = [input]
        self.z = [input]
        for W, b, f in zip(self.W, self.b, self.activations):
            z = self.a[-1] @ W.T + b
            self.z.append(z)
            self.a.append(f.out(z))
        return self.a[-1]

    def backward(self, target, rate):
        batch_size = target.shape[0]
        delta = self.a[-1] - target
        for i in reversed(range(len(self.W))):
            dW = (delta.T @ self.a[i]) / batch_size
            db = np.sum(delta, axis=0) / batch_size
            self.W[i] -= rate * dW
            self.b[i] -= rate * db
            if i > 0:
                delta = (delta @ self.W[i]) * self.activations[i - 1].der(self.z[i])

    def train(self, data, labels, rate, epochs, batch_size, classification=True):
        try:
            rng = np.random.default_rng(self.seed)
            epoch = 0
            while epoch < epochs or epochs == 0:
                idx = rng.permutation(len(data))
                data_random = data[idx]
                labels_random = labels[idx]
                preds = []
                test_labels = []
                for i in range(0, len(data), batch_size):
                    x = data_random[i : i + batch_size]
                    y = labels_random[i : i + batch_size]
                    pred = self.forward(x)
                    self.backward(y, rate)
                    preds.extend(
                        np.argmax(pred, axis=1)
                    ) if classification else preds.extend(pred)
                    test_labels.extend(
                        np.argmax(y, axis=1)
                    ) if classification else test_labels.extend(y)
                loss = (
                    -np.sum(labels_random * np.log(self.forward(data_random) + 1e-12))
                    / len(data)
                    if classification
                    else np.mean((self.forward(data_random) - labels_random) ** 2)
                )
                acc = (
                    (np.array(preds) == np.array(test_labels)).mean()
                    if classification
                    else np.mean((np.array(preds) - np.array(test_labels)) ** 2)
                )
                print(
                    f"{epoch + 1}/{epochs if epochs != 0 else 'unlimited'}: train_loss {loss:.7f} train_acc {acc:.5f}"
                )
                epoch += 1
            print()
        except KeyboardInterrupt:
            print()
            print("Training interrupted by user.")

    def save(self, file):
        with open(file, mode="wb") as f:
            pickle.dump((self.W, self.b, self.activations, self.seed), f)

    def load(self, file):
        with open(file, mode="rb") as f:
            (self.W, self.b, self.activations, self.seed) = pickle.load(f)
