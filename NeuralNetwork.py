import random
from typing import Callable, Optional, Literal
import numpy as np

def linear_activation(x):
    return x

def linear_derivative(x):
    return 1

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def relu(x):
    return max(0, x)

def relu_derivative(x):
    return 1 if x > 0 else 0

def leaky_relu(x):
    return x if x > 0 else 0.01 * x

def leaky_relu_derivative(x):
    return 1 if x > 0 else 0.01

class Layer:
    def __init__(self, input_size: int, output_size: int, act_func: Callable, act_der: Callable, reg_rate: float = 0.01, regularization: Optional[Literal["l1", "l2"]] = None):
        self.input_size: int = input_size
        self.output_size: int = output_size
        self.Weights: list[list[float]] = [[random.uniform(-0.5, 0.5) for _ in range(input_size)] for _ in range(output_size)]
        self.Bias: list[float] = [0 for _ in range(output_size)]
        self.Input: list[float] = []
        self.Output_pre_act: list[float] = []
        self.act_func: Callable = act_func
        self.act_der: Callable = act_der
        self.regularization = regularization
        self.reg_rate = reg_rate

    def forward(self, X: list[float]) -> list[float]:
        if self.input_size != len(X):
            raise ValueError(f"Error in Layer.forward(): Expected {self.input_size} inputs, but recieved {len(X)}")
        
        self.Input = X
        self.Output_pre_act = [0 for _ in range(self.output_size)]
        result: list[float] = [0 for _ in range(self.output_size)]

        for neuron_i in range(self.output_size):
            result[neuron_i] += self.Bias[neuron_i]
            for input_i in range(self.input_size):
                result[neuron_i] += self.Input[input_i] * self.Weights[neuron_i][input_i]
            self.Output_pre_act[neuron_i] = result[neuron_i]
            result[neuron_i] = self.act_func(result[neuron_i])

        return result
    
    def backward(self, Gradients: list[float]) -> list[float]:
        if self.output_size != len(Gradients):
            raise ValueError(f"Error in Layer.backward(): Expected {self.output_size} graidents, but recieved {len(Gradients)}.")
        
        if self.input_size != len(self.Input):
            raise ValueError(f"Error in Layer.backward(): Expected {self.input_size} inputs, but recieved {len(self.Input)}. Did the Forward Pass run properly?")
        
        result: list[float] = [0 for _ in range(self.input_size)]

        for neuron_i in range(self.output_size):
            dL_dz = Gradients[neuron_i] * self.act_der(self.Output_pre_act[neuron_i])
            for input_i in range(self.input_size):
                w_i = self.Weights[neuron_i][input_i]
                
                result[input_i] += dL_dz * w_i

        return result
    
    def train(self, Gradients: list[float], learning_rate: float):
        if self.output_size != len(Gradients):
            raise ValueError(f"Error in Layer.train(): Expected {self.output_size} graidents, but recieved {len(Gradients)}.")
        
        if self.input_size != len(self.Input):
            raise ValueError(f"Error in Layer.train(): Expected {self.input_size} inputs, but recieved {len(self.Input)}. Did the Forward Pass run properly?")
        
        result: list[float] = [0 for _ in range(self.input_size)]

        for neuron_i in range(self.output_size):
            dL_dz = Gradients[neuron_i] * self.act_der(self.Output_pre_act[neuron_i])
            for input_i in range(self.input_size):
                x_i = self.Input[input_i]
                w_i = self.Weights[neuron_i][input_i]

                # Regularization
                reg = 0
                if self.regularization == "l1":
                    reg = self.reg_rate * np.sign(w_i)
                elif self.regularization == "l2":
                    reg = self.reg_rate * w_i

                self.Weights[neuron_i][input_i] -= learning_rate * (dL_dz * x_i + reg)
                result[input_i] += dL_dz * w_i

            self.Bias[neuron_i] -= learning_rate * dL_dz

        return result

class NeuralNetwork:
    def __init__(self, input_size: int, output_size: int, hidden_depth: int, width: int, learning_rate: float, loss_method: Literal["mse", "bce", "cce"], activation_function: Callable, activation_derivative: Callable, reg_rate: float = 0.01, regularization: Optional[Literal["l1", "l2"]] = None):
        self.input_size: int = input_size
        self.output_size: int = output_size
        self.hidden_depth: int = hidden_depth
        self.width: int = width
        self.learning_rate: float = learning_rate
        self.layers: list[Layer] = [Layer(input_size, width, activation_function, activation_derivative, reg_rate, regularization)]
        self.loss_method: Literal["mse", "bce", "cce"] = loss_method

        for _ in range(hidden_depth):
            self.layers.append(Layer(width, width, activation_function, activation_derivative, reg_rate, regularization))

        self.layers.append(Layer(width, output_size, activation_function, activation_derivative, reg_rate, regularization))

    def forward(self, X: list[float]) -> list[float]:
        if self.hidden_depth + 2 != len(self.layers):
            raise ValueError(f"Error in NeuralNetwork.forward(): Expected {self.hidden_depth} layers, but recieved {len(self.layers) - 2}")

        prev: list[float] = self.layers[0].forward(X)

        for level in range(1, len(self.layers)):
            prev = self.layers[level].forward(prev)

        return prev
    
    def backward(self, Gradients: list[float]) -> list[float]:
        if self.hidden_depth + 2 != len(self.layers):
            raise ValueError(f"Error in NeuralNetwork.backward(): Expected {self.hidden_depth} layers, but recieved {len(self.layers) - 2}")
        
        prev: list[float] = self.layers[-1].backward(Gradients)

        for level in reversed(range(len(self.layers) - 1)):
            prev = self.layers[level].backward(prev)

        return prev
    
    def train(self, Gradients: list[float]) -> list[float]:
        if self.hidden_depth + 2 != len(self.layers):
            raise ValueError(f"Error in NeuralNetwork.backward(): Expected {self.hidden_depth} layers, but recieved {len(self.layers) - 2}")
        
        prev: list[float] = self.layers[-1].train(Gradients, self.learning_rate)

        for level in reversed(range(len(self.layers) - 1)):
            prev = self.layers[level].train(prev, self.learning_rate)

        return prev
    
    def loss(self, Y_actual: list[float], Y_pred: list[float]) -> float:
        if len(Y_pred) != len(Y_actual):
            raise ValueError(f"Error in NeuralNetwork.loss(): Y_pred and Y_actual must be the same length.\nCurrent lengths:\n\tY_actual - {len(Y_actual)}\n\tY_pred - {len(Y_pred)}")

        match self.loss_method:
            case "mse":
                n = len(Y_pred)
                sum_of_squares = 0.0
                for i in range(n):
                    sum_of_squares += (Y_actual[i] - Y_pred[i]) ** 2
                return sum_of_squares / n
            case "bce":
                y_actual = Y_actual[0]
                y_pred = np.clip(Y_pred[0], 1e-15, 1-1e-15)
                return -((y_actual * np.log(y_pred)) + ((1 - y_actual) * np.log(1 - y_pred)))
            case "cce":
                n = len(Y_pred)
                loss = 0
                for i in range(n):
                    loss += -(Y_actual[i] * np.log(Y_pred[i]))
                return loss

    def gradient(self, Y_actual: list[float], Y_pred: list[float]) -> list[float]:
        if len(Y_pred) != len(Y_actual):
            raise ValueError(f"Error in NeuralNetwork.gradient(): Y_pred and Y_actual must be the same length.\nCurrent lengths:\n\tY_actual - {len(Y_actual)}\n\tY_pred - {len(Y_pred)}")

        n = len(Y_pred)

        match self.loss_method:
            case "mse":
                return [(2 * (Y_pred[i] - Y_actual[i])) for i in range(n)]
            case "bce":
                return [(np.clip(Y_pred[i], 1e-15, 1-1e-15) - Y_actual[i]) / (np.clip(Y_pred[i], 1e-15, 1-1e-15) * (1 - np.clip(Y_pred[i], 1e-15, 1-1e-15))) for i in range(n)]
            case "cce":
                return [(Y_pred[i] - Y_actual[i]) for i in range(n)]

    def run(self, X: list[list[float]], Y: list[list[float]], epochs: int, intervals: int = 10):
        if len(X) != len(Y):
            raise ValueError(f"Error in NeuralNetwork.run(): X and Y must be the same length.\nCurrent lengths:\n\tX - {len(X)}\n\tY - {len(Y)}")
            
        for epoch in range(epochs):
            total_loss = 0
            for x, y in zip(X, Y):
                y_pred = self.forward(x)
                grad = self.gradient(y, y_pred)
                self.train(grad)
                total_loss += self.loss(y, y_pred)
            if intervals != 0 and epoch % (epochs // intervals) == 0:
                print(f"Epoch {epoch}: Loss = {total_loss/len(X)}")
    
    def test(self, X: list[list[float]], Y: list[list[float]], threshold: float = 0.5) -> float:

        if len(X) != len(Y):
            raise ValueError(f"Error in NeuralNetwork.test(): X and Y must be the same length.\nCurrent lengths:\n\tX - {len(X)}\n\tY - {len(Y)}")

        n = len(X)
        correct = 0.0

        for i in range(n):
            y_pred = self.forward(X[i])
            y_actual = Y[i]

            # Multiple outputs (one-hot multi-classifier)
            if len(y_pred) > 1:
                pred_class = np.argmax(y_pred)
                true_class = np.argmax(y_actual)
                if pred_class == true_class:
                    correct += 1

            # Single output (binary classifier or regression)
            else:
                if self.loss_method == "bce":  # Binary classifier
                    pred_class = 1 if y_pred[0] > threshold else 0
                    if pred_class == y_actual[0]:
                        correct += 1
                else:  # Regression
                    mse = (y_pred[0] - y_actual[0]) ** 2
                    variance = np.var([yt[0] for yt in Y]) or 1
                    correct += max(0, 1 - mse / variance)

        score = (correct / n) * 100
        return round(float(score), 2)
    

    def run_and_test(self, X: list[list[float]], Y: list[list[float]], epochs: int, partition: float = 0.7, intervals: int = 10, threshold: float = 0.5):
        if len(X) != len(Y):
            raise ValueError(f"Error in NeuralNetwork.run_and_test(): X and Y must be the same length.\nCurrent lengths:\n\tX - {len(X)}\n\tY - {len(Y)}")

        n = len(X)
        training_partition = int(n * partition)

        X_train = X[:training_partition]
        Y_train = Y[:training_partition]

        X_test = X[training_partition:]
        Y_test = Y[training_partition:]

        epochs_per_interval = epochs // intervals
        for interval in range(intervals):
            self.run(X_train, Y_train, epochs_per_interval, 0)
            self.test(X_test, Y_test, threshold)
            print(f"Interval {interval} (Epoch {interval * epochs_per_interval}):\t Training Accuracy = {self.test(X_train, Y_train, threshold)}%\t Test Accuracy = {self.test(X_test, Y_test, threshold)}%")

        print(f"Final Accuracy: {self.test(X_test, Y_test, threshold)}%")
        self.save_to_file("model_weights.txt")

    def save_to_file(self, filename: str):
        with open(filename, 'w') as file:
            for layer in self.layers:
                for neuron_weights in layer.Weights:
                    file.write(','.join(map(str, neuron_weights)) + '\n')
                file.write(','.join(map(str, layer.Bias)) + '\n')

    def load_from_file(self, filename: str):
        with open(filename, 'r') as file:
            lines = file.readlines()
            index = 0
            for layer in self.layers:
                for neuron_i in range(layer.output_size):
                    weights_line = lines[index].strip()
                    layer.Weights[neuron_i] = list(map(float, weights_line.split(',')))
                    index += 1
                bias_line = lines[index].strip()
                layer.Bias = list(map(float, bias_line.split(',')))
                index += 1
