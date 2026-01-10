import csv
from NeuralNetwork import *

X_data = []
Y_data = []

max_X = [float('-inf'), float('-inf'), float('-inf'), float('-inf'), float('-inf')]
min_X = [float('inf'), float('inf'), float('inf'), float('inf'), float('inf')]
max_Y = float('-inf')
min_Y = float('inf')

with open('Student_Performance.csv', newline='') as file:
    reader = csv.DictReader(file)
    for row in reader:
        X_data.append([int(row['Hours Studied']), int(row['Previous Scores']), 1 if row['Extracurricular Activities'] == 'Yes' else 0, int(row['Sleep Hours']), int(row['Sample Question Papers Practiced'])])
        Y_data.append([float(row['Performance Index'])])

        # Update min and max values for normalization
        for i in range(5):
            max_X[i] = max(max_X[i], X_data[-1][i])
            min_X[i] = min(min_X[i], X_data[-1][i])

        max_Y = max(max_Y, Y_data[-1][0])
        min_Y = min(min_Y, Y_data[-1][0])

# Normalize X_data
for i in range(len(X_data)):
    for j in range(5):
        X_data[i][j] = (X_data[i][j] - min_X[j]) / (max_X[j] - min_X[j])
    Y_data[i][0] = (Y_data[i][0] - min_Y) / (max_Y - min_Y)


nn = NeuralNetwork(
    input_size=5,
    output_size=1,
    hidden_depth=2,
    width=8,
    learning_rate=0.01,
    loss_method="mse",
    activation_function=leaky_relu,
    activation_derivative=leaky_relu_derivative,
    regularization=None,
    reg_rate=0.01
)

nn.run_and_test(X_data, Y_data, epochs=1000, intervals=10)

while True:
    x1 = int(input("---=====---\nEnter Hours Studied (int): ")) 
    x2 = int(input("Enter Previous Scores (int): "))
    x3 = 1 if input("Enter Extracurricular Activities (y/n): ") == 'y' else 0
    x4 = int(input("Enter Sleep Hours (int): "))
    x5 = int(input("Enter Sample Question Papers Practiced (int): "))

    # Normalize inputs
    x1 = (x1 - min_X[0]) / (max_X[0] - min_X[0])
    x2 = (x2 - min_X[1]) / (max_X[1] - min_X[1])
    x3 = (x3 - min_X[2]) / (max_X[2] - min_X[2])
    x4 = (x4 - min_X[3]) / (max_X[3] - min_X[3])
    x5 = (x5 - min_X[4]) / (max_X[4] - min_X[4])

    y_pred = nn.forward([x1, x2, x3, x4, x5])

    # Denormalize output
    y_pred[0] = y_pred[0] * (max_Y - min_Y) + min_Y

    print(f"Predicted Performance Index: {round(y_pred[0], 2)}")
