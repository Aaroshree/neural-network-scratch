import random
import math
hidden_wt = [
    [random.uniform(-1,1) * math.sqrt(1/2), random.uniform(-1,1) * math.sqrt(1/2)],
    [random.uniform(-1,1) * math.sqrt(1/2), random.uniform(-1,1) * math.sqrt(1/2)],
    [random.uniform(-1,1) * math.sqrt(1/2), random.uniform(-1,1) * math.sqrt(1/2)]
]
output_wt = [random.uniform(-1,1) * math.sqrt(1/3), random.uniform(-1,1) * math.sqrt(1/3), random.uniform(-1,1) * math.sqrt(1/3)]
hidden_biases=[random.uniform(-1,1), random.uniform(-1,1), random.uniform(-1,1)]
output_biases=[random.uniform(-1,1)]
inputs=[[0,0],[0,1],[1,0],[1,1]]
labels=[0,1,1,0]
def forward(x):
    z1=x[0]*hidden_wt[0][0]+x[1]*hidden_wt[0][1]+hidden_biases[0]
    z2=x[0]*hidden_wt[1][0]+x[1]*hidden_wt[1][1]+hidden_biases[1]
    z3=x[0]*hidden_wt[2][0]+x[1]*hidden_wt[2][1]+hidden_biases[2]
    a1=max(0,z1)
    a2=max(0,z2)
    a3=max(0,z3)
    z_out=a1*output_wt[0]+a2*output_wt[1]+a3*output_wt[2]+output_biases[0]
    y_pred=1/(1+2.718281828 ** (-z_out))
    return y_pred, a1, a2, a3, z1, z2, z3
def loss(y,y_pred):
    loss = -(y * math.log(y_pred) + (1-y) * math.log(1-y_pred))
    return(loss)
y_pred, a1, a2, a3, z1, z2, z3 = forward([0,0])
print(loss(0, y_pred))
def backward(x, y, y_pred, a1, a2, a3, z1, z2, z3):
    d_zout = y_pred - y
    d_output_wt = [d_zout * a1, d_zout * a2, d_zout * a3]
    d_output_bias = d_zout
    d_a1 = d_zout * output_wt[0]
    d_a2 = d_zout * output_wt[1]
    d_a3 = d_zout * output_wt[2]
    d_z1 = d_a1 * (1 if z1 > 0 else 0)
    d_z2 = d_a2 * (1 if z2 > 0 else 0)
    d_z3 = d_a3 * (1 if z3 > 0 else 0)
    d_hidden_wt = [
        [d_z1 * x[0], d_z1 * x[1]],
        [d_z2 * x[0], d_z2 * x[1]],
        [d_z3 * x[0], d_z3 * x[1]]
    ]
    d_hidden_biases = [d_z1, d_z2, d_z3]
    return d_output_wt, d_output_bias, d_hidden_wt, d_hidden_biases
lr = 0.5
for epoch in range(10000):
    for x, y in zip(inputs, labels):
        y_pred, a1, a2, a3, z1, z2, z3 = forward(x)
        d_output_wt, d_output_bias, d_hidden_wt, d_hidden_biases = backward(x, y, y_pred, a1, a2, a3, z1, z2, z3)
        for i in range(3):
            output_wt[i] -= lr * d_output_wt[i]
        output_biases[0] -= lr * d_output_bias
        for i in range(3):
            for j in range(2):
                hidden_wt[i][j] -= lr * d_hidden_wt[i][j]
            hidden_biases[i] -= lr * d_hidden_biases[i]
    if epoch % 1000 == 0:
        total_loss = sum(loss(labels[i], forward(inputs[i])[0]) for i in range(4))
        print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
print("\nFinal predictions:")
for x, y in zip(inputs, labels):
    pred = forward(x)[0]
    print(f"Input: {x} | Expected: {y} | Got: {pred:.4f} | {'✓' if round(pred)==y else '✗'}")