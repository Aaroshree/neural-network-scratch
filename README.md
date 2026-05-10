# Neural Network from Scratch — XOR Problem

I went back to history? Ha! Not really.

I built a pure math + Python solution for the XOR problem — the same one that broke the single perceptron back in the day. No major libraries, not because I can't use them or shouldn't, but because I wanted to actually learn.

This is my weekend project. Short, but highly knowledgeable. I locked in. 🔒

---

## What is this?

A neural network built from absolute scratch — no numpy, no tensorflow, no shortcuts. Just `random`, `math`, and Python. It learns the XOR logic gate through gradient descent and backpropagation, all implemented by hand.

XOR is a classic problem because it's **not linearly separable** — a single neuron can never solve it. You need a hidden layer to bend the decision boundary. That's exactly what this does.

---

## Architecture

```
Input Layer     →  2 neurons (the two XOR inputs)
Hidden Layer    →  3 neurons + ReLU activation
Output Layer    →  1 neuron + Sigmoid activation
Loss Function   →  Binary Cross Entropy
Optimizer       →  Gradient Descent (lr = 0.5)
Parameters      →  9 weights + 4 biases = 13 total
```

---

## Why these choices?

- **ReLU** in hidden layer — avoids vanishing gradient, introduces non-linearity
- **Sigmoid** in output — squishes prediction to (0, 1), interpretable as probability
- **BCE over MSE** — BCE gradients don't suffer from sigmoid saturation. The math cancels cleanly to just `(ŷ - y)`, giving strong learning signal throughout training
- **No numpy** — every dot product, every gradient, written by hand so I actually understand it

---

## How to run

No installs needed. Pure Python 3.

```bash
python nn.py
```

---

## Sample output

```
Epoch 0,    Loss: 2.6983
Epoch 1000, Loss: 0.0013
Epoch 2000, Loss: 0.0006
Epoch 9000, Loss: 0.0001

Final predictions:
Input: [0, 0] | Expected: 0 | Got: 0.0000 | ✓
Input: [0, 1] | Expected: 1 | Got: 1.0000 | ✓
Input: [1, 0] | Expected: 1 | Got: 1.0000 | ✓
Input: [1, 1] | Expected: 0 | Got: 0.0000 | ✓
```

---

## Known Limitations

Network converges ~40% of runs due to local minima — a known limitation of vanilla gradient descent without momentum. Next step: implement momentum or Adam optimizer.

---

## What I actually learned

- Why XOR cannot be solved by a single perceptron (linear separability)
- What weights, biases, and activation functions actually do mathematically
- How forward propagation flows data through the network
- How backpropagation uses the chain rule to assign blame to each weight
- Why BCE + Sigmoid is mathematically cleaner than MSE + Sigmoid
- Why random initialization matters (symmetry breaking)
- What a gradient actually means and why learning rate keeps it from overshooting

---

## File structure

```
neural-network-scratch/
└── nn.py        # entire network, one file, pure Python
```

---

## Built by

**Aaroshree** — GSSoC 2026 contributor, AI/Agents track.  
Built this before contributions opened to make sure I understood the foundations. Not just as a project — as proof to myself that I know what's happening under the hood.