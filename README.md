# C++ Dense Neural Network (From Scratch, Zero Libraries)

Built a 2-layer dense neural network in pure C++ using only the STL. No Eigen, no PyTorch, no `<random>`—just flattened 1D `std::vector<float>` math, manual backpropagation, and a custom LCG seeded with `std::chrono` nanoseconds.

Right now it learns **XOR** over 5,000 epochs using ReLU + Softmax + Categorical Cross-Entropy.

---

## Why I built this
Mostly to stop treating `.backward()` like a black box. I wanted to actually derive the Softmax + Cross-Entropy cancellation, deal with matrix transposes on flat 1D arrays, and debug shape mismatches myself instead of letting a framework hide it.

---

## What's Inside (`Model-1_4.cpp`)
* **`Tensor2D`** — Lightweight 2D wrapper over a flat `std::vector<float>` with `std::optional` shape validation (`create()` returns `nullopt` if `r * c != size`). Returns `const vector<float>&` to avoid copying every epoch.
* **`Dense_Layer`** — Handles weights/biases (`w1`, `b1`, `w2`, `b2`), activations, forward pass, and full backprop in one class.
* **Custom PRNG (`rand_gen`)** — Simple linear congruential generator seeded via `high_resolution_clock` nanoseconds for uniform weight init in `[-0.1, 0.1]`.
* **Math helpers** — `dot()`, `vadd()`, `sub()`, `Trans2D()`, `neumul()`, `collapse_sum()`, `scale()`, `RelU()`, `RelU_grad()`, and numerically stable `softmax()` (max-shifted).
* **Adaptive learning rate guard** — Smoothly scales down `lr` by `32 / x.col()` if input features exceed 32.

---

## How the Math Flows
| Pass | Flow |
| :--- | :--- |
| **Forward** | `x · w1 + b1` → `ReLU` → `a1 · w2 + b2` → `Softmax` |
| **Backward** | `a2 - y` → `w2ᵀ` → `* ReLU_grad(z1)` → update `w2, b2, w1, b1` |

Because Categorical Cross-Entropy and Softmax cancel out when differentiated together, the output gradient simplifies straight to `prediction - target`.

---

## Quick Run
```bash
g++ -std=c++17 -O2 Model-1_4.cpp -o model
./model
