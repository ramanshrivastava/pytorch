# Mini-PyTorch Learning Framework
**A Comprehensive, Historically-Grounded, Reasoning-Based Approach to Understanding PyTorch**

Based on Real PyTorch Codebase Analysis

---

## Quick Reference

### What's in Real PyTorch
- **Total Code**: ~1,000,000+ lines (Python + C++)
- **Python Files**: ~4,154 files
- **C++/CUDA Files**: ~4,595 files
- **Main Components**: 6 core systems
- **Tensor Operations**: 2,000+ operations
- **Autograd Functions**: 100+ primitive operations

### What Your Mini Version Should Have
- **Target Size**: 8,000-15,000 lines total
  - C++ Core: 5,000-8,000 lines
  - Python Bindings: 2,000-4,000 lines
  - Tests: 1,000-3,000 lines
- **Core Tensor Ops**: ~50 operations
- **Basic Types**: 3-4 dtypes (float32, int32, float64, int64)
- **Devices**: CPU only initially (GPU in Phase 2+)
- **Autograd**: Reverse-mode AD for basic ops
- **Memory**: Simple malloc/free (no caching initially)

---

## Architecture Overview

```
Python Frontend (torch.*)
         ↓
    Python C API (pybind11)
         ↓
    ATen Dispatcher
         ↓
┌────────────────────────┐
│   Tensor Operations    │
│  (CPU/CUDA backends)   │
└────────────────────────┘
         ↓
    Autograd Engine
    (Backward Graph)
         ↓
    Gradient Tensors
```

### Detailed Component Flow

```
User Code: y = (x * 2).sum()
     ↓
Python Bindings (pybind11)          [500-1,000 lines]
     ↓
Tensor API Layer                     [1,000-2,000 lines]
  ├─ TensorImpl (storage + metadata)
  ├─ TensorOptions (dtype, device, layout)
  └─ Dispatch System (operator registry)
     ↓
Operator Implementations             [2,000-3,000 lines]
  ├─ Math Ops (add, mul, matmul, etc.)
  ├─ Reduction Ops (sum, mean, etc.)
  ├─ Creation Ops (zeros, ones, rand)
  └─ Indexing/Slicing
     ↓
Autograd Engine                      [1,500-2,500 lines]
  ├─ Function/Node (computation graph)
  ├─ Edge (connections between nodes)
  ├─ Engine (backward pass executor)
  └─ GradMode (enable/disable tracking)
     ↓
Backend Execution                    [1,000-2,000 lines]
  ├─ Storage (raw memory management)
  ├─ Allocator (malloc wrapper)
  └─ Device (CPU/CUDA abstraction)
```

---

## Component Design Details

### 1. TENSOR CORE (2,000-3,000 lines)

**Purpose**: Fundamental multi-dimensional array with metadata

#### Core Data Structure

```cpp
// c10/core/TensorImpl.h equivalent
struct TensorImpl {
    // Storage pointer (actual data)
    Storage storage_;

    // Shape and stride information
    std::vector<int64_t> sizes_;      // [2, 3, 4] for 2x3x4 tensor
    std::vector<int64_t> strides_;    // [12, 4, 1] for contiguous

    // Metadata
    int64_t storage_offset_;          // Offset into storage
    ScalarType dtype_;                // float32, int64, etc.
    Device device_;                   // CPU or CUDA
    bool requires_grad_;              // Track gradients?

    // Autograd connection
    std::shared_ptr<AutogradMeta> autograd_meta_;

    // Reference counting
    std::atomic<int> refcount_;
};

// Simplified Storage (raw memory)
struct Storage {
    void* data_ptr_;
    size_t size_bytes_;
    Allocator* allocator_;
    Device device_;
};
```

#### Key Operations to Implement

**Creation**:
- `zeros(sizes, dtype, device)` - All zeros
- `ones(sizes, dtype, device)` - All ones
- `rand(sizes, dtype, device)` - Uniform [0, 1)
- `randn(sizes, dtype, device)` - Normal(0, 1)
- `empty(sizes, dtype, device)` - Uninitialized
- `arange(start, end, step)` - Range tensor
- `from_blob(data, sizes)` - Wrap existing memory

**Elementwise Arithmetic**:
- `add(a, b)` - Element-wise addition
- `sub(a, b)` - Subtraction
- `mul(a, b)` - Multiplication
- `div(a, b)` - Division
- `neg(a)` - Negation
- `exp(a)` - Exponential
- `log(a)` - Natural logarithm
- `pow(a, n)` - Power
- `sqrt(a)` - Square root

**Linear Algebra**:
- `matmul(a, b)` - Matrix multiplication
- `mm(a, b)` - Alias for 2D matmul
- `dot(a, b)` - Dot product (1D)
- `transpose(a, dim0, dim1)` - Swap dimensions
- `t(a)` - Transpose 2D matrix

**Reductions**:
- `sum(a, dim?, keepdim?)` - Sum along dimension
- `mean(a, dim?, keepdim?)` - Mean
- `max(a, dim?)` - Maximum
- `min(a, dim?)` - Minimum

**Shape Operations**:
- `reshape(a, new_shape)` - Change shape (copy if needed)
- `view(a, new_shape)` - Change shape (no copy)
- `squeeze(a, dim?)` - Remove size-1 dims
- `unsqueeze(a, dim)` - Add size-1 dim
- `cat(tensors, dim)` - Concatenate
- `split(a, sizes, dim)` - Split into chunks

**Indexing**:
- `getitem(a, indices)` - Index/slice
- `setitem(a, indices, value)` - Set slice
- `masked_select(a, mask)` - Boolean indexing

**PyTorch Reference**: `/home/user/pytorch/aten/src/ATen/native/`
- TensorFactories.cpp (~800 lines)
- BinaryOps.cpp (~400 lines)
- LinearAlgebra.cpp (~1,200 lines)
- Indexing.cpp (~1,000 lines)

---

### 2. AUTOGRAD ENGINE (1,500-2,500 lines)

**Purpose**: Automatic differentiation via reverse-mode AD (backpropagation)

#### Computation Graph Structure

```cpp
// torch/csrc/autograd/function.h equivalent
struct Node {
    // Operator name (for debugging)
    std::string name_;

    // Forward pass: stores what's needed for backward
    std::vector<Tensor> saved_tensors_;
    std::vector<int64_t> saved_ints_;
    std::vector<double> saved_floats_;

    // Graph structure
    std::vector<Edge> next_edges_;  // Connections to previous nodes

    // Backward function
    virtual std::vector<Tensor> backward(
        const std::vector<Tensor>& grad_outputs
    ) = 0;
};

// Connection between nodes
struct Edge {
    std::shared_ptr<Node> function_;
    uint32_t input_nr_;  // Which input of the function
};

// Metadata attached to tensors
struct AutogradMeta {
    Tensor grad_;                     // Accumulated gradient
    std::shared_ptr<Node> grad_fn_;   // Node that created this tensor
    uint32_t output_nr_;              // Which output of grad_fn
    int64_t version_;                 // For version checking
    bool is_leaf_;                    // Leaf variable?
};
```

#### Example: Addition Backward

```cpp
// AddBackward node
struct AddBackward : public Node {
    AddBackward() : Node("AddBackward") {}

    // Forward: y = a + b
    // Saved: nothing needed (addition gradient is simple)

    // Backward: grad_a = grad_y, grad_b = grad_y
    std::vector<Tensor> backward(
        const std::vector<Tensor>& grad_outputs
    ) override {
        Tensor grad_y = grad_outputs[0];
        return {grad_y, grad_y};  // Gradient to both inputs
    }
};
```

#### Example: Matrix Multiply Backward

```cpp
struct MatmulBackward : public Node {
    Tensor a_;  // Saved from forward
    Tensor b_;

    // Forward: y = a @ b
    // Saved: a, b (needed for gradient computation)

    // Backward:
    //   grad_a = grad_y @ b.T
    //   grad_b = a.T @ grad_y
    std::vector<Tensor> backward(
        const std::vector<Tensor>& grad_outputs
    ) override {
        Tensor grad_y = grad_outputs[0];
        Tensor grad_a = matmul(grad_y, transpose(b_, 0, 1));
        Tensor grad_b = matmul(transpose(a_, 0, 1), grad_y);
        return {grad_a, grad_b};
    }
};
```

#### Autograd Nodes to Implement

Core Operations (~30 nodes):
- `AddBackward` - Addition
- `MulBackward` - Multiplication
- `MatmulBackward` - Matrix multiply
- `SumBackward` - Summation
- `MeanBackward` - Mean
- `ExpBackward` - Exponential
- `LogBackward` - Logarithm
- `PowBackward` - Power
- `NegBackward` - Negation
- `TransposeBackward` - Transpose
- `ReshapeBackward` - Reshape/view
- `CatBackward` - Concatenate
- `SplitBackward` - Split
- `IndexBackward` - Indexing/slicing
- `ReluBackward` - ReLU activation
- `SigmoidBackward` - Sigmoid
- `TanhBackward` - Tanh

**PyTorch Reference**: `/home/user/pytorch/torch/csrc/autograd/`
- engine.cpp (~800 lines) - Backward execution
- function.cpp (~300 lines) - Base Node class
- generated/Functions.cpp (~15,000 lines, auto-generated)

---

### 3. PYTHON BINDINGS (1,000-2,000 lines)

**Purpose**: Expose C++ tensor operations to Python

#### Using pybind11

```cpp
// torch/csrc/Module.cpp equivalent
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

// Expose Tensor class
py::class_<Tensor>(m, "Tensor")
    .def("size", &Tensor::sizes)
    .def("dim", &Tensor::dim)
    .def("requires_grad_", &Tensor::set_requires_grad)
    .def("backward", &Tensor::backward)
    .def("numpy", &Tensor::to_numpy)
    .def("__add__", [](const Tensor& a, const Tensor& b) {
        return add(a, b);
    })
    .def("__mul__", [](const Tensor& a, const Tensor& b) {
        return mul(a, b);
    })
    .def("__repr__", &Tensor::to_string);

// Factory functions
m.def("zeros", &zeros, "Create zero tensor");
m.def("ones", &ones, "Create ones tensor");
m.def("randn", &randn, "Create random normal tensor");

// Operations
m.def("add", &add, "Add tensors");
m.def("matmul", &matmul, "Matrix multiply");
m.def("sum", &sum, "Sum reduction");
```

#### Python User Interface

```python
import torch

# Creation
x = torch.zeros(2, 3)           # 2x3 zero tensor
y = torch.randn(3, 4)           # 3x4 random tensor

# Operations
x.requires_grad_(True)          # Enable gradient tracking
z = torch.matmul(x, y)          # Matrix multiply
loss = z.sum()                  # Scalar loss

# Backward pass
loss.backward()                 # Compute gradients
print(x.grad)                   # Access gradient
```

**PyTorch Reference**: `/home/user/pytorch/torch/csrc/`
- Module.cpp (~500 lines) - Main Python module
- autograd/python_*.cpp (~5,000 lines) - Autograd bindings
- Dtype.cpp, Device.cpp (~300 lines each)

---

### 4. NEURAL NETWORK MODULE (1,000-2,000 lines)

**Purpose**: High-level building blocks for neural networks

#### Module Base Class

```python
# torch/nn/Module.py equivalent
class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self):
        """Recursively yield all parameters"""
        for name, param in self._parameters.items():
            yield param
        for name, module in self._modules.items():
            yield from module.parameters()

    def zero_grad(self):
        """Zero all parameter gradients"""
        for p in self.parameters():
            if p.grad is not None:
                p.grad = torch.zeros_like(p)
```

#### Common Layers

```python
# Linear layer: y = x @ W^T + b
class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.randn(out_features, in_features) * 0.01
        self.bias = torch.zeros(out_features)
        self.weight.requires_grad_(True)
        self.bias.requires_grad_(True)
        self._parameters = {'weight': self.weight, 'bias': self.bias}

    def forward(self, x):
        # x: [batch, in_features]
        # weight: [out_features, in_features]
        return torch.matmul(x, self.weight.t()) + self.bias

# ReLU activation
class ReLU(Module):
    def forward(self, x):
        return torch.maximum(x, torch.zeros_like(x))

# Sigmoid activation
class Sigmoid(Module):
    def forward(self, x):
        return 1.0 / (1.0 + torch.exp(-x))

# Example network
class TwoLayerNet(Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = Linear(input_size, hidden_size)
        self.relu = ReLU()
        self.fc2 = Linear(hidden_size, output_size)
        self._modules = {'fc1': self.fc1, 'relu': self.relu, 'fc2': self.fc2}

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
```

**PyTorch Reference**: `/home/user/pytorch/torch/nn/`
- modules/module.py (~1,500 lines)
- modules/linear.py (~150 lines)
- modules/activation.py (~300 lines)

---

### 5. OPTIMIZERS (500-1,000 lines)

**Purpose**: Update parameters based on gradients

```python
# torch/optim/Optimizer.py equivalent
class Optimizer:
    def __init__(self, parameters):
        self.parameters = list(parameters)

    def zero_grad(self):
        for p in self.parameters:
            if p.grad is not None:
                p.grad = torch.zeros_like(p)

    def step(self):
        raise NotImplementedError

# Stochastic Gradient Descent
class SGD(Optimizer):
    def __init__(self, parameters, lr=0.01, momentum=0.0):
        super().__init__(parameters)
        self.lr = lr
        self.momentum = momentum
        self.velocities = [torch.zeros_like(p) for p in parameters]

    def step(self):
        for p, v in zip(self.parameters, self.velocities):
            if p.grad is None:
                continue

            # v = momentum * v + grad
            v.mul_(self.momentum).add_(p.grad)

            # p = p - lr * v
            p.add_(v, alpha=-self.lr)

# Adam optimizer
class Adam(Optimizer):
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(parameters)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = [torch.zeros_like(p) for p in parameters]  # 1st moment
        self.v = [torch.zeros_like(p) for p in parameters]  # 2nd moment
        self.t = 0

    def step(self):
        self.t += 1
        for p, m, v in zip(self.parameters, self.m, self.v):
            if p.grad is None:
                continue

            # m = beta1 * m + (1 - beta1) * grad
            m.mul_(self.beta1).add_(p.grad, alpha=1 - self.beta1)

            # v = beta2 * v + (1 - beta2) * grad^2
            v.mul_(self.beta2).add_(p.grad.pow(2), alpha=1 - self.beta2)

            # Bias correction
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)

            # p = p - lr * m_hat / (sqrt(v_hat) + eps)
            p.add_(m_hat / (v_hat.sqrt() + self.eps), alpha=-self.lr)
```

**PyTorch Reference**: `/home/user/pytorch/torch/optim/`
- optimizer.py (~300 lines)
- sgd.py (~200 lines)
- adam.py (~250 lines)

---

### 6. LOSS FUNCTIONS (300-500 lines)

```python
# Mean Squared Error
class MSELoss(Module):
    def forward(self, predictions, targets):
        diff = predictions - targets
        return (diff * diff).mean()

# Cross Entropy (for classification)
class CrossEntropyLoss(Module):
    def forward(self, logits, targets):
        # logits: [batch, num_classes]
        # targets: [batch] (class indices)

        # Softmax: exp(x) / sum(exp(x))
        exp_logits = torch.exp(logits)
        probs = exp_logits / exp_logits.sum(dim=1, keepdim=True)

        # Negative log likelihood
        batch_size = logits.size(0)
        log_probs = torch.log(probs)

        # Gather log probs for correct classes
        loss = 0.0
        for i in range(batch_size):
            loss += -log_probs[i, targets[i]]

        return loss / batch_size

# Binary Cross Entropy
class BCELoss(Module):
    def forward(self, predictions, targets):
        # predictions, targets: [batch, ...]
        # BCL = -[y*log(p) + (1-y)*log(1-p)]
        return -(targets * torch.log(predictions) +
                 (1 - targets) * torch.log(1 - predictions)).mean()
```

**PyTorch Reference**: `/home/user/pytorch/torch/nn/modules/loss.py` (~700 lines)

---

## Implementation Roadmap

### Phase 1: Tensor Core (Week 1-2, ~3,000 lines)

**Goals**: Basic tensor operations without autograd

#### Commit 1.1: Project Setup + Storage/Allocator
- **Lines**: 300
- **CPython Ref**: c10/core/Allocator.h, Storage.cpp
- **Historical**: PyTorch 0.1 (2016) - Initial tensor storage
- **Learning Focus**: Memory management, reference counting

```cpp
// Deliverables
struct Allocator {
    virtual void* allocate(size_t bytes) = 0;
    virtual void deallocate(void* ptr) = 0;
};

struct CPUAllocator : Allocator { /* malloc/free */ };
struct Storage { /* data_ptr, size, allocator */ };
```

#### Commit 1.2: TensorImpl + Metadata
- **Lines**: 500
- **PyTorch Ref**: c10/core/TensorImpl.h (~800 lines simplified)
- **Historical**: PyTorch 0.2 - TensorImpl abstraction
- **Learning Focus**: Shape, strides, contiguity

```cpp
// Deliverables
struct TensorImpl {
    Storage storage;
    std::vector<int64_t> sizes, strides;
    ScalarType dtype;
    Device device;
    // Methods: size(), dim(), is_contiguous(), etc.
};
```

#### Commit 1.3: Tensor Creation Ops
- **Lines**: 400
- **PyTorch Ref**: aten/src/ATen/native/TensorFactories.cpp
- **Historical**: PyTorch 0.1 - Factory functions
- **Learning Focus**: Memory initialization, dtype handling

```cpp
// Deliverables
Tensor zeros(IntArrayRef sizes, ScalarType dtype, Device device);
Tensor ones(IntArrayRef sizes, ScalarType dtype, Device device);
Tensor rand(IntArrayRef sizes, ScalarType dtype, Device device);
Tensor arange(double start, double end, double step);
```

#### Commit 1.4: Elementwise Operations
- **Lines**: 600
- **PyTorch Ref**: aten/src/ATen/native/BinaryOps.cpp
- **Historical**: PyTorch 0.1 - Basic arithmetic
- **Learning Focus**: Broadcasting, dtype promotion, vectorization

```cpp
// Deliverables
Tensor add(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor exp(const Tensor& a);
Tensor log(const Tensor& a);
// + operator overloading
```

#### Commit 1.5: Shape Operations
- **Lines**: 500
- **PyTorch Ref**: aten/src/ATen/native/TensorShape.cpp
- **Historical**: PyTorch 0.2 - View semantics
- **Learning Focus**: View vs copy, stride manipulation

```cpp
// Deliverables
Tensor reshape(const Tensor& a, IntArrayRef new_shape);
Tensor view(const Tensor& a, IntArrayRef new_shape);
Tensor transpose(const Tensor& a, int64_t dim0, int64_t dim1);
Tensor squeeze(const Tensor& a, int64_t dim);
```

#### Commit 1.6: Reductions & Linear Algebra
- **Lines**: 700
- **PyTorch Ref**: aten/src/ATen/native/LinearAlgebra.cpp
- **Historical**: PyTorch 0.1 - BLAS integration (simplified for MVP)
- **Learning Focus**: Reduction algorithms, matrix multiply

```cpp
// Deliverables
Tensor sum(const Tensor& a, int64_t dim, bool keepdim);
Tensor mean(const Tensor& a, int64_t dim, bool keepdim);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor dot(const Tensor& a, const Tensor& b);
```

**Checkpoint 1**: Implement matrix operations from scratch
- Write a 2x2 matrix multiply by hand
- Trace memory layout for transposed tensor
- Compute sum reduction manually

---

### Phase 2: Autograd Engine (Week 2-3, ~2,500 lines)

**Goals**: Automatic differentiation for all Phase 1 ops

#### Commit 2.1: Node & Edge Structure
- **Lines**: 400
- **PyTorch Ref**: torch/csrc/autograd/function.h
- **Historical**: PyTorch 0.1 - Inspired by Chainer (2015)
- **Learning Focus**: Computation graph representation

```cpp
// Deliverables
struct Node {
    std::string name;
    std::vector<Edge> next_edges;
    virtual std::vector<Tensor> backward(
        const std::vector<Tensor>& grad_outputs) = 0;
};

struct Edge { std::shared_ptr<Node> function; uint32_t input_nr; };
struct AutogradMeta { /* grad_fn, output_nr, is_leaf */ };
```

#### Commit 2.2: Backward Nodes for Arithmetic
- **Lines**: 800
- **PyTorch Ref**: torch/csrc/autograd/generated/Functions.cpp (simplified)
- **Historical**: PyTorch 0.1 - Reverse-mode AD
- **Learning Focus**: Gradient formulas, chain rule

```cpp
// Deliverables
struct AddBackward : Node { /* grad_a = grad_y, grad_b = grad_y */ };
struct MulBackward : Node { /* grad_a = grad_y * b, grad_b = grad_y * a */ };
struct ExpBackward : Node { /* grad = grad_y * exp(x) */ };
struct LogBackward : Node { /* grad = grad_y / x */ };
// + 10 more operations
```

#### Commit 2.3: Autograd Engine (Backward Execution)
- **Lines**: 600
- **PyTorch Ref**: torch/csrc/autograd/engine.cpp (~800 lines)
- **Historical**: PyTorch 0.2 - Topological sort execution
- **Learning Focus**: Graph traversal, gradient accumulation

```cpp
// Deliverables
class Engine {
    void execute(const std::vector<Edge>& roots,
                 const std::vector<Tensor>& grad_outputs);
    // Topological sort
    // Execute backward() for each node
    // Accumulate gradients at leaf variables
};
```

#### Commit 2.4: Gradient Hooks & grad_fn Connection
- **Lines**: 400
- **PyTorch Ref**: torch/csrc/autograd/variable.cpp
- **Historical**: PyTorch 0.3 - Hook mechanism
- **Learning Focus**: Forward-backward linking

```cpp
// Deliverables
void Tensor::backward(const Tensor& gradient);
void Tensor::set_requires_grad(bool requires_grad);
std::vector<Tensor> Engine::run_backward(/* ... */);
```

#### Commit 2.5: MatMul & Reduction Backward
- **Lines**: 300
- **PyTorch Ref**: tools/autograd/derivatives.yaml
- **Historical**: PyTorch 0.2 - Complex gradient formulas
- **Learning Focus**: Matrix calculus

```cpp
// Deliverables
struct MatmulBackward : Node {
    // grad_a = grad_y @ b.T
    // grad_b = a.T @ grad_y
};
struct SumBackward : Node { /* gradient broadcasting */ };
struct MeanBackward : Node { /* divide by num elements */ };
```

**Checkpoint 2**: Compute gradients by hand
- Manually compute ∂(x²)/∂x
- Trace backward graph for `z = (x + y) * y`
- Implement custom backward for `f(x) = x³`

---

### Phase 3: Python Bindings (Week 3-4, ~1,500 lines)

**Goals**: Expose C++ to Python with NumPy interop

#### Commit 3.1: pybind11 Setup + Tensor Bindings
- **Lines**: 400
- **PyTorch Ref**: torch/csrc/Module.cpp
- **Historical**: PyTorch 0.1 - Python-first design
- **Learning Focus**: C++/Python interop, reference counting

```cpp
// Deliverables
py::class_<Tensor>(m, "Tensor")
    .def("__add__", &tensor_add)
    .def("backward", &Tensor::backward)
    .def("numpy", &to_numpy);
```

#### Commit 3.2: Factory Functions & Dtypes
- **Lines**: 300
- **PyTorch Ref**: torch/csrc/Dtype.cpp
- **Historical**: PyTorch 0.4 - Tensor/Variable merge
- **Learning Focus**: Python type system

```cpp
// Deliverables
m.def("zeros", &zeros);
m.def("randn", &randn);
py::enum_<ScalarType>(m, "dtype")
    .value("float32", ScalarType::Float)
    .value("int64", ScalarType::Long);
```

#### Commit 3.3: NumPy Interoperability
- **Lines**: 400
- **PyTorch Ref**: torch/csrc/utils/tensor_numpy.cpp
- **Historical**: PyTorch 0.1 - NumPy bridge (key differentiator vs TensorFlow)
- **Learning Focus**: Memory sharing, strides conversion

```cpp
// Deliverables
Tensor from_numpy(py::array_t<float> arr);  // Zero-copy
py::array_t<float> to_numpy(const Tensor& t);
```

#### Commit 3.4: Autograd Python API
- **Lines**: 400
- **PyTorch Ref**: torch/csrc/autograd/python_variable.cpp
- **Historical**: PyTorch 0.2 - .grad attribute
- **Learning Focus**: Property accessors

```python
# Deliverables (Python side)
x = torch.zeros(2, 3, requires_grad=True)
y = x.sum()
y.backward()
print(x.grad)  # Access gradient
```

**Checkpoint 3**: Build a simple Python extension
- Create a C++ function and call it from Python
- Convert NumPy array to/from custom tensor
- Profile memory usage (shared vs copied)

---

### Phase 4: Neural Network Layers (Week 4-5, ~1,500 lines)

**Goals**: High-level nn.Module abstraction

#### Commit 4.1: Module Base Class
- **Lines**: 300
- **PyTorch Ref**: torch/nn/modules/module.py (~1,500 lines simplified)
- **Historical**: PyTorch 0.1 - Inspired by Torch7 nn
- **Learning Focus**: OOP design, parameter management

```python
# Deliverables
class Module:
    def __init__(self): ...
    def forward(self, *args): raise NotImplementedError
    def parameters(self): ...
    def __call__(self, *args): return self.forward(*args)
```

#### Commit 4.2: Linear & Activations
- **Lines**: 400
- **PyTorch Ref**: torch/nn/modules/linear.py, activation.py
- **Historical**: PyTorch 0.1 - Core layers
- **Learning Focus**: Weight initialization, forward/backward

```python
# Deliverables
class Linear(Module): ...
class ReLU(Module): ...
class Sigmoid(Module): ...
class Tanh(Module): ...
```

#### Commit 4.3: Loss Functions
- **Lines**: 300
- **PyTorch Ref**: torch/nn/modules/loss.py
- **Historical**: PyTorch 0.1 - Loss API
- **Learning Focus**: Reduction modes

```python
# Deliverables
class MSELoss(Module): ...
class CrossEntropyLoss(Module): ...
class BCELoss(Module): ...
```

#### Commit 4.4: Sequential & ModuleList
- **Lines**: 200
- **PyTorch Ref**: torch/nn/modules/container.py
- **Historical**: PyTorch 0.2 - Container modules
- **Learning Focus**: Composition patterns

```python
# Deliverables
class Sequential(Module):
    def forward(self, x):
        for module in self._modules:
            x = module(x)
        return x
```

#### Commit 4.5: Example Networks
- **Lines**: 300
- **PyTorch Ref**: N/A (user code)
- **Historical**: PyTorch tutorials (2017+)
- **Learning Focus**: Putting it all together

```python
# Deliverables
class TwoLayerNet(Module): ...
class ConvNet(Module): ...  # If conv implemented
```

**Checkpoint 4**: Build a neural network from scratch
- Implement XOR network (2-2-1 architecture)
- Train on small dataset
- Visualize decision boundary

---

### Phase 5: Optimizers (Week 5-6, ~800 lines)

**Goals**: Gradient-based parameter updates

#### Commit 5.1: Optimizer Base Class
- **Lines**: 150
- **PyTorch Ref**: torch/optim/optimizer.py
- **Historical**: PyTorch 0.1 - Optimizer API
- **Learning Focus**: Parameter groups

```python
# Deliverables
class Optimizer:
    def zero_grad(self): ...
    def step(self): ...
```

#### Commit 5.2: SGD with Momentum
- **Lines**: 200
- **PyTorch Ref**: torch/optim/sgd.py
- **Historical**: Classic (1986) - Rumelhart et al.
- **Learning Focus**: Momentum acceleration

```python
# Deliverables
class SGD(Optimizer):
    def step(self):
        # v = momentum * v + grad
        # p = p - lr * v
```

#### Commit 5.3: Adam Optimizer
- **Lines**: 300
- **PyTorch Ref**: torch/optim/adam.py
- **Historical**: Adam paper (2014) - Kingma & Ba
- **Learning Focus**: Adaptive learning rates

```python
# Deliverables
class Adam(Optimizer):
    def step(self):
        # m = beta1 * m + (1-beta1) * grad
        # v = beta2 * v + (1-beta2) * grad^2
        # p = p - lr * m_hat / (sqrt(v_hat) + eps)
```

#### Commit 5.4: Learning Rate Scheduling
- **Lines**: 150
- **PyTorch Ref**: torch/optim/lr_scheduler.py
- **Historical**: PyTorch 0.3 - Scheduler API
- **Learning Focus**: Training dynamics

```python
# Deliverables
class StepLR:
    def step(self): ...
class ExponentialLR:
    def step(self): ...
```

**Checkpoint 5**: Train a classifier
- MNIST digit classification
- Compare SGD vs Adam
- Plot loss curves

---

### Phase 6: Training Loop & Utilities (Week 6-7, ~1,000 lines)

**Goals**: End-to-end training infrastructure

#### Commit 6.1: DataLoader (Simplified)
- **Lines**: 400
- **PyTorch Ref**: torch/utils/data/dataloader.py (simplified)
- **Historical**: PyTorch 0.2 - Data loading API
- **Learning Focus**: Batching, shuffling

```python
# Deliverables
class Dataset:
    def __len__(self): ...
    def __getitem__(self, idx): ...

class DataLoader:
    def __iter__(self): ...  # Yield batches
```

#### Commit 6.2: Training Loop Template
- **Lines**: 200
- **PyTorch Ref**: N/A (best practices)
- **Historical**: PyTorch tutorials
- **Learning Focus**: Training workflow

```python
# Deliverables
def train_epoch(model, dataloader, optimizer, loss_fn):
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = loss_fn(outputs, batch_y)
        loss.backward()
        optimizer.step()
```

#### Commit 6.3: Model Saving/Loading
- **Lines**: 200
- **PyTorch Ref**: torch/serialization.py
- **Historical**: PyTorch 0.3 - Pickle-based saving
- **Learning Focus**: Serialization

```python
# Deliverables
def save(model, path): ...
def load(path): ...
```

#### Commit 6.4: Example: Full MNIST Training
- **Lines**: 200
- **PyTorch Ref**: PyTorch examples repo
- **Historical**: Classic ML benchmark (1998)
- **Learning Focus**: Complete pipeline

```python
# Deliverables
# Load MNIST, define model, train, evaluate, save
# Achieve >95% accuracy
```

**Checkpoint 6**: Train your own model
- Define custom dataset
- Implement training loop
- Evaluate on test set
- Save/load trained model

---

## Historical Timeline: Mini-PyTorch ↔ PyTorch Evolution

| Commit | Our Feature | PyTorch Version | Year | Historical Context |
|--------|-------------|-----------------|------|-------------------|
| 1.1 | Storage/Allocator | Pre-0.1 (Torch7) | 2002-2016 | Lua Torch heritage |
| 1.2 | TensorImpl | PyTorch 0.1 | Jan 2017 | First public release |
| 1.3 | Factory functions | PyTorch 0.1 | Jan 2017 | NumPy-like API |
| 1.4 | Elementwise ops | PyTorch 0.1 | Jan 2017 | Broadcasting semantics |
| 2.1 | Autograd graph | PyTorch 0.1 | Jan 2017 | Chainer-inspired (2015) |
| 2.2 | Backward nodes | PyTorch 0.1 | Jan 2017 | Reverse-mode AD |
| 2.3 | Autograd engine | PyTorch 0.2 | Jan 2017 | Topological execution |
| 3.1 | Python bindings | PyTorch 0.1 | Jan 2017 | Python-first design |
| 3.3 | NumPy interop | PyTorch 0.1 | Jan 2017 | Zero-copy sharing |
| 4.1 | nn.Module | PyTorch 0.1 | Jan 2017 | Torch7 nn heritage |
| 5.2 | SGD optimizer | PyTorch 0.1 | Jan 2017 | Classic algorithm (1986) |
| 5.3 | Adam optimizer | PyTorch 0.1 | Jan 2017 | Kingma & Ba (2014) |
| Phase 2+ | CUDA support | PyTorch 0.1 | Jan 2017 | GPU acceleration |
| Phase 2+ | TorchScript | PyTorch 1.0 | Dec 2018 | Production deployment |
| Phase 2+ | torch.compile | PyTorch 2.0 | Mar 2023 | Compiler stack |

---

## File Organization for Mini-PyTorch

```
mini-pytorch/
├── README.md                          # Project overview
├── LEARNING_GUIDE.md                  # This document
├── HISTORICAL_TIMELINE.md             # Detailed history
│
├── docs/
│   ├── adrs/                          # Architecture Decision Records
│   │   ├── ADR-001-storage-design.md
│   │   ├── ADR-002-autograd-graph.md
│   │   ├── ADR-003-python-bindings.md
│   │   └── ...
│   │
│   ├── comparisons/                   # Mini vs Real PyTorch
│   │   ├── tensor-comparison.md
│   │   ├── autograd-comparison.md
│   │   └── ...
│   │
│   ├── checkpoints/                   # Learning checkpoints
│   │   ├── phase1-checkpoint.md
│   │   ├── phase2-checkpoint.md
│   │   └── ...
│   │
│   └── references/                    # Links to PyTorch source
│       ├── pytorch-source-map.md
│       ├── papers.md                  # Academic papers
│       └── peps.md                    # Python PEPs referenced
│
├── src/
│   ├── c10/                           # Core C++ (like PyTorch c10)
│   │   ├── core/
│   │   │   ├── Allocator.h/.cpp       (200 lines)
│   │   │   ├── Storage.h/.cpp         (300 lines)
│   │   │   ├── TensorImpl.h/.cpp      (800 lines)
│   │   │   ├── ScalarType.h           (100 lines)
│   │   │   ├── Device.h/.cpp          (150 lines)
│   │   │   └── Layout.h               (50 lines)
│   │   │
│   │   └── util/
│   │       ├── ArrayRef.h             (150 lines)
│   │       └── intrusive_ptr.h        (200 lines)
│   │
│   ├── aten/                          # ATen operations
│   │   ├── TensorFactories.cpp        (500 lines)
│   │   ├── BinaryOps.cpp              (600 lines)
│   │   ├── UnaryOps.cpp               (400 lines)
│   │   ├── TensorShape.cpp            (500 lines)
│   │   ├── LinearAlgebra.cpp          (700 lines)
│   │   ├── Reductions.cpp             (400 lines)
│   │   └── Indexing.cpp               (400 lines)
│   │
│   ├── autograd/                      # Autograd engine
│   │   ├── Node.h/.cpp                (400 lines)
│   │   ├── Edge.h                     (100 lines)
│   │   ├── Engine.h/.cpp              (600 lines)
│   │   ├── AutogradMeta.h/.cpp        (200 lines)
│   │   └── Functions.cpp              (1,200 lines)
│   │       # All backward nodes (AddBackward, MulBackward, etc.)
│   │
│   ├── bindings/                      # Python bindings
│   │   ├── Module.cpp                 (400 lines)
│   │   ├── TensorBindings.cpp         (300 lines)
│   │   ├── AutogradBindings.cpp       (400 lines)
│   │   └── DtypeBindings.cpp          (200 lines)
│   │
│   └── python/
│       └── torch/
│           ├── __init__.py            (300 lines)
│           ├── tensor.py              (200 lines)
│           ├── nn/
│           │   ├── __init__.py
│           │   ├── modules/
│           │   │   ├── module.py      (300 lines)
│           │   │   ├── linear.py      (150 lines)
│           │   │   ├── activation.py  (200 lines)
│           │   │   ├── loss.py        (300 lines)
│           │   │   └── container.py   (200 lines)
│           │   └── functional.py      (400 lines)
│           │
│           ├── optim/
│           │   ├── __init__.py
│           │   ├── optimizer.py       (150 lines)
│           │   ├── sgd.py             (200 lines)
│           │   ├── adam.py            (300 lines)
│           │   └── lr_scheduler.py    (150 lines)
│           │
│           └── utils/
│               └── data/
│                   ├── dataset.py     (150 lines)
│                   └── dataloader.py  (250 lines)
│
├── tests/
│   ├── test_tensor.py                 (500 lines)
│   ├── test_autograd.py               (600 lines)
│   ├── test_nn.py                     (400 lines)
│   ├── test_optim.py                  (300 lines)
│   └── test_integration.py            (400 lines)
│
├── examples/
│   ├── 01_basic_tensors.py
│   ├── 02_autograd_intro.py
│   ├── 03_linear_regression.py
│   ├── 04_neural_network.py
│   ├── 05_mnist_classification.py
│   └── 06_custom_dataset.py
│
├── tools/
│   ├── visualizer/                    # Computation graph viz
│   │   └── plot_graph.py
│   ├── profiler/                      # Performance profiling
│   │   └── benchmark.py
│   └── debugger/                      # Step-through debugger
│       └── grad_debugger.py
│
├── CMakeLists.txt
└── setup.py
```

---

## Architecture Decision Record (ADR) Template

```markdown
# ADR-XXX: [Decision Title]

**Status**: Accepted
**Date**: 2025-XX-XX
**Commit**: [hash]
**PyTorch Reference**: [file:line]
**Related Papers/PEPs**: [if applicable]

## Context
What problem are we solving? What are the constraints?

## Decision
What approach did we choose?

### Code Example
\`\`\`cpp
// Our mini-pytorch implementation
[code snippet]
\`\`\`

## Rationale

### Why This Approach?
1. Reason 1
2. Reason 2

### Alternatives Considered
- **Alternative A**: [why rejected]
- **Alternative B**: [why rejected]

## PyTorch Comparison

### What PyTorch Does
[Explanation + file references]

Real PyTorch code: `/home/user/pytorch/[file]:[lines]`

### What We're Doing Differently
[Simplifications + rationale]

## Historical Evolution
- **PyTorch 0.1 (2017)**: [original approach]
- **PyTorch 1.0 (2018)**: [major change]
- **PyTorch 2.0 (2023)**: [modern approach]

## Trade-offs

### Benefits
✅ Benefit 1
✅ Benefit 2

### Limitations
❌ Limitation 1
❌ Limitation 2

## Learning Outcomes
After this commit, you should understand:
1. [Concept 1]
2. [Concept 2]
3. [Concept 3]

## References
- PyTorch: `/home/user/pytorch/[file]:[lines]`
- Paper: [if applicable]
- Blog: [if applicable]
- Commit: [PyTorch commit hash if relevant]

## Exercises
1. [Hands-on exercise]
2. [Extension challenge]
3. [Debugging task]
```

---

## Learning Checkpoint Template

```markdown
# Phase X Checkpoint: [Phase Name]

## Self-Assessment Quiz

### Conceptual Understanding
1. **Question**: Why does PyTorch use strided tensors instead of always-contiguous memory?
   - **Answer**: Enables zero-copy transpose/slice operations
   - **Reference**: ADR-002, c10/core/TensorImpl.h

2. **Question**: How does autograd track computation graphs?
   - **Answer**: Each operation creates a Node linked via Edges
   - **Reference**: ADR-005, torch/csrc/autograd/function.h

### Code Comprehension
1. **Question**: What does this code compute?
   \`\`\`cpp
   Tensor grad_a = matmul(grad_y, transpose(b, 0, 1));
   \`\`\`
   **Answer**: Gradient of matrix multiply w.r.t. first input

## Hands-On Exercises

### Exercise 1: Implement Custom Op
**Task**: Add element-wise `square(x)` operation with autograd support
**Difficulty**: ⭐⭐☆☆☆
**Estimated Time**: 45 minutes
**Learning Goal**: Understand forward/backward pass

**Hints**:
- Forward: `y = x * x`
- Backward: `grad_x = 2 * x * grad_y`
- Reference: `MulBackward` in Functions.cpp

### Exercise 2: Debug Gradient Flow
**Task**: We've introduced a bug where gradients don't flow through ReLU. Find and fix it.
**Difficulty**: ⭐⭐⭐☆☆
**Bug Description**: `x.grad` is always zero after backprop through ReLU

**Hint**: Check the backward pass - ReLU gradient is 0 when input ≤ 0, but should be 1 when input > 0.

### Exercise 3: Extend to 2D Convolution
**Task**: Implement `conv2d()` operation
**Difficulty**: ⭐⭐⭐⭐☆
**Estimated Time**: 3 hours
**Learning Goal**: Advanced operator implementation

## Comparative Analysis

### Mini-PyTorch vs Real PyTorch

| Aspect | Mini-PyTorch | Real PyTorch | Why Different? |
|--------|--------------|--------------|----------------|
| Lines of code (tensor) | 3,000 | ~50,000 | We skip GPU, quantization, sparse |
| Operations | 50 | 2,000+ | Focus on common ops only |
| Devices | CPU | CPU/CUDA/ROCm/XPU | Production needs multi-backend |
| Dtypes | 4 | 12+ | Simplified type system |
| Autograd overhead | ~30% | ~15% | No optimization yet |

## Performance Benchmark

Run `make benchmark-phase-X` and compare results:

**Expected**:
- Matrix multiply (1000x1000): ~100ms (vs PyTorch ~10ms)
- Backward pass overhead: ~2x forward time
- Memory usage: ~1.2x PyTorch (no caching allocator yet)

**Bottleneck**: Naive matrix multiply (no BLAS)
**PyTorch's Solution**: cuBLAS/MKL integration

## Next Steps

Before moving to Phase X+1, ensure you can:
- ✅ Explain how tensors store data in memory
- ✅ Draw the autograd graph for `z = (x + y) * y`
- ✅ Implement a simple backward node
- ✅ Navigate PyTorch source code comfortably

## Suggested Reading
- [ ] "Automatic Differentiation in Machine Learning: a Survey" (Baydin et al., 2018)
- [ ] PyTorch internals blog: https://pytorch.org/blog/
- [ ] Real PyTorch code: `/home/user/pytorch/c10/core/TensorImpl.h`
```

---

## Key Design Decisions for Mini Version

### 1. Tensor Storage Approach
- **Real PyTorch**: Separate Storage object, reference-counted, complex caching allocator
- **Mini-PyTorch**: Simplified storage, basic refcounting, malloc/free
- **Why**: Focus on core concepts, not optimization

### 2. Autograd Graph
- **Real PyTorch**: Supports hooks, anomaly detection, double backward
- **Mini-PyTorch**: Basic forward/backward, single gradient computation
- **Why**: Core AD understanding more important than advanced features

### 3. Operator Dispatch
- **Real PyTorch**: Complex dispatcher (CPU/CUDA/Autograd/etc. keys)
- **Mini-PyTorch**: Simple function calls, manual autograd wrapping
- **Why**: Dispatcher is optimization, not fundamental concept

### 4. Python Bindings
- **Real PyTorch**: Custom pybind11 extensions, manual bindings
- **Mini-PyTorch**: Standard pybind11
- **Why**: Easier to understand, less boilerplate

### 5. Memory Management
- **Real PyTorch**: Caching allocator, memory pools, CUDA streams
- **Mini-PyTorch**: Simple malloc/free, basic refcounting
- **Why**: Memory management is separate learning topic

### 6. Dtype System
- **Real PyTorch**: 12+ dtypes, complex promotion rules
- **Mini-PyTorch**: 4 dtypes (float32, float64, int32, int64)
- **Why**: Type system complexity is not the focus

### 7. Broadcasting
- **Real PyTorch**: Full NumPy-style broadcasting
- **Mini-PyTorch**: Basic broadcasting for common cases
- **Why**: Can add incrementally, core concept is simple

---

## Testing Strategy

### Unit Tests per Component

#### Tensor Tests
```python
def test_tensor_creation():
    x = torch.zeros(2, 3)
    assert x.shape == (2, 3)
    assert x.dtype == torch.float32

def test_tensor_operations():
    x = torch.randn(2, 3)
    y = torch.randn(2, 3)
    z = x + y
    assert z.shape == (2, 3)

def test_broadcasting():
    x = torch.randn(2, 3)
    y = torch.randn(3)
    z = x + y  # Should broadcast y to (2, 3)
    assert z.shape == (2, 3)
```

#### Autograd Tests
```python
def test_simple_backward():
    x = torch.tensor([2.0], requires_grad=True)
    y = x * x
    y.backward()
    assert torch.allclose(x.grad, torch.tensor([4.0]))

def test_matmul_backward():
    x = torch.randn(3, 4, requires_grad=True)
    y = torch.randn(4, 5)
    z = torch.matmul(x, y)
    z.sum().backward()
    assert x.grad.shape == (3, 4)

def test_gradient_accumulation():
    x = torch.tensor([2.0], requires_grad=True)
    y = x + x + x  # 3 * x
    y.backward()
    assert torch.allclose(x.grad, torch.tensor([3.0]))
```

#### Integration Tests
```python
def test_linear_layer():
    layer = nn.Linear(10, 5)
    x = torch.randn(2, 10)
    y = layer(x)
    assert y.shape == (2, 5)

    y.sum().backward()
    assert layer.weight.grad.shape == (5, 10)

def test_training_loop():
    # Small XOR problem
    X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    Y = torch.tensor([[0.], [1.], [1.], [0.]])

    model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.MSELoss()

    for _ in range(1000):
        optimizer.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, Y)
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.01  # Should learn XOR
```

---

## Common Pitfalls to Avoid

### 1. Memory Management
❌ **Pitfall**: Forgetting to increment/decrement refcounts
✅ **Solution**: Use RAII wrappers (shared_ptr), test with Valgrind

### 2. Gradient Accumulation
❌ **Pitfall**: Not zeroing gradients between backward passes
✅ **Solution**: Always call `optimizer.zero_grad()`

### 3. In-place Operations
❌ **Pitfall**: Modifying tensors that are needed for backward pass
✅ **Solution**: Version checking or copy before modify

### 4. Broadcasting
❌ **Pitfall**: Not handling shape mismatches correctly
✅ **Solution**: Explicit shape checking, clear error messages

### 5. Autograd Graph Cycles
❌ **Pitfall**: Creating circular references in computation graph
✅ **Solution**: Weak pointers for parent edges

### 6. Dtype Promotion
❌ **Pitfall**: Unexpected dtype after operations
✅ **Solution**: Define explicit promotion rules (int + float = float)

### 7. Striding
❌ **Pitfall**: Assuming contiguous memory layout
✅ **Solution**: Always check `is_contiguous()`, call `contiguous()` if needed

---

## References to PyTorch Source

### Core Abstractions
- **TensorImpl**: `/home/user/pytorch/c10/core/TensorImpl.h` (~1,200 lines)
- **Storage**: `/home/user/pytorch/c10/core/Storage.cpp` (~300 lines)
- **Allocator**: `/home/user/pytorch/c10/core/Allocator.h` (~200 lines)
- **ScalarType**: `/home/user/pytorch/c10/core/ScalarType.h` (~150 lines)

### Tensor Operations
- **Factory functions**: `/home/user/pytorch/aten/src/ATen/native/TensorFactories.cpp` (~800 lines)
- **Binary ops**: `/home/user/pytorch/aten/src/ATen/native/BinaryOps.cpp` (~1,200 lines)
- **Linear algebra**: `/home/user/pytorch/aten/src/ATen/native/LinearAlgebra.cpp` (~2,000 lines)
- **Reductions**: `/home/user/pytorch/aten/src/ATen/native/ReduceOps.cpp` (~1,500 lines)

### Autograd
- **Engine**: `/home/user/pytorch/torch/csrc/autograd/engine.cpp` (~800 lines)
- **Function**: `/home/user/pytorch/torch/csrc/autograd/function.h` (~300 lines)
- **Variable**: `/home/user/pytorch/torch/csrc/autograd/variable.cpp` (~400 lines)
- **Backward formulas**: `/home/user/pytorch/tools/autograd/derivatives.yaml` (~8,000 lines)

### Python Bindings
- **Module**: `/home/user/pytorch/torch/csrc/Module.cpp` (~500 lines)
- **Tensor bindings**: `/home/user/pytorch/torch/csrc/autograd/python_variable.cpp` (~1,500 lines)
- **Dtype**: `/home/user/pytorch/torch/csrc/Dtype.cpp` (~300 lines)

### Neural Networks
- **Module.py**: `/home/user/pytorch/torch/nn/modules/module.py` (~1,500 lines)
- **Linear**: `/home/user/pytorch/torch/nn/modules/linear.py` (~150 lines)
- **Loss**: `/home/user/pytorch/torch/nn/modules/loss.py` (~700 lines)

### Optimizers
- **Optimizer base**: `/home/user/pytorch/torch/optim/optimizer.py` (~300 lines)
- **SGD**: `/home/user/pytorch/torch/optim/sgd.py` (~200 lines)
- **Adam**: `/home/user/pytorch/torch/optim/adam.py` (~250 lines)

---

## Academic Papers & Historical References

### Automatic Differentiation
- **"Automatic Differentiation in Machine Learning: a Survey"** (Baydin et al., 2018)
- **"Reverse-Mode AD"** (Speelpenning, 1980)
- **Chainer: Next-Generation Deep Learning Framework** (Tokui et al., 2015) - Inspired PyTorch's design

### Optimization
- **Adam: A Method for Stochastic Optimization** (Kingma & Ba, 2014)
- **On the momentum term in gradient descent** (Qian, 1999)

### Deep Learning Systems
- **"TensorFlow: A System for Large-Scale Machine Learning"** (Abadi et al., 2016)
- **"PyTorch: An Imperative Style Deep Learning Library"** (Paszke et al., 2019)

### Matrix Computation
- **"Matrix Computations"** (Golub & Van Loan, 2013) - Reference for linear algebra

---

## Tools for Learning

### 1. Computation Graph Visualizer
```python
# tools/visualizer/plot_graph.py
def visualize_graph(tensor):
    """
    Visualize autograd computation graph
    Shows: nodes (operations), edges (dependencies), gradients
    """
    # Output: GraphViz diagram
```

**Example**:
```python
x = torch.randn(2, 3, requires_grad=True)
y = torch.randn(3, 4, requires_grad=True)
z = torch.matmul(x, y)
loss = z.sum()

visualize_graph(loss)  # Shows: x -> MatMul -> Sum -> loss
```

### 2. Gradient Debugger
```python
# tools/debugger/grad_debugger.py
def debug_gradients(tensor):
    """
    Step-through backward pass
    Shows: which node is executing, inputs, outputs, saved tensors
    """
```

### 3. Performance Profiler
```python
# tools/profiler/benchmark.py
def profile_operation(op, *args):
    """
    Measure: forward time, backward time, memory usage
    Compare with real PyTorch
    """
```

---

## Recommended Learning Path

### Week 1-2: Tensor Core
**Read**:
- TensorImpl.h
- Storage.cpp
- TensorFactories.cpp

**Implement**:
- Phase 1 commits (1.1 - 1.6)

**Exercise**:
- Trace memory layout for transposed tensor
- Implement custom stride calculation

### Week 3-4: Autograd
**Read**:
- "Automatic Differentiation in Machine Learning: a Survey"
- function.h
- engine.cpp

**Implement**:
- Phase 2 commits (2.1 - 2.5)

**Exercise**:
- Compute gradients by hand for small network
- Debug gradient flow issues

### Week 5-6: Python + NN
**Read**:
- pybind11 documentation
- Module.py

**Implement**:
- Phase 3-4 commits

**Exercise**:
- Build custom C++ extension
- Train XOR network

### Week 7-8: Training Infrastructure
**Read**:
- Optimizer papers (Adam, etc.)
- PyTorch tutorials

**Implement**:
- Phase 5-6 commits

**Exercise**:
- Train MNIST classifier (>95% accuracy)
- Compare optimizers

---

## Success Criteria

After completing Mini-PyTorch, you should be able to:

### Understanding
- ✅ Explain how PyTorch stores tensors in memory (storage, strides)
- ✅ Describe how autograd builds and executes computation graphs
- ✅ Trace the full execution path from Python to C++ and back
- ✅ Derive gradient formulas for common operations
- ✅ Navigate the real PyTorch codebase confidently

### Implementation
- ✅ Implement new tensor operations with autograd support
- ✅ Add custom layers to nn.Module
- ✅ Write efficient C++ extensions for PyTorch
- ✅ Debug gradient flow issues
- ✅ Profile and optimize tensor operations

### Application
- ✅ Train neural networks from scratch
- ✅ Implement research papers in PyTorch
- ✅ Contribute to PyTorch open source
- ✅ Build custom deep learning systems

---

## Performance Expectations

### Mini-PyTorch (MVP)
- **Matrix multiply (1000x1000)**: ~100-200ms (naive triple loop)
- **Backward pass overhead**: ~2-3x forward time
- **Memory overhead**: ~1.5x (no caching allocator)
- **Lines of code**: ~10,000 total

### Real PyTorch
- **Matrix multiply (1000x1000)**: ~10ms (MKL/cuBLAS)
- **Backward pass overhead**: ~1.2-1.5x forward time (optimized)
- **Memory overhead**: ~1.1x (caching allocator)
- **Lines of code**: ~1,000,000+ total

### Optimization Opportunities (Phase 2+)
1. **BLAS integration** (MKL, OpenBLAS) - 10-20x speedup for matmul
2. **Caching allocator** - Reduce malloc overhead
3. **Fused operations** - Combine multiple ops (e.g., add+relu)
4. **CUDA backend** - 100x+ speedup for large tensors
5. **JIT compilation** (TorchScript) - Eliminate Python overhead

---

## FAQ

### Q: Why start with CPU only?
**A**: GPU programming adds significant complexity (CUDA, memory transfers, kernel launches). Master the core concepts on CPU first, then extend to GPU.

### Q: Why not implement all 2,000+ PyTorch operations?
**A**: The long tail of operations (quantization, sparse tensors, FFT, etc.) are specialized. The core 50 operations teach 90% of the concepts.

### Q: Should I optimize for performance?
**A**: Not initially. Get correctness first, then profile and optimize bottlenecks. Premature optimization obscures learning.

### Q: How does this compare to writing a Python interpreter?
**A**: Similar complexity (~10K lines), but different domain:
- **Interpreter**: Lexer → Parser → Bytecode → VM
- **ML Framework**: Tensor → Autograd → Operators → Training

Both teach systems programming, memory management, and API design.

### Q: Can I use this in production?
**A**: No! Mini-PyTorch is for learning. Use real PyTorch for any serious work.

---

## Next Steps After Mini-PyTorch

### Advanced Features to Add
1. **CUDA Backend** (GPU support)
2. **Distributed Training** (multi-GPU, multi-node)
3. **TorchScript** (JIT compilation)
4. **Quantization** (int8 inference)
5. **Mobile Deployment** (iOS/Android)
6. **Custom Operators** (C++ extensions)
7. **Profiling Tools** (torch.profiler)

### Related Learning Projects
1. **Mini-NumPy**: Understand ndarray internals
2. **Mini-CUDA**: Learn GPU programming
3. **Mini-Compiler**: Build TorchScript from scratch
4. **Mini-Distributed**: Implement AllReduce, parameter servers

---

## Good Luck!

Building a deep learning framework from scratch is challenging but incredibly rewarding. You'll gain:
- Deep understanding of how PyTorch works internally
- Ability to debug and optimize deep learning code
- Skills to contribute to PyTorch or build custom systems
- Appreciation for the engineering behind modern ML

**Start small, test often, and enjoy the journey!** 🚀

---

**Document Version**: 1.0
**Last Updated**: 2025-01-16
**Maintainer**: Mini-PyTorch Learning Project
**License**: Educational Use Only
