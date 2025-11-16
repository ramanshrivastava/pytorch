# Mini-PyTorch → Real PyTorch Source Code Mapping
**Complete Reference Guide to PyTorch Internals**

---

## How to Use This Document

This document maps every component of Mini-PyTorch to the corresponding files in real PyTorch.

**Format**:
- **Mini-PyTorch**: File path in your mini implementation
- **Real PyTorch**: Actual file path in `/home/user/pytorch/`
- **Lines**: Approximate line count
- **Key Functions**: Most important functions to study
- **Complexity Difference**: What's simplified in Mini-PyTorch

---

## Phase 1: Tensor Core

### 1.1: Storage & Allocator

#### Storage

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `include/c10/core/Storage.h` | `/home/user/pytorch/c10/core/StorageImpl.h` | 150 vs 400 | We simplify: no device guards, no resizing |
| `src/c10/core/Storage.cpp` | `/home/user/pytorch/c10/core/Storage.cpp` | 100 vs 300 | We simplify: no weak storage, no data_ptr |

**Key Real PyTorch Functions**:
```cpp
// /home/user/pytorch/c10/core/StorageImpl.h:60
struct C10_API StorageImpl {
  StorageImpl(...);
  void release_resources() override;
  size_t nbytes() const;
  void set_nbytes(size_t size_bytes);
  bool resizable() const;
  at::DataPtr& mutable_data_ptr();
  // ... many more
};
```

**What We Simplified**:
- ✂ Device guards (CPU/CUDA switching)
- ✂ Weak storage (optimization)
- ✂ Resizing logic
- ✂ Context pointer (for custom metadata)

**Study Path**:
1. Read `/home/user/pytorch/c10/core/StorageImpl.h` (lines 1-200)
2. Compare with your `Storage.h`
3. Note what's missing in yours
4. Read comments explaining why each feature exists

---

#### Allocator

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `include/c10/core/Allocator.h` | `/home/user/pytorch/c10/core/Allocator.h` | 50 vs 200 | We simplify: no profiling hooks |
| `src/c10/core/CPUAllocator.cpp` | `/home/user/pytorch/c10/core/CPUAllocator.cpp` | 50 vs 150 | We simplify: no alignment, no profiling |

**Key Real PyTorch Code**:
```cpp
// /home/user/pytorch/c10/core/Allocator.h:30
struct C10_API Allocator {
  virtual ~Allocator() = default;
  virtual DataPtr allocate(size_t n) = 0;
  virtual DeleterFnPtr raw_deleter() const;
  void* raw_allocate(size_t n);
  void raw_deallocate(void* ptr);
};
```

**What We Simplified**:
- ✂ DataPtr (smart pointer wrapper)
- ✂ DeleterFnPtr (custom delete function)
- ✂ Profiling hooks (memory tracking)
- ✂ Alignment control

**Additional Real PyTorch Files**:
- `/home/user/pytorch/c10/core/CachingDeviceAllocator.h` (~300 lines) - Memory pooling for GPU
- `/home/user/pytorch/c10/xpu/XPUCachingAllocator.cpp` (~800 lines) - Intel XPU allocator

---

### 1.2: TensorImpl

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `include/c10/core/TensorImpl.h` | `/home/user/pytorch/c10/core/TensorImpl.h` | 200 vs 1,200 | We simplify: no autograd meta, no version counter |
| `src/c10/core/TensorImpl.cpp` | `/home/user/pytorch/c10/core/TensorImpl.cpp` | 100 vs 800 | We simplify: no dispatching, no hooks |

**Key Real PyTorch Structure**:
```cpp
// /home/user/pytorch/c10/core/TensorImpl.h:100
struct C10_API TensorImpl : public c10::intrusive_ptr_target {
  Storage storage_;
  std::unique_ptr<c10::SymbolicShapeMeta> symbolic_shape_meta_;
  std::unique_ptr<c10::impl::SizesAndStrides> sizes_and_strides_;
  DispatchKeySet key_set_;
  std::unique_ptr<c10::impl::PyObjectSlot> pyobj_slot_;
  std::unique_ptr<c10::AutogradMetaInterface> autograd_meta_;

  // Hundreds of methods...
  int64_t dim() const;
  int64_t size(int64_t d) const;
  IntArrayRef sizes() const;
  IntArrayRef strides() const;
  bool is_contiguous() const;
  void set_sizes_contiguous(...);
  void set_sizes_and_strides(...);
  // ... many more
};
```

**What We Simplified**:
- ✂ DispatchKeySet (operator dispatching)
- ✂ PyObjectSlot (Python object association)
- ✂ AutogradMetaInterface (gradient metadata)
- ✂ SymbolicShapeMeta (symbolic shapes for export)
- ✂ Named dimensions
- ✂ Version counter (for in-place ops)
- ✂ Hooks (pre/post operation callbacks)

**Must-Study Functions**:
```cpp
// /home/user/pytorch/c10/core/TensorImpl.cpp:80
int64_t TensorImpl::numel() const {
  return c10::multiply_integers(sizes());
}

// /home/user/pytorch/c10/core/TensorImpl.cpp:120
bool TensorImpl::is_contiguous_custom(MemoryFormat memory_format) const {
  // Complex logic for checking contiguity
  // ... ~50 lines
}
```

**Additional Real PyTorch Files**:
- `/home/user/pytorch/c10/core/UndefinedTensorImpl.h` (~100 lines) - Singleton for undefined tensors
- `/home/user/pytorch/c10/core/WrapDimMinimal.h` (~150 lines) - Dimension wrapping (negative indices)
- `/home/user/pytorch/c10/core/impl/SizesAndStrides.h` (~300 lines) - Optimized storage for sizes/strides

---

### 1.3: ScalarType

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `include/c10/core/ScalarType.h` | `/home/user/pytorch/c10/core/ScalarType.h` | 50 vs 500 | We simplify: 4 types vs 15+ types |

**Real PyTorch ScalarTypes**:
```cpp
// /home/user/pytorch/c10/core/ScalarType.h:20
enum class ScalarType : int8_t {
  Byte,           // uint8
  Char,           // int8
  Short,          // int16
  Int,            // int32
  Long,           // int64
  Half,           // float16
  Float,          // float32
  Double,         // float64
  ComplexHalf,    // complex32
  ComplexFloat,   // complex64
  ComplexDouble,  // complex128
  Bool,           // bool
  BFloat16,       // bfloat16 (Google brain float)
  // ... more
};
```

**What We Simplified**:
- ✂ Half precision (float16, bfloat16)
- ✂ Complex numbers
- ✂ Quantized types (qint8, quint8, etc.)
- ✂ Type promotion rules (what happens when int + float?)

**Must-Study Functions**:
```cpp
// /home/user/pytorch/c10/core/ScalarType.h:200
inline size_t elementSize(ScalarType t);
inline bool isFloatingType(ScalarType t);
inline bool isIntegralType(ScalarType t, bool includeBool);
inline ScalarType promoteTypes(ScalarType a, ScalarType b);
```

---

### 1.4: Tensor Operations

#### Factory Functions

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/aten/TensorFactories.cpp` | `/home/user/pytorch/aten/src/ATen/native/TensorFactories.cpp` | 300 vs 800 | We simplify: no options parsing, no dispatch |

**Key Real PyTorch Functions**:
```cpp
// /home/user/pytorch/aten/src/ATen/native/TensorFactories.cpp:50
Tensor zeros(IntArrayRef size, std::optional<ScalarType> dtype,
             std::optional<Layout> layout, std::optional<Device> device,
             std::optional<bool> pin_memory) {
  // Complex option handling
  // Dispatch to correct backend (CPU/CUDA/etc.)
  // ... ~30 lines
}

// /home/user/pytorch/aten/src/ATen/native/TensorFactories.cpp:150
Tensor randn(IntArrayRef size, std::optional<Generator> generator,
             TensorOptions options = {}) {
  // Random number generation
  // Different algorithms for CPU vs CUDA
  // ... ~40 lines
}
```

**What We Simplified**:
- ✂ TensorOptions parsing (complex option object)
- ✂ Layout (strided, sparse, mkldnn)
- ✂ Generator (random number generator state)
- ✂ Pin memory (page-locked memory for faster CPU-GPU transfer)

**Additional Real PyTorch Files**:
- `/home/user/pytorch/aten/src/ATen/native/Resize.cpp` (~300 lines) - Tensor resizing
- `/home/user/pytorch/aten/src/ATen/TensorIterator.h` (~600 lines) - Efficient iteration (crucial for ops!)

---

#### Binary Operations

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/aten/BinaryOps.cpp` | `/home/user/pytorch/aten/src/ATen/native/BinaryOps.cpp` | 400 vs 1,200 | We simplify: no TensorIterator, no vectorization |

**Key Real PyTorch Code**:
```cpp
// /home/user/pytorch/aten/src/ATen/native/BinaryOps.cpp:100
Tensor& add_out(const Tensor& self, const Tensor& other,
                const Scalar& alpha, Tensor& result) {
  // Complex dispatch logic
  auto iter = TensorIterator::binary_op(result, self, other);
  add_stub(iter.device_type(), iter, alpha);
  return result;
}
```

**Critical Concept: TensorIterator**
```cpp
// /home/user/pytorch/aten/src/ATen/TensorIterator.h:50
class TORCH_API TensorIterator {
  // Handles:
  // - Broadcasting
  // - Type promotion
  // - Efficient iteration (vectorization)
  // - Multi-device coordination
  // ... ~600 lines of complex logic
};
```

**What We Simplified**:
- ✂ TensorIterator (massive optimization!)
- ✂ CPU vectorization (AVX, SSE)
- ✂ GPU kernel dispatch
- ✂ Type promotion
- ✂ In-place operation handling

**Study Path**:
1. Read TensorIterator.h (understand the abstraction)
2. See how it's used in BinaryOps.cpp
3. Implement simplified version (loop over all elements)
4. Later: add TensorIterator for 10x speedup

---

#### Linear Algebra

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/aten/LinearAlgebra.cpp` | `/home/user/pytorch/aten/src/ATen/native/LinearAlgebra.cpp` | 500 vs 2,000 | We simplify: no BLAS, no batching |

**Key Real PyTorch Functions**:
```cpp
// /home/user/pytorch/aten/src/ATen/native/LinearAlgebra.cpp:200
Tensor matmul(const Tensor& tensor1, const Tensor& tensor2) {
  // Handles:
  // - 1D x 1D (dot product)
  // - 2D x 2D (matrix multiply)
  // - ND x ND (batched matmul)
  // Dispatches to:
  // - MKL (Intel CPU)
  // - cuBLAS (NVIDIA GPU)
  // - Custom kernels
  // ... ~100 lines of logic
}
```

**What We Simplified**:
- ✂ BLAS integration (MKL, OpenBLAS, cuBLAS)
- ✂ Batched operations
- ✂ Complex number support
- ✂ Strided matrix multiply

**Our Naive Implementation**:
```cpp
// Mini-PyTorch (simple triple loop)
for (int i = 0; i < M; i++) {
  for (int j = 0; j < N; j++) {
    float sum = 0;
    for (int k = 0; k < K; k++) {
      sum += A[i*K + k] * B[k*N + j];
    }
    C[i*N + j] = sum;
  }
}
// ~100x slower than BLAS, but correct!
```

**Additional Real PyTorch Files**:
- `/home/user/pytorch/aten/src/ATen/native/cpu/BlasKernel.cpp` (~400 lines) - CPU BLAS wrappers
- `/home/user/pytorch/aten/src/ATen/native/cuda/Blas.cpp` (~800 lines) - CUDA cuBLAS wrappers

---

## Phase 2: Autograd

### 2.1: Node & Edge

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `include/autograd/Node.h` | `/home/user/pytorch/torch/csrc/autograd/function.h` | 150 vs 600 | We simplify: no hooks, no anomaly detection |
| `src/autograd/Node.cpp` | `/home/user/pytorch/torch/csrc/autograd/function.cpp` | 100 vs 300 | We simplify: no metadata, no thread safety |

**Key Real PyTorch Structure**:
```cpp
// /home/user/pytorch/torch/csrc/autograd/function.h:80
struct TORCH_API Node : std::enable_shared_from_this<Node> {
  // Graph structure
  edge_list next_edges_;

  // Backward function (pure virtual)
  virtual variable_list apply(variable_list&& grads) = 0;

  // Metadata
  uint64_t sequence_nr() const;
  uint64_t topological_nr() const;

  // Hooks
  void add_pre_hook(std::unique_ptr<FunctionPreHook> hook);
  void add_post_hook(std::unique_ptr<FunctionPostHook> hook);

  // Anomaly detection
  void set_anomaly_metadata(...);

  // ... many more methods
};
```

**What We Simplified**:
- ✂ Topological numbering (for ordering)
- ✂ Sequence numbering (for priority)
- ✂ Hooks (pre/post backward)
- ✂ Anomaly mode (debugging NaNs)
- ✂ Thread safety
- ✂ Input metadata

**Must-Study Functions**:
```cpp
// /home/user/pytorch/torch/csrc/autograd/function.cpp:50
variable_list Node::operator()(variable_list&& inputs) {
  // Calls hooks, applies backward, handles errors
  // ... ~50 lines
  return apply(std::move(inputs));
}
```

---

### 2.2: AutogradMeta

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `include/autograd/AutogradMeta.h` | `/home/user/pytorch/torch/csrc/autograd/variable.h` | 100 vs 400 | We simplify: no version counter, no hooks |

**Key Real PyTorch Structure**:
```cpp
// /home/user/pytorch/torch/csrc/autograd/variable.h:50
struct TORCH_API AutogradMeta : public c10::AutogradMetaInterface {
  // Gradient
  Variable grad_;

  // Graph connection
  std::shared_ptr<Node> grad_fn_;
  std::weak_ptr<Node> grad_accumulator_;

  // Metadata
  uint32_t output_nr_ = 0;
  bool is_leaf_ = true;
  bool retains_grad_ = false;
  bool requires_grad_ = false;

  // Version tracking (for in-place ops)
  c10::VariableVersion version_counter_;

  // Hooks
  std::vector<std::shared_ptr<FunctionPreHook>> hooks_;
  std::vector<std::shared_ptr<FunctionPostHook>> post_hooks_;

  // ... more
};
```

**What We Simplified**:
- ✂ Version counter (detects in-place modification during backward)
- ✂ Grad accumulator (special node for leaf variables)
- ✂ Hooks
- ✂ `retains_grad` (keep grad for non-leaf variables)

---

### 2.3: Autograd Engine

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/autograd/Engine.cpp` | `/home/user/pytorch/torch/csrc/autograd/engine.cpp` | 400 vs 1,500 | We simplify: single-threaded, no priority queue |

**Key Real PyTorch Code**:
```cpp
// /home/user/pytorch/torch/csrc/autograd/engine.cpp:150
auto Engine::execute(const edge_list& roots,
                     const variable_list& inputs,
                     bool keep_graph,
                     bool create_graph,
                     const edge_list& outputs) -> variable_list {
  // 1. Initialize graph task (multi-threading coordination)
  // 2. Build execution order (topological sort)
  // 3. Execute nodes in order
  // 4. Accumulate gradients
  // 5. Handle exceptions
  // ... ~300 lines of complex logic
}
```

**Complexity in Real PyTorch**:
```cpp
// Multi-threaded execution
std::vector<std::thread> workers_;

// Priority queue (execute high-priority nodes first)
std::priority_queue<NodeTask> queue_;

// Exception handling (collect all exceptions)
std::vector<std::exception_ptr> exceptions_;

// Graph reentrant execution (backward during backward!)
std::atomic<bool> has_error_;
```

**Our Simplified Version**:
```cpp
// Single-threaded, simple topological sort
void Engine::execute(const std::vector<Edge>& roots, ...) {
  // 1. Topological sort (DFS)
  auto sorted = topo_sort(roots);

  // 2. Execute in reverse order
  for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) {
    auto grads = (*it)->backward(...);
    // Accumulate gradients
  }
}
```

**Additional Real PyTorch Files**:
- `/home/user/pytorch/torch/csrc/autograd/input_buffer.h` (~150 lines) - Buffers for gradient accumulation
- `/home/user/pytorch/torch/csrc/autograd/saved_variable.h` (~200 lines) - Saving tensors for backward

---

### 2.4: Backward Nodes (Generated)

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/autograd/Functions.cpp` | `/home/user/pytorch/torch/csrc/autograd/generated/Functions.cpp` | 1,000 vs 15,000 | Auto-generated from derivatives.yaml |

**Key Concept: Code Generation**

Real PyTorch **generates** backward nodes from:
```yaml
# /home/user/pytorch/tools/autograd/derivatives.yaml:100
- name: add.Tensor(Tensor self, Tensor other, Scalar alpha=1) -> Tensor
  self: grad
  other: grad * alpha

- name: mul.Tensor(Tensor self, Tensor other) -> Tensor
  self: grad * other
  other: grad * self

- name: matmul(Tensor self, Tensor mat2) -> Tensor
  self: grad.mm(mat2.t())
  mat2: self.t().mm(grad)
```

**Generated Code**:
```cpp
// /home/user/pytorch/torch/csrc/autograd/generated/Functions.cpp:500
struct AddBackward0 : public TraceableFunction {
  variable_list apply(variable_list&& grads) override {
    auto grad = grads[0];
    auto alpha = this->alpha;

    variable_list grad_inputs(2);
    grad_inputs[0] = grad;  // self gradient
    grad_inputs[1] = grad * alpha;  // other gradient
    return grad_inputs;
  }

  Scalar alpha;  // Saved from forward
};
```

**What We Simplify**:
- ✂ Code generation (write backward nodes manually)
- ✂ View backward (complex!)
- ✂ In-place backward
- ✂ Double backward (gradients of gradients)

**Study Path**:
1. Read `derivatives.yaml` (understand the DSL)
2. Look at generated `Functions.cpp`
3. Understand how formulas map to code

---

## Phase 3: Python Bindings

### 3.1: pybind11 Module

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/bindings/Module.cpp` | `/home/user/pytorch/torch/csrc/Module.cpp` | 300 vs 1,000 | We simplify: fewer bindings |

**Real PyTorch Binding Example**:
```cpp
// /home/user/pytorch/torch/csrc/Module.cpp:100
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Tensor class
  auto tensor_class = py::class_<Tensor>(m, "Tensor")
    .def("__add__", [](const Tensor& self, const Tensor& other) {
      return self.add(other);
    })
    .def("backward", &Tensor::backward, "gradient"_a = Tensor())
    .def("numpy", &tensor_to_numpy)
    .def_property_readonly("grad", [](const Tensor& self) {
      return self.grad();
    });

  // Factory functions
  m.def("zeros", &zeros, "size"_a, "dtype"_a = py::none(), ...);

  // Dtypes
  py::enum_<ScalarType>(m, "dtype")
    .value("float32", ScalarType::Float)
    .value("int64", ScalarType::Long);

  // ... hundreds more bindings
}
```

**Additional Real PyTorch Files**:
- `/home/user/pytorch/torch/csrc/autograd/python_variable.cpp` (~1,500 lines) - Tensor Python bindings
- `/home/user/pytorch/torch/csrc/utils/tensor_numpy.cpp` (~800 lines) - NumPy interop
- `/home/user/pytorch/torch/csrc/Dtype.cpp` (~300 lines) - Dtype bindings

---

## Phase 4: Neural Networks

### 4.1: nn.Module

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/python/torch/nn/modules/module.py` | `/home/user/pytorch/torch/nn/modules/module.py` | 300 vs 1,500 | We simplify: no hooks, no device management |

**Key Real PyTorch Code**:
```python
# /home/user/pytorch/torch/nn/modules/module.py:100
class Module:
    def __init__(self):
        self._parameters = OrderedDict()
        self._buffers = OrderedDict()
        self._modules = OrderedDict()
        self._forward_hooks = OrderedDict()
        self._backward_hooks = OrderedDict()
        # ... many more

    def forward(self, *input):
        raise NotImplementedError

    def __call__(self, *input, **kwargs):
        # Call hooks
        # Call forward
        # Call post-hooks
        # ... ~50 lines
```

**What We Simplified**:
- ✂ Hooks (forward, backward, pre-forward, etc.)
- ✂ Device management (cpu(), cuda())
- ✂ State dict versioning
- ✂ JIT compilation integration
- ✂ Distributed training hooks

---

## Phase 5: Optimizers

### 5.1: Optimizer Base

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/python/torch/optim/optimizer.py` | `/home/user/pytorch/torch/optim/optimizer.py` | 150 vs 500 | We simplify: no parameter groups, no state dict |

**Key Real PyTorch Structure**:
```python
# /home/user/pytorch/torch/optim/optimizer.py:50
class Optimizer:
    def __init__(self, params, defaults):
        self.state = defaultdict(dict)  # Per-parameter state
        self.param_groups = []          # Parameter grouping
        # ... complex initialization

    def step(self, closure=None):
        # Call closure (for LBFGS)
        # Update all parameter groups
        raise NotImplementedError

    def zero_grad(self, set_to_none=False):
        # Zero or set to None (memory efficiency)

    def state_dict(self):
        # Serialize optimizer state
```

**What We Simplified**:
- ✂ Parameter groups (different LR per layer)
- ✂ State dict (for checkpointing)
- ✂ Closure (for LBFGS optimizer)
- ✂ set_to_none (memory optimization)

---

## Advanced Features (Phase 2+)

### CUDA Backend

| Mini-PyTorch | Real PyTorch | Lines | Notes |
|--------------|--------------|-------|-------|
| `src/cuda/CUDAKernels.cu` | `/home/user/pytorch/aten/src/ATen/native/cuda/*.cu` | 500 vs 20,000+ | Hundreds of CUDA kernels |

**Example: CUDA Add Kernel**:
```cuda
// /home/user/pytorch/aten/src/ATen/native/cuda/BinaryAddKernel.cu:50
__global__ void add_kernel(float* out, const float* a, const float* b, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = a[idx] + b[idx];
  }
}

Tensor add_cuda(const Tensor& a, const Tensor& b) {
  auto out = empty_like(a);
  int threads = 256;
  int blocks = (a.numel() + threads - 1) / threads;
  add_kernel<<<blocks, threads>>>(out.data(), a.data(), b.data(), a.numel());
  return out;
}
```

**Complexity in Real PyTorch**:
- Vectorized loads (float4, etc.)
- Shared memory
- Grid-stride loops
- Cooperative groups
- Multiple kernel variants (for different sizes)

---

## Quick Reference: File Counts

| Component | Mini-PyTorch Files | Real PyTorch Files |
|-----------|-------------------|-------------------|
| **Core (c10)** | ~10 | ~150 |
| **Tensor Ops (aten)** | ~15 | ~800 |
| **Autograd** | ~10 | ~100 |
| **Python Bindings** | ~5 | ~200 |
| **Neural Networks** | ~10 | ~300 |
| **Optimizers** | ~5 | ~30 |
| **CUDA** | 0 (Phase 1) | ~500 |
| **Total** | **~55** | **~2,000+** |

---

## How to Navigate Real PyTorch Source

### Step 1: Understand the Structure
```
pytorch/
├── c10/          # Core abstractions (Device, Storage, TensorImpl)
├── aten/         # Tensor operations (the bulk of the code)
│   └── src/ATen/native/  # CPU/CUDA operator implementations
├── torch/
│   ├── csrc/     # C++ Python bindings
│   │   └── autograd/  # Autograd engine
│   └── nn/       # Python neural network layers
└── test/         # Tests (great for understanding usage!)
```

### Step 2: Find Functions
```bash
# Example: Find matmul implementation
cd /home/user/pytorch
grep -r "Tensor matmul" aten/src/ATen/native/

# Example: Find Adam optimizer
cat torch/optim/adam.py
```

### Step 3: Trace Execution
```python
import torch

# Set breakpoint
x = torch.zeros(2, 3)
# What gets called?
# 1. Python: torch/__init__.py:zeros()
# 2. Binding: torch/csrc/Module.cpp:zeros_binding()
# 3. C++: aten/src/ATen/native/TensorFactories.cpp:zeros()
# 4. Allocator: c10/core/CPUAllocator.cpp:allocate()
```

---

## Conclusion

This mapping shows:
1. **Mini-PyTorch is 5-10% of real PyTorch** (by line count)
2. **Real PyTorch handles many edge cases** we skip
3. **Core concepts are the same** (Storage, TensorImpl, Autograd graph)
4. **You can learn from real PyTorch** by reading the source

**Next Steps**:
1. Implement Mini-PyTorch (Phase 1-6)
2. Read real PyTorch source for each component
3. Add missing features incrementally
4. Contribute to PyTorch!

---

**Document Version**: 1.0
**Last Updated**: 2025-01-16
**PyTorch Version**: Latest main branch
