# Mini-PyTorch: Getting Started Guide
**Your First Steps in Building a Deep Learning Framework**

---

## Prerequisites

### Required Knowledge
- ✅ **C++17**: Classes, templates, smart pointers, STL
- ✅ **Python 3.8+**: OOP, decorators, context managers
- ✅ **Linear Algebra**: Matrix multiplication, vectors, gradients
- ✅ **Calculus**: Derivatives, chain rule, partial derivatives
- ✅ **Basic ML**: Neural networks, backpropagation concept

### Recommended Background
- 📚 "Effective C++" by Scott Meyers
- 📚 "Deep Learning" by Goodfellow, Bengio, Courville (Chapter 6: Optimization)
- 📚 "Automatic Differentiation in Machine Learning: a Survey" (Baydin et al., 2018)

### Tools Required
- **Compiler**: GCC 9.4+ or Clang 10+ (C++17 support)
- **CMake**: 3.15+
- **Python**: 3.8+
- **pybind11**: Latest (for Python bindings)
- **Catch2** or **Google Test**: For C++ unit tests
- **pytest**: For Python tests

---

## Project Setup

### Step 1: Create Directory Structure

```bash
mkdir mini-pytorch
cd mini-pytorch

# Create directory structure
mkdir -p src/{c10/core,c10/util,aten,autograd,bindings,python/torch}
mkdir -p include/{c10/core,c10/util,aten,autograd}
mkdir -p tests/{cpp,python}
mkdir -p docs/{adrs,comparisons,checkpoints,references}
mkdir -p examples
mkdir -p tools/{visualizer,profiler,debugger}

# Create initial files
touch CMakeLists.txt
touch README.md
touch src/c10/core/{Allocator.h,Allocator.cpp}
touch src/c10/core/{Storage.h,Storage.cpp}
touch tests/cpp/test_allocator.cpp
```

### Step 2: Setup CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.15)
project(MiniPyTorch VERSION 0.1.0 LANGUAGES CXX)

# C++17 required
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build options
option(BUILD_PYTHON "Build Python bindings" ON)
option(BUILD_TESTS "Build tests" ON)

# Include directories
include_directories(${PROJECT_SOURCE_DIR}/src)
include_directories(${PROJECT_SOURCE_DIR}/include)

# Core library
file(GLOB_RECURSE CORE_SOURCES
    "src/c10/*.cpp"
    "src/aten/*.cpp"
    "src/autograd/*.cpp"
)

add_library(mini_pytorch SHARED ${CORE_SOURCES})

# Python bindings (if enabled)
if(BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    find_package(pybind11 REQUIRED)

    pybind11_add_module(torch_mini src/bindings/Module.cpp)
    target_link_libraries(torch_mini PRIVATE mini_pytorch)
endif()

# Tests (if enabled)
if(BUILD_TESTS)
    enable_testing()
    find_package(Catch2 REQUIRED)

    file(GLOB TEST_SOURCES "tests/cpp/*.cpp")
    foreach(test_src ${TEST_SOURCES})
        get_filename_component(test_name ${test_src} NAME_WE)
        add_executable(${test_name} ${test_src})
        target_link_libraries(${test_name} mini_pytorch Catch2::Catch2)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()
```

### Step 3: Create README.md

```markdown
# Mini-PyTorch

A minimal implementation of PyTorch for learning purposes.

## Build

\`\`\`bash
mkdir build && cd build
cmake ..
make -j4
\`\`\`

## Test

\`\`\`bash
cd build
ctest
\`\`\`

## Learn

See [MINI_PYTORCH_LEARNING_GUIDE.md](MINI_PYTORCH_LEARNING_GUIDE.md) for the complete learning framework.
```

---

## Commit 1.1: Storage & Allocator (Foundation)

**Goal**: Implement raw memory management
**Lines**: ~300
**Time Estimate**: 3-4 hours

### ADR-001: Storage Design

Create `docs/adrs/ADR-001-storage-design.md`:

```markdown
# ADR-001: Storage and Allocator Design

**Status**: Accepted
**Date**: 2025-01-16
**PyTorch Reference**: `/home/user/pytorch/c10/core/Storage.cpp`

## Context

Tensors need underlying memory storage that can be:
- Allocated/deallocated
- Shared between tensors (views, slices)
- Reference-counted (automatic cleanup)

## Decision

Separate Storage (data) from TensorImpl (metadata).

### Design

\`\`\`cpp
class Storage {
    void* data_ptr_;           // Raw memory
    size_t size_bytes_;        // Size in bytes
    Allocator* allocator_;     // How to free
    std::atomic<int> refcount_; // Reference counting
};
\`\`\`

## Rationale

1. **Separation of Concerns**: Data vs metadata
2. **Memory Sharing**: Multiple tensors can share storage (views)
3. **Pluggable Allocators**: CPU, CUDA, custom allocators

## PyTorch Comparison

Real PyTorch: `/home/user/pytorch/c10/core/StorageImpl.h` (~500 lines)
- More complex: intrusive_ptr, device guards, resizing
- We simplify: basic shared_ptr, single device (CPU)

## Trade-offs

✅ Simple to understand
✅ Supports basic views/slicing
❌ No memory pooling (slower)
❌ No CUDA support yet
```

### Implementation

**File: `include/c10/core/Allocator.h`**

```cpp
#pragma once
#include <cstddef>

namespace c10 {

// Abstract allocator interface
class Allocator {
public:
    virtual ~Allocator() = default;

    // Allocate 'size' bytes, return pointer
    virtual void* allocate(size_t size) = 0;

    // Free memory at 'ptr'
    virtual void deallocate(void* ptr) = 0;
};

// CPU allocator (uses malloc/free)
class CPUAllocator : public Allocator {
public:
    void* allocate(size_t size) override;
    void deallocate(void* ptr) override;

    // Singleton instance
    static CPUAllocator* get();
};

} // namespace c10
```

**File: `src/c10/core/Allocator.cpp`**

```cpp
#include "c10/core/Allocator.h"
#include <cstdlib>
#include <iostream>

namespace c10 {

void* CPUAllocator::allocate(size_t size) {
    if (size == 0) {
        return nullptr;
    }

    void* ptr = std::malloc(size);
    if (!ptr) {
        throw std::bad_alloc();
    }

    #ifdef DEBUG
    std::cout << "Allocated " << size << " bytes at " << ptr << std::endl;
    #endif

    return ptr;
}

void CPUAllocator::deallocate(void* ptr) {
    if (!ptr) {
        return;
    }

    #ifdef DEBUG
    std::cout << "Deallocating " << ptr << std::endl;
    #endif

    std::free(ptr);
}

CPUAllocator* CPUAllocator::get() {
    static CPUAllocator allocator;
    return &allocator;
}

} // namespace c10
```

**File: `include/c10/core/Storage.h`**

```cpp
#pragma once
#include "c10/core/Allocator.h"
#include <memory>
#include <cstddef>

namespace c10 {

class Storage {
public:
    // Create storage with size bytes
    Storage(size_t size_bytes, Allocator* allocator = CPUAllocator::get())
        : size_bytes_(size_bytes), allocator_(allocator) {
        if (size_bytes_ > 0) {
            data_ptr_ = allocator_->allocate(size_bytes_);
        }
    }

    // Destructor: free memory
    ~Storage() {
        if (data_ptr_) {
            allocator_->deallocate(data_ptr_);
        }
    }

    // Disable copy (use shared_ptr to share)
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    // Enable move
    Storage(Storage&& other) noexcept
        : data_ptr_(other.data_ptr_),
          size_bytes_(other.size_bytes_),
          allocator_(other.allocator_) {
        other.data_ptr_ = nullptr;
        other.size_bytes_ = 0;
    }

    // Accessors
    void* data() const { return data_ptr_; }
    size_t size() const { return size_bytes_; }
    Allocator* allocator() const { return allocator_; }

private:
    void* data_ptr_ = nullptr;
    size_t size_bytes_ = 0;
    Allocator* allocator_ = nullptr;
};

// Shared storage (reference-counted)
using StoragePtr = std::shared_ptr<Storage>;

// Helper to create shared storage
inline StoragePtr make_storage(size_t size_bytes, Allocator* allocator = CPUAllocator::get()) {
    return std::make_shared<Storage>(size_bytes, allocator);
}

} // namespace c10
```

### Tests

**File: `tests/cpp/test_storage.cpp`**

```cpp
#include <catch2/catch.hpp>
#include "c10/core/Storage.h"
#include <cstring>

using namespace c10;

TEST_CASE("Storage: Basic allocation", "[storage]") {
    Storage storage(100);
    REQUIRE(storage.data() != nullptr);
    REQUIRE(storage.size() == 100);
}

TEST_CASE("Storage: Zero size", "[storage]") {
    Storage storage(0);
    REQUIRE(storage.data() == nullptr);
    REQUIRE(storage.size() == 0);
}

TEST_CASE("Storage: Write and read", "[storage]") {
    Storage storage(100);
    char* data = static_cast<char*>(storage.data());

    // Write
    std::strcpy(data, "Hello, PyTorch!");

    // Read
    REQUIRE(std::strcmp(data, "Hello, PyTorch!") == 0);
}

TEST_CASE("Storage: Move semantics", "[storage]") {
    Storage storage1(100);
    void* ptr = storage1.data();

    // Move
    Storage storage2(std::move(storage1));

    REQUIRE(storage2.data() == ptr);
    REQUIRE(storage2.size() == 100);
    REQUIRE(storage1.data() == nullptr);  // Moved from
}

TEST_CASE("Storage: Shared ownership", "[storage]") {
    auto storage = make_storage(100);

    // Share
    auto storage2 = storage;

    REQUIRE(storage.use_count() == 2);
    REQUIRE(storage->data() == storage2->data());
}
```

### Learning Checkpoint 1.1

**Concepts to Understand**:
1. What is the difference between Storage and Tensor?
   - **Answer**: Storage = raw memory, Tensor = metadata + pointer to Storage
2. Why use an abstract Allocator interface?
   - **Answer**: Allows different allocators (CPU, CUDA, custom pools)
3. Why shared_ptr instead of unique_ptr?
   - **Answer**: Tensors can share storage (views, slices)

**Exercises**:
1. Add debug logging to track allocations
2. Implement a DebugAllocator that logs all alloc/dealloc
3. Write a test that creates 100 storages and checks for memory leaks (valgrind)

**Commands**:
```bash
# Build
cd build && cmake .. && make -j4

# Run tests
./test_storage

# Check for memory leaks
valgrind --leak-check=full ./test_storage
```

---

## Commit 1.2: ScalarType & TensorImpl (Metadata)

**Goal**: Define tensor metadata structure
**Lines**: ~500
**Time Estimate**: 4-5 hours

### Files to Create

**File: `include/c10/core/ScalarType.h`**

```cpp
#pragma once
#include <cstdint>
#include <string>

namespace c10 {

// Supported data types
enum class ScalarType : int8_t {
    Float,    // float32
    Double,   // float64
    Int,      // int32
    Long,     // int64
};

// Get size in bytes
inline size_t element_size(ScalarType dtype) {
    switch (dtype) {
        case ScalarType::Float: return sizeof(float);
        case ScalarType::Double: return sizeof(double);
        case ScalarType::Int: return sizeof(int32_t);
        case ScalarType::Long: return sizeof(int64_t);
        default: return 0;
    }
}

// Get type name
inline std::string dtype_name(ScalarType dtype) {
    switch (dtype) {
        case ScalarType::Float: return "float32";
        case ScalarType::Double: return "float64";
        case ScalarType::Int: return "int32";
        case ScalarType::Long: return "int64";
        default: return "unknown";
    }
}

} // namespace c10
```

**File: `include/c10/core/TensorImpl.h`**

```cpp
#pragma once
#include "c10/core/Storage.h"
#include "c10/core/ScalarType.h"
#include <vector>
#include <cstdint>
#include <numeric>

namespace c10 {

class TensorImpl {
public:
    // Constructor
    TensorImpl(
        StoragePtr storage,
        int64_t storage_offset,
        std::vector<int64_t> sizes,
        std::vector<int64_t> strides,
        ScalarType dtype
    ) : storage_(storage),
        storage_offset_(storage_offset),
        sizes_(std::move(sizes)),
        strides_(std::move(strides)),
        dtype_(dtype) {}

    // Accessors
    const std::vector<int64_t>& sizes() const { return sizes_; }
    const std::vector<int64_t>& strides() const { return strides_; }
    int64_t size(int64_t dim) const { return sizes_.at(dim); }
    int64_t stride(int64_t dim) const { return strides_.at(dim); }
    int64_t dim() const { return sizes_.size(); }
    int64_t numel() const {
        return std::accumulate(sizes_.begin(), sizes_.end(), 1LL, std::multiplies<>());
    }

    ScalarType dtype() const { return dtype_; }
    StoragePtr storage() const { return storage_; }
    int64_t storage_offset() const { return storage_offset_; }

    // Data pointer (typed)
    void* data() const {
        char* base = static_cast<char*>(storage_->data());
        return base + storage_offset_ * element_size(dtype_);
    }

    // Check if contiguous
    bool is_contiguous() const {
        int64_t expected_stride = 1;
        for (int i = sizes_.size() - 1; i >= 0; --i) {
            if (strides_[i] != expected_stride) {
                return false;
            }
            expected_stride *= sizes_[i];
        }
        return true;
    }

private:
    StoragePtr storage_;
    int64_t storage_offset_;
    std::vector<int64_t> sizes_;
    std::vector<int64_t> strides_;
    ScalarType dtype_;
};

using TensorImplPtr = std::shared_ptr<TensorImpl>;

} // namespace c10
```

**File: `tests/cpp/test_tensor_impl.cpp`**

```cpp
#include <catch2/catch.hpp>
#include "c10/core/TensorImpl.h"

using namespace c10;

TEST_CASE("TensorImpl: 2D contiguous", "[tensor_impl]") {
    // 2x3 contiguous tensor
    auto storage = make_storage(6 * sizeof(float));
    std::vector<int64_t> sizes = {2, 3};
    std::vector<int64_t> strides = {3, 1};  // Row-major

    TensorImpl impl(storage, 0, sizes, strides, ScalarType::Float);

    REQUIRE(impl.dim() == 2);
    REQUIRE(impl.size(0) == 2);
    REQUIRE(impl.size(1) == 3);
    REQUIRE(impl.numel() == 6);
    REQUIRE(impl.is_contiguous());
}

TEST_CASE("TensorImpl: Transposed (non-contiguous)", "[tensor_impl]") {
    // 2x3 tensor, transposed to 3x2
    auto storage = make_storage(6 * sizeof(float));
    std::vector<int64_t> sizes = {3, 2};
    std::vector<int64_t> strides = {1, 3};  // Column-major!

    TensorImpl impl(storage, 0, sizes, strides, ScalarType::Float);

    REQUIRE(impl.dim() == 2);
    REQUIRE(impl.size(0) == 3);
    REQUIRE(impl.size(1) == 2);
    REQUIRE(impl.numel() == 6);
    REQUIRE(!impl.is_contiguous());  // Not contiguous!
}

TEST_CASE("TensorImpl: Storage offset", "[tensor_impl]") {
    // Slice of larger storage
    auto storage = make_storage(10 * sizeof(float));
    std::vector<int64_t> sizes = {5};
    std::vector<int64_t> strides = {1};

    TensorImpl impl(storage, 2, sizes, strides, ScalarType::Float);

    float* data = static_cast<float*>(impl.data());
    float* storage_data = static_cast<float*>(storage->data());

    // data should be offset by 2 floats
    REQUIRE(data == storage_data + 2);
}
```

### Learning Checkpoint 1.2

**Concepts to Understand**:
1. What are strides? Why do we need them?
   - **Answer**: Strides define memory layout. Allow zero-copy transpose, slicing.
2. What does `is_contiguous()` mean?
   - **Answer**: Elements are laid out sequentially in memory (row-major order).
3. Draw memory layout for a 2x3 tensor transposed to 3x2.

**Exercises**:
1. Compute strides for a 3x4x5 tensor
2. Implement a `transpose()` function (just swap sizes/strides)
3. Write a test for a 1D slice of a 2D tensor

---

## Build and Test

```bash
# Initial setup
cd mini-pytorch

# Build
mkdir build && cd build
cmake ..
make -j4

# Run tests
ctest --verbose

# Expected output:
# test_storage ............... Passed
# test_tensor_impl ........... Passed
```

---

## Next Steps

After completing Commit 1.1 and 1.2:

1. **Commit 1.3**: Tensor wrapper class + factory functions
   - `Tensor` class (user-facing API)
   - `zeros()`, `ones()`, `rand()` functions

2. **Commit 1.4**: Elementwise operations
   - `add()`, `mul()`, `exp()`, `log()`
   - Broadcasting logic

3. **Continue through Phase 1**: Complete tensor operations

4. **Move to Phase 2**: Autograd engine

---

## Debugging Tips

### Memory Leaks
```bash
valgrind --leak-check=full ./test_storage
```

### Segmentation Faults
```bash
gdb ./test_storage
(gdb) run
(gdb) backtrace  # When it crashes
```

### Print Debugging
```cpp
#ifdef DEBUG
std::cout << "Debug: sizes = ";
for (auto s : sizes) std::cout << s << " ";
std::cout << std::endl;
#endif
```

### Comparing with PyTorch
```python
import torch
x = torch.zeros(2, 3)
print(x.stride())  # Compare with your strides
print(x.storage_offset())
```

---

## Common Mistakes to Avoid

### ❌ Mistake 1: Forgetting storage_offset in data()
```cpp
// WRONG
void* data() const {
    return storage_->data();  // Ignores offset!
}

// RIGHT
void* data() const {
    char* base = static_cast<char*>(storage_->data());
    return base + storage_offset_ * element_size(dtype_);
}
```

### ❌ Mistake 2: Incorrect stride calculation
```cpp
// For 2x3 tensor (row-major):
// WRONG strides: {1, 2}
// RIGHT strides: {3, 1}  (stride[i] = product of sizes[i+1:])
```

### ❌ Mistake 3: Not handling empty tensors
```cpp
// Check for zero size
if (sizes_.empty() || numel() == 0) {
    // Handle empty case
}
```

---

## Resources for Commit 1.1-1.2

### PyTorch Source to Study
1. `/home/user/pytorch/c10/core/Allocator.h` - See real allocator design
2. `/home/user/pytorch/c10/core/Storage.cpp` - Compare with your implementation
3. `/home/user/pytorch/c10/core/TensorImpl.h` - Study full TensorImpl (~1,200 lines)

### Concepts to Review
1. **Reference Counting**: https://en.cppreference.com/w/cpp/memory/shared_ptr
2. **Strides**: https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html
3. **Row-major vs Column-major**: https://en.wikipedia.org/wiki/Row-_and_column-major_order

---

## Success Criteria for First Two Commits

After Commit 1.1-1.2, you should be able to:

- ✅ Allocate and free memory using custom allocators
- ✅ Create Storage objects with reference counting
- ✅ Create TensorImpl with sizes, strides, dtype
- ✅ Understand the difference between contiguous and non-contiguous tensors
- ✅ Compute correct strides for multi-dimensional arrays
- ✅ Run all tests without memory leaks (valgrind clean)

---

**Ready to start? Clone the repo structure and begin with Commit 1.1!**

**Questions?** Read ADR-001 and study PyTorch's c10/core/ directory.

**Next Document**: See `MINI_PYTORCH_LEARNING_GUIDE.md` for the complete roadmap.

---

**Document Version**: 1.0
**Last Updated**: 2025-01-16
