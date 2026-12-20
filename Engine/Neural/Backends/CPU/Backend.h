#pragma once

#include "Reference.h"
#include "../../Runtime/Session.h"

namespace prism::neural {

inline const DenseBackend kCpuDenseBackend{"CPU", &ReferenceForwardDense};

} // namespace prism::neural
