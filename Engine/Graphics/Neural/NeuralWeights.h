#pragma once

#include "../../Neural/Backends/CPU/Reference.h"

namespace prism::graphics::neural {

using prism::neural::u8;
using prism::neural::u16;
using prism::neural::u32;
using prism::neural::f32;
using prism::neural::kPnnMagic;
using prism::neural::kPnnVersion;
using prism::neural::kPnnHeaderSize;
using prism::neural::Activation;
using prism::neural::LayerKind;
using prism::neural::LayerDesc;
using prism::neural::NeuralNetwork;
using prism::neural::ParsePnn;
using prism::neural::LoadPnnFile;
using prism::neural::ReferenceForward;
using prism::neural::ReferenceForwardConv;
using prism::neural::HashEncode;

} // namespace prism::graphics::neural
