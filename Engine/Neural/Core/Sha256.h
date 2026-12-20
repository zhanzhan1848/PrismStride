#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace prism::neural {

std::string Sha256(std::span<const std::uint8_t> bytes);

} // namespace prism::neural
