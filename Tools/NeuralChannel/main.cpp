#include "PlaneChannel.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace {

int Predict(const char* modelPath, const char* inputPath) {
    std::ifstream model(std::filesystem::path(modelPath), std::ios::binary);
    std::ifstream input{std::filesystem::path(inputPath)};
    if (!model || !input) {
        std::cerr << "Cannot open model or channel points\n";
        return 2;
    }
    const std::vector<prism::neural::u8> bytes{
        std::istreambuf_iterator<char>(model), std::istreambuf_iterator<char>()};
    const auto status = prism::neural::channel::PredictField(input, bytes, std::cout);
    if (!status) {
        std::cerr << status.reason << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::string_view(argv[1]) == "predict") {
        return Predict(argv[2], argv[3]);
    }
    if (argc != 3 || std::string_view(argv[1]) != "check-field") {
        std::cerr << "Usage: neural-channel check-field <reference.csv>\n"
                     "       neural-channel predict <model.pnn> <points.csv>\n";
        return 2;
    }
    std::ifstream field{std::filesystem::path(argv[2])};
    if (!field) {
        std::cerr << "Cannot open reference field\n";
        return 2;
    }
    prism::neural::channel::ReferenceMetrics metrics;
    const auto status = prism::neural::channel::CheckReferenceField(field, metrics);
    if (!status) {
        std::cerr << status.reason << '\n';
        return 1;
    }
    std::cout << "samples=" << metrics.samples
              << " velocity_max_m_s=" << metrics.maxVelocityError
              << " pressure_max_Pa=" << metrics.maxPressureError
              << " flow_relative_error=" << metrics.maxFlowRelativeError << '\n';
    return 0;
}
