#include "PlaneChannel.h"
#include "Backends/CPU/Backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>

namespace prism::neural::channel {
namespace {

bool ReadLine(std::istream& stream, std::string& line) {
    if (!std::getline(stream, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

template<std::size_t N>
bool ReadNumbers(std::istream& stream, std::array<double, N>& result) {
    std::string line;
    if (!ReadLine(stream, line)) return false;
    std::istringstream values(line);
    values.imbue(std::locale::classic());
    for (std::size_t i = 0; i < N; ++i) {
        if (i > 0 && values.get() != ',') return false;
        if (!(values >> result[i]) || !std::isfinite(result[i])) return false;
        values >> std::ws;
    }
    return values.eof();
}

bool Contains(const Point& point) {
    return 0 <= point.x && point.x <= kChannel.length && 0 <= point.y && point.y <= kChannel.height;
}

Status ReadCase(std::istream& stream, Case& result) {
    std::string header;
    std::array<double, 6> p{};
    if (!ReadLine(stream, header) ||
        header != "plane-channel-steady-v1,H_m,L_m,mu_Pa_s,deltaP_Pa,rho_kg_m3,outletGauge_Pa" ||
        !ReadNumbers(stream, p)) {
        return {Error::SchemaMismatch, "expected plane-channel-steady-v1 case in SI units"};
    }
    result = {p[0], p[1], p[2], p[3], p[4], p[5]};
    if (result != kChannel) {
        return {Error::OutOfRange, "parameters do not match the fixed channel case"};
    }
    return {};
}

} // namespace

ModelSignature Signature() {
    return {{"xy", "channel.xy.normalized.v1", 2},
            {"uvp", "channel.velocity-pressure.normalized.v1", 3}};
}

Status MakeFeatures(const Case& physicalCase, std::span<const Point> points,
                    std::vector<float>& out) {
    if (physicalCase != kChannel || points.empty() || points.size() > kMaxBatchRows) {
        return {Error::OutOfRange, "expected the fixed SI channel case and 1–4096 points"};
    }
    if (!std::all_of(points.begin(), points.end(), Contains)) {
        return {Error::OutOfRange, "point is outside the channel in SI coordinates"};
    }
    out.resize(2 * points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        out[2 * i] = static_cast<float>(points[i].x / kChannel.length);
        out[2 * i + 1] = static_cast<float>(points[i].y / kChannel.height);
    }
    return {};
}

Status CheckReferenceField(std::istream& field, ReferenceMetrics& out) {
    constexpr int intervals = 64;
    constexpr double coordinateTolerance = 1e-10; // absolute metres
    std::string header;
    Case requested{};
    if (const auto status = ReadCase(field, requested); !status) return status;
    if (!ReadLine(field, header) || header != "x_m,y_m,u_m_s,v_m_s,p_Pa") {
        return {Error::SchemaMismatch, "expected x/y in metres, velocity in m/s and pressure in Pa"};
    }

    ReferenceMetrics metrics;
    for (const double section : {0.0, 0.5, 1.0}) {
        double integral = 0;
        for (int row = 0; row <= intervals; ++row) {
            std::array<double, 5> values{};
            if (!ReadNumbers(field, values)) {
                return {Error::SchemaMismatch, "incomplete or malformed channel section"};
            }
            const auto [x, y, u, v, p] = values;
            const double eta = static_cast<double>(row) / intervals;
            if (std::abs(x - section * kChannel.length) > coordinateTolerance ||
                std::abs(y - eta * kChannel.height) > coordinateTolerance) {
                return {Error::OutOfRange, "channel sample position or axis order is incorrect"};
            }
            const double expectedU = 4 * kCenterSpeed * eta * (1 - eta);
            const double expectedP = kChannel.pressureDrop * (1 - section) + kChannel.outletPressure;
            metrics.maxVelocityError = std::max(metrics.maxVelocityError, std::hypot(u - expectedU, v));
            metrics.maxPressureError = std::max(metrics.maxPressureError, std::abs(p - expectedP));
            integral += (row == 0 || row == intervals ? 0.5 : 1.) * u;
            ++metrics.samples;
        }
        const double q = integral * kChannel.height / intervals;
        metrics.maxFlowRelativeError =
            std::max(metrics.maxFlowRelativeError, std::abs(q / kFlowPerWidth - 1));
    }
    field >> std::ws;
    if (field.peek() != std::char_traits<char>::eof()) {
        return {Error::SchemaMismatch, "unexpected extra rows at end of channel field"};
    }
    out = metrics;
    // Point values are analytic fixtures. The flow includes quadrature error.
    if (metrics.maxVelocityError > 1e-6 * kCenterSpeed ||
        metrics.maxPressureError > 1e-6 * kChannel.pressureDrop ||
        metrics.maxFlowRelativeError > 0.001) {
        return {Error::OutOfRange, "reference profile, gauge pressure or section flow is out of tolerance"};
    }
    return {};
}

Status PredictField(std::istream& input, std::span<const u8> bytes, std::ostream& output) {
    Case requested{};
    if (const auto status = ReadCase(input, requested); !status) return status;
    std::string header;
    if (!ReadLine(input, header) || header != "x_m,y_m") {
        return {Error::SchemaMismatch, "expected x and y coordinates in metres"};
    }
    std::vector<Point> points;
    while (input >> std::ws && input.peek() != std::char_traits<char>::eof()) {
        std::array<double, 2> values{};
        if (!ReadNumbers(input, values)) return {Error::SchemaMismatch, "invalid point row"};
        const Point point{values[0], values[1]};
        if (!Contains(point)) return {Error::OutOfRange, "point is outside the channel in SI coordinates"};
        points.push_back(point);
    }
    if (points.empty()) return {Error::SchemaMismatch, "no channel points"};

    std::shared_ptr<const DenseModel> model;
    const auto signature = Signature();
    if (const auto status = DenseModel::Load(bytes, {"plane-channel", "fixed-case", 1}, signature, model);
        !status) return status;
    Session session("plane-channel");
    if (const auto status = session.Prepare(model, kCpuDenseBackend); !status) return status;
    std::vector<float> features;
    std::vector<float> results(points.size() * signature.output.width);
    for (std::size_t start = 0; start < points.size(); start += signature.maxBatch) {
        const auto batch = std::span(points).subspan(start,
            std::min(signature.maxBatch, points.size() - start));
        if (const auto status = MakeFeatures(requested, batch, features); !status) return status;
        const auto in = signature.input;
        const auto out = signature.output;
        if (const auto status = session.Run(
                {features, in.name, in.schema, batch.size(), in.width, in.width * sizeof(float)},
                {std::span(results).subspan(start * out.width), out.name, out.schema, batch.size(),
                 out.width, out.width * sizeof(float)}); !status) return status;
    }

    output.imbue(std::locale::classic());
    output << "x_m,y_m,u_m_s,v_m_s,p_Pa\n" << std::setprecision(17);
    for (std::size_t i = 0; i < points.size(); ++i) {
        output << points[i].x << ',' << points[i].y << ','
               << results[3 * i] * kCenterSpeed << ',' << results[3 * i + 1] * kCenterSpeed << ','
               << results[3 * i + 2] * kChannel.pressureDrop + kChannel.outletPressure << '\n';
    }
    if (!output) return {Error::BackendFailure, "unable to write prediction field"};
    return {};
}

} // namespace prism::neural::channel
