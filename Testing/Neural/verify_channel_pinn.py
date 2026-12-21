"""Verify the exported PINN using independent SI points and the C++ CLI."""

import csv
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


H, L, MU, DP = 0.01, 0.1, 0.001, 0.1
G = DP / L
U_MAX = G * H**2 / (8 * MU)
Q = G * H**3 / (12 * MU)


def predict(executable, model, path, points, viscosity=MU):
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle)
        writer.writerow(("plane-channel-steady-v1", "H_m", "L_m", "mu_Pa_s",
                         "deltaP_Pa", "rho_kg_m3", "outletGauge_Pa"))
        writer.writerow((H, L, viscosity, DP, 1000, 0))
        writer.writerow(("x_m", "y_m"))
        writer.writerows(points)
    return subprocess.run([executable, "predict", model, path], text=True, capture_output=True,
                          check=False)


def zip_strict(left, right):
    left_list = list(left)
    right_list = list(right)
    if len(left_list) != len(right_list):
        raise ValueError(f"zip length mismatch: {len(left_list)} != {len(right_list)}")
    return zip(left_list, right_list)


def rows(result, inputs):
    if result.returncode:
        raise ValueError(result.stderr)
    reader = csv.DictReader(io.StringIO(result.stdout))
    if reader.fieldnames != ["x_m", "y_m", "u_m_s", "v_m_s", "p_Pa"]:
        raise ValueError("prediction field lost the declared units")
    result_rows = []
    for expected, row in zip_strict(inputs, reader):
        x, y, u, v, p = (float(row[name]) for name in reader.fieldnames)
        if (x, y) != expected or not all(map(math.isfinite, (u, v, p))):
            raise ValueError("non-finite or misidentified prediction")
        result_rows.append((u, v, p))
    return result_rows


def verify(executable, model, provenance, path):
    probe, expected = provenance["torch_probe_normalized"]
    points = [(x * L, y * H) for x, y in probe]
    actual = rows(predict(executable, model, path, points), points)
    parity = max(abs(scaled - expected_value)
                 for (u, v, p), ref in zip_strict(actual, expected)
                 for scaled, expected_value in zip((u / U_MAX, v / U_MAX, p / DP), ref))

    interior = [(L * (i + 0.41) / 257, H * (j + 0.73) / 129)
                for i in range(257) for j in range(129)]
    wall = [(L * (i + 0.37) / 257, y) for i in range(257) for y in (0.0, H)]
    sections = [(x, H * j / 128) for x in (0.0, L / 2, L) for j in range(129)]
    points = interior + wall + sections
    prediction = rows(predict(executable, model, path, points), points)
    truth_u = [G * y * (H - y) / (2 * MU) for _, y in interior]
    truth_p = [G * (L - x) for x, _ in interior]
    mid = prediction[:len(interior)]
    velocity_sq_error = [(u - ref_u)**2 + v**2 for (u, v, _), ref_u in zip(mid, truth_u)]
    pressure_sq_error = [(p - ref_p)**2 for (_, _, p), ref_p in zip(mid, truth_p)]
    velocity = math.sqrt(math.fsum(velocity_sq_error) / math.fsum(u * u for u in truth_u))
    pressure = math.sqrt(math.fsum(pressure_sq_error) / math.fsum(p * p for p in truth_p))
    wall_speed = max(math.hypot(u, v) for u, v, _ in prediction[len(interior):][:len(wall)])
    transverse = max(abs(v) for _, v, _ in prediction)
    section_values = prediction[-len(sections):]
    simpson = [1] + [4 if index % 2 else 2 for index in range(1, 128)] + [1]
    flow_rates = [math.fsum(w * u for w, (u, _, _) in
                            zip_strict(simpson, section_values[i:i + 129])) * H / (3 * 128)
                  for i in range(0, len(sections), 129)]
    relative_flow = [abs(q - Q) / Q for q in flow_rates]
    balance = abs(flow_rates[0] - flow_rates[-1]) / Q
    report = {
        "interior_samples": len(interior),
        "wall_samples": len(wall),
        "torch_to_cpu_max_abs": parity,
        "velocity_relative_l2": velocity,
        "pressure_relative_l2": pressure,
        "section_flows_m2_s": flow_rates,
        "section_flow_relative_errors": relative_flow,
        "inlet_outlet_flow_relative_error": balance,
        "wall_speed_m_s": wall_speed,
        "transverse_speed_m_s": transverse,
        "worst_velocity_point_m": interior[max(range(len(mid)), key=velocity_sq_error.__getitem__)],
        "worst_pressure_point_m": interior[max(range(len(mid)), key=pressure_sq_error.__getitem__)],
    }
    print(json.dumps(report, indent=2))
    domain_results = [
        predict(executable, model, path, [(L / 2, H / 2)], viscosity=2 * MU),
        predict(executable, model, path, [(L / 2, 1.1 * H)]),
    ]
    if any(r.returncode != 1 or r.stdout or not r.stderr for r in domain_results):
        raise ValueError("domain rejection must explain the mismatch and emit no field")
    if not (parity <= 5e-6 and velocity <= 0.01 and pressure <= 0.01
            and max(relative_flow) <= 0.01 and balance <= 0.01
            and wall_speed <= 0.005 * U_MAX and transverse <= 0.005 * U_MAX):
        raise ValueError("PINN fails one or more physical or export acceptance thresholds")


def main(executable, model_path, provenance_path):
    model = Path(model_path)
    provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    if hashlib.sha256(model.read_bytes()).hexdigest() != provenance["sha256"]:
        raise ValueError("model and training provenance hashes differ")
    with tempfile.TemporaryDirectory(prefix="primal-channel-pinn-") as tmp:
        verify(executable, model, provenance, Path(tmp) / "points.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
