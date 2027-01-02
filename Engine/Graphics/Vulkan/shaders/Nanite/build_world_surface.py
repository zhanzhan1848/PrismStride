"""Compile a Vulkan material-emission GBuffer fragment from its host's base shader."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def surface_fragment(source):
    insertions = {
        "@location(3) velocity: vec2<f32>,": "@location(4) emission: vec4<f32>,",
        "let scaled_uv = fract(in.uv * mat.uv_scale);": """
    let record = surface_record(in.material_id);
    if (!surface_covered(record, scaled_uv)) { discard; }
    out.emission = vec4<f32>(surface_emission(record, scaled_uv, dot(in.normal, geomN) >= 0.0), 1.0);"""
    }
    for anchor, addition in insertions.items():
        if source.count(anchor) != 1:
            raise ValueError(f"Expected exactly one shader insertion point {anchor!r}")
        source = source.replace(anchor, anchor + "\n    " + addition)
    return source + "\n" + (ROOT / "WorldSurfaceMaterial.wgsl").read_text(encoding="utf-8")


def ordered_shadow(source):
    """Use the main view's 24-bit cluster ID and 8-bit segment number."""
    changes = {
        "@builtin(vertex_index) vertex_id: u32,": "@builtin(vertex_index) segment_vertex: u32,",
        "let triangle_index = vertex_id / 3u;": """let encoded = visible_clusters[instance_id * 2u + 1u];
    let vertex_id = segment_vertex + (encoded >> 24u) * 63u;
    let triangle_index = vertex_id / 3u;""",
        "let meshlet_idx = visible_clusters[instance_id * 2u + 1u];":
            "let meshlet_idx = encoded & 0x00ffffffu;",
    }
    for anchor, replacement in changes.items():
        if source.count(anchor) != 1:
            raise ValueError(f"Unexpected shadow vertex insertion point {anchor!r}")
        source = source.replace(anchor, replacement)
    return source


def masked_shadow(source):
    vs_interface="@builtin(position) position: vec4<f32>,"
    vertex="    out.position = clip;"
    if source.count(vs_interface)!=1 or source.count(vertex)!=1:
        raise ValueError("Unexpected Nanite shadow vertex layout")
    source=source.replace(vs_interface,vs_interface+"""
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) material_id: u32,""")
    source=source.replace(vertex,vertex+"""
    let offset=global_vertex_idx*6u+4u;
    out.uv=vec2<f32>(bitcast<f32>(elements[offset]),1.0-bitcast<f32>(elements[offset+1u]));
    out.material_id=select(inst.meta0.y, 0u, inst.meta0.y == 0xFFFFFFFFu);""")
    return source+"""
@group(0) @binding(8) var<storage, read> elements: array<u32>;
@group(0) @binding(9) var<storage, read> material_data: array<u32>;
@fragment
fn shadow_mask_fs(in: VSOut) {
    let id=in.material_id;
    let record=surface_record(id);
    if (record!=0u) {
        let scale=vec2<f32>(bitcast<f32>(material_data[id*12u+9u]),bitcast<f32>(material_data[id*12u+10u]));
        if (!surface_covered(record,in.uv*scale)) {discard;}
    }
}
"""+(ROOT/"WorldSurfaceMaterial.wgsl").read_text(encoding="utf-8")


def build_masked_visibility(destination, glslang="glslangValidator"):
    for stage, entry in (("vert", "visibility_mask_vertex_shader"), ("frag", "visibility_mask_fragment_shader")):
        subprocess.run([glslang, "--quiet", "-V", "--source-entrypoint", "main", "-e", entry,
                        "-DPRIMAL_SURFACE_MATERIAL=1", ROOT / f"VisibilityBuffer.{stage}",
                        "-o", destination / f"VisibilityBufferMasked.{stage}.spv"], check=True)


if __name__ == "__main__":
    build_masked_visibility(ROOT)
    with tempfile.TemporaryDirectory() as directory:
        variant = Path(directory) / "draw.wgsl"
        draw_source = (ROOT / "GPUDrivenDraw.wgsl").read_text(encoding="utf-8")
        variant.write_text(surface_fragment(draw_source), encoding="utf-8")
        out = ROOT / "GPUDrivenDrawSurface.spv"
        subprocess.run(["naga", str(variant), str(out)], check=True)
        subprocess.run(["spirv-val", str(out)], check=True)
        shadow_source = (ROOT / "../../../Dawn/shaders/Nanite/ShadowDepth.wgsl").read_text(encoding="utf-8")
        ordered = ordered_shadow(shadow_source)
        for name, source in (("ShadowDepthMasked", masked_shadow(shadow_source)),
                             ("ShadowDepthOrdered63", ordered),
                             ("ShadowDepthMaskedOrdered63", masked_shadow(ordered))):
            variant.write_text(source, encoding="utf-8")
            out = ROOT / (name + ".spv")
            subprocess.run(["naga", str(variant), str(out)], check=True)
            subprocess.run(["spirv-val", str(out)], check=True)
