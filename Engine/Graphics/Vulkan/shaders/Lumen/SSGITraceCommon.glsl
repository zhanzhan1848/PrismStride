layout(set = 0, binding = 5, std140) uniform GlobalShaderData {
    mat4 View;
    mat4 Projection;
    mat4 InvProjection;
    mat4 ViewProjection;
    mat4 PreviousViewProjection;
    mat4 InvViewProjection;
    vec4 CameraPositionAndViewWidth;
    vec4 CameraDirectionAndViewHeight;
    uint NumDirectionalLights;
    float DeltaTime;
    float FrameCount;
    uint _padding;
} gd;

layout(set = 0, binding = 6, std140) uniform SSGIParams {
    uint  ray_count;
    float radius;
    float thickness;
    uint  frame_index;
    uint  output_width;
    uint  output_height;
    float near_plane;
    float far_plane;
    uint  hzb_mip_levels;
    float max_trace_distance;
} traceParams;

// --- Constants ---
const float PI_VAL = 3.14159265358979;
const uint  MAX_STEPS    = 64;
#ifdef PRIMAL_SURFACE_TRANSPORT
const float MAX_RADIANCE = 6.0;
#else
const float MAX_RADIANCE = 2.0;
#endif

// --- Helpers ---
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

// Match the magnitude of screenToView(...).z for perspective and orthographic views.
// Solve ndc = clip.z / clip.w for view.z. The active projection can
// include a constant in clip.w, so near/far alone do not determine depth.
float viewDepth(float ndc) {
    return abs((ndc * gd.Projection[3].w - gd.Projection[3].z) /
               (gd.Projection[2].z - ndc * gd.Projection[2].w));
}

vec3 viewToScreen(vec3 viewPos) {
    vec4 clipPos = gd.Projection * vec4(viewPos, 1.0);
    vec3 ndc = clipPos.xyz / clipPos.w;
    // Vulkan: NDC Y up, texture Y down → flip
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    return vec3(uv, ndc.z);
}

vec3 screenToView(vec2 uv, float ndcDepth) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - 2.0 * uv.y);
    vec4 clipPos = vec4(ndc, ndcDepth, 1.0);
    vec4 viewPos = gd.InvProjection * clipPos;
    return viewPos.xyz / viewPos.w;
}

vec3 cosineHemisphereSample(vec3 N, vec2 seed, int sampleIndex, uint frameIndex, uint rayCount) {
    // Deterministic stratified sampling — NO frameIndex rotation.
    // The old frame-varying rotation (golden ratio per frame) produced
    // different ray sets each frame → temporal noise → moving stripe
    // artifacts. With fixed per-pixel rays, the spatial pattern is stable;
    // temporal accumulation converges smoothly without flicker.
#ifdef PRIMAL_SURFACE_TRANSPORT
    // Vary azimuth across neighbouring receivers, never across frames.
    vec2 pixel = vec2(gl_GlobalInvocationID.xy);
    float rotation = fract(52.982 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
    float xi1 = fract((float(sampleIndex) + 0.5 + rotation) / float(rayCount));
#else
    float xi1 = fract((float(sampleIndex) + 0.5) / float(rayCount));
#endif
    float xi2 = fract(hash(seed + vec2(float(sampleIndex) * 0.13, float(sampleIndex) * 0.91)));
    float phi = 2.0 * PI_VAL * xi1;
    float cosTheta = sqrt(max(xi2, 0.001));
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
    vec3 localDir = vec3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
    vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, N));
    vec3 bitangent = cross(N, tangent);
    vec3 result = tangent * localDir.x + bitangent * localDir.y + N * localDir.z;
    if (dot(result, N) < 0.0) result = -result;
    return normalize(result);
}

// HZB hierarchical ray march
bool traceRayHZB(vec2 origin_uv, vec3 ray_origin_view, vec3 ray_dir_view,
                out vec2 hit_uv, out float hit_depth) {
    float baseStep = traceParams.max_trace_distance / float(MAX_STEPS);
    float t = 0.0;
    // The march starts on level one. A tiny viewport may only have level zero.
    if (traceParams.hzb_mip_levels < 2u) return false;
    uint mip = 1;
    ivec2 levelZero = textureSize(hzb_texture, 0);
#ifdef PRIMAL_SURFACE_TRANSPORT
    // Only a real advance in front of the surface can bracket a crossing.
    float previousGap = 0.0;
    ivec2 normalSize = textureSize(gbuffer_normal, 0);
    ivec2 receiver = clamp(ivec2(origin_uv * vec2(normalSize)), ivec2(0), normalSize - 1);
#endif

    for (uint step = 0u; step < MAX_STEPS; ++step) {
        float mipScale = float(1u << mip);
        t += baseStep * mipScale;
        if (t > traceParams.max_trace_distance) break;

        vec3 ray_pos = ray_origin_view + ray_dir_view * t;
#ifdef PRIMAL_SURFACE_TRANSPORT
        if (!(ray_pos.z <= -viewDepth(0.0))) break;
#endif
        vec3 screen = viewToScreen(ray_pos);
        vec2 sample_uv = screen.xy;

#ifdef PRIMAL_SURFACE_TRANSPORT
        if (!(all(greaterThanEqual(sample_uv, vec2(0))) && all(lessThan(sample_uv, vec2(1))))) break;
#else
        if (sample_uv.x < 0.0 || sample_uv.x > 1.0 ||
            sample_uv.y < 0.0 || sample_uv.y > 1.0) break;
        if (ray_pos.z > -viewDepth(0.0)) continue;
#endif

        // Sample HZB at current mip
        ivec2 mipSize = max(levelZero >> int(mip), ivec2(1));

        vec2 mipCoordF = sample_uv * vec2(mipSize);
        ivec2 mipCoord = clamp(ivec2(mipCoordF), ivec2(0), mipSize - ivec2(1));

        float sceneDepthNDC = texelFetch(hzb_texture, mipCoord, int(mip)).r;
        float sceneDepthLinear = viewDepth(sceneDepthNDC);
        float rayDepthLinear = -ray_pos.z;

        if (rayDepthLinear > sceneDepthLinear) {
            if (mip == 0u) {
#ifdef PRIMAL_SURFACE_TRANSPORT
                float gap = rayDepthLinear - sceneDepthLinear;
                float nearGap = previousGap;
                previousGap = 0.0;
                if (!(sceneDepthNDC >= 0.0 && sceneDepthNDC < 1.0)) continue;
                float candidateT = t;
                vec2 candidateUV = sample_uv;
                if (gap > traceParams.thickness) {
                    // One secant step for a bracketed overshoot. Re-test the
                    // actual full-resolution surface to reject discontinuities.
                    if (!(nearGap < 0.0)) continue;
                    candidateT = t - baseStep * (gap / (gap - nearGap));
                    vec3 p = ray_origin_view + candidateT * ray_dir_view;
                    if (!(candidateT > 0.0 && p.z <= -viewDepth(0.0))) continue;
                    candidateUV = viewToScreen(p).xy;
                    if (!(all(greaterThanEqual(candidateUV, vec2(0))) &&
                          all(lessThan(candidateUV, vec2(1))))) continue;
                    ivec2 pixel = min(ivec2(candidateUV * vec2(levelZero)), levelZero - 1);
                    float z = texelFetch(hzb_texture, pixel, 0).r;
                    if (!(z >= 0.0 && z < 1.0 &&
                          abs(-p.z - viewDepth(z)) <= traceParams.thickness * 0.5)) continue;
                }
                // The visible side of a donor cannot light its back. Do not
                // continue through an accepted but back-facing surface.
                ivec2 donor = min(ivec2(candidateUV * vec2(normalSize)), normalSize - 1);
                if (all(equal(donor, receiver))) return false;
                vec3 n = texelFetch(gbuffer_normal, donor, 0).xyz * 2.0 - 1.0;
                if (!(dot(mat3(gd.View) * n, -ray_dir_view) > 0.0)) return false;
                hit_uv = candidateUV;
                hit_depth = candidateT;
                return true;
#else
                if (rayDepthLinear <= sceneDepthLinear + traceParams.thickness) {
                    hit_uv = sample_uv;
                    hit_depth = sceneDepthLinear;
                    return true;
                }
#endif
            } else {
                t -= baseStep * mipScale;
                mip--;
            }
        } else {
#ifdef PRIMAL_SURFACE_TRANSPORT
            previousGap = sceneDepthNDC < 1.0 ? rayDepthLinear - sceneDepthLinear : 0.0;
#endif
            mip = min(mip + 1u, traceParams.hzb_mip_levels - 1u);
        }
    }
    return false;
}

// Reuse exactly the same donor, validity and energy rules when a receiver
// cannot be represented by the half-resolution lattice.
vec4 traceReceiver(uvec2 full_res_pos) {
    ivec2 fullSize = textureSize(gbuffer_depth, 0);
    if (int(full_res_pos.x) >= fullSize.x || int(full_res_pos.y) >= fullSize.y) {
        return vec4(0.0);
    }

    // Read GBuffer normal (full-res). GBuffer stores WORLD-space normals
    // (see GBuffer.vert: normalMatrix = mat3(model)). Transform to view space
    // so the hemisphere sampling and ray march operate in a consistent frame.
    vec4 normal_enc = texelFetch(gbuffer_normal, ivec2(full_res_pos), 0);
    vec3 world_normal = normalize(normal_enc.xyz * 2.0 - 1.0);
    vec3 surface_normal = normalize(mat3(gd.View) * world_normal);

    // Read depth (full-res)
    float depth_ndc = texelFetch(gbuffer_depth, ivec2(full_res_pos), 0).r;
    float linear_depth = viewDepth(depth_ndc);

    if (linear_depth < viewDepth(0.0) || depth_ndc >= 1.0) {
        return vec4(0.0);
    }

    // Reconstruct view-space position
    vec2 pixel_uv = (vec2(full_res_pos) + 0.5) / vec2(fullSize);
    vec3 view_pos = screenToView(pixel_uv, depth_ndc);
    view_pos.z = -abs(view_pos.z); // Right-handed view space (negative Z forward)

    vec3 view_normal = surface_normal;

    // Ray casting
    vec3 total_irradiance = vec3(0.0);
    float total_hit_dist = 0.0;
    uint hit_count = 0u;

    vec2 base_seed = vec2(float(full_res_pos.x) * 0.001,
                           float(full_res_pos.y) * 0.0017);

    uint rayCount = max(traceParams.ray_count, 1u);


    for (uint ray_idx = 0u; ray_idx < rayCount; ++ray_idx) {
        vec3 ray_dir = cosineHemisphereSample(view_normal, base_seed, int(ray_idx),
                                               traceParams.frame_index, rayCount);
        vec3 ray_origin = view_pos + view_normal * 0.05;

        vec2 hit_uv = vec2(0.0);
        float hit_depth_val = 0.0;

        if (traceRayHZB(pixel_uv, ray_origin, ray_dir, hit_uv, hit_depth_val)) {
            if (hit_uv.x >= 0.0 && hit_uv.x <= 1.0 && hit_uv.y >= 0.0 && hit_uv.y <= 1.0) {
                ivec2 colorSize = textureSize(prev_frame_color, 0);
                vec2 colorCoord = hit_uv * vec2(colorSize);
                ivec2 ci0 = clamp(ivec2(floor(colorCoord)), ivec2(0), colorSize - ivec2(1));
#ifdef PRIMAL_SURFACE_TRANSPORT
                // The level-zero depth test only qualified this pixel. Its
                // neighbours may belong to a different surface or the sky.
                vec3 hit_color = texelFetch(prev_frame_color, ci0, 0).rgb;
#else
                ivec2 ci1 = clamp(ci0 + ivec2(1), ivec2(0), colorSize - ivec2(1));
                vec2 f = fract(colorCoord);

                vec3 c00 = texelFetch(prev_frame_color, ci0, 0).rgb;
                vec3 c10 = texelFetch(prev_frame_color, ivec2(ci1.x, ci0.y), 0).rgb;
                vec3 c01 = texelFetch(prev_frame_color, ivec2(ci0.x, ci1.y), 0).rgb;
                vec3 c11 = texelFetch(prev_frame_color, ci1, 0).rgb;
                vec3 hit_color = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
#endif

#ifdef PRIMAL_SURFACE_TRANSPORT
                // Bound bright hits once in luminance. Per-channel clipping
                // desaturates a lit source and the old penalty inverted it.
                hit_color = max(hit_color, vec3(0.0));
                float hitLum = dot(hit_color, vec3(0.2126, 0.7152, 0.0722));
                vec3 clamped = hit_color * (MAX_RADIANCE / max(MAX_RADIANCE, hitLum));
#else
                vec3 clamped = min(hit_color, vec3(MAX_RADIANCE));
                float hitLum = dot(clamped, vec3(0.2126, 0.7152, 0.0722));
                float brightPenalty = 1.0 / (1.0 + max(hitLum - 1.0, 0.0) * 2.0);
                clamped *= brightPenalty;
#endif

                float distAttenuation = 1.0 - smoothstep(traceParams.max_trace_distance * 0.7,
                                                         traceParams.max_trace_distance,
                                                         hit_depth_val);
                vec2 edgeDist = min(hit_uv, 1.0 - hit_uv);
                float edgeFade = smoothstep(0.0, 0.15, min(edgeDist.x, edgeDist.y));

                total_irradiance += clamped * PI_VAL * distAttenuation * edgeFade;
                total_hit_dist += hit_depth_val;
                hit_count++;
            }
        } else {
            total_hit_dist += traceParams.max_trace_distance;
        }
    }

    float avg_hit_dist = total_hit_dist / float(rayCount);
    vec3 output_irradiance = total_irradiance / float(rayCount);

    return vec4(output_irradiance, avg_hit_dist);
}
