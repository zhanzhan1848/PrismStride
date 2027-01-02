// Shared multi-axis relocation search. The caller provides sampleBestSDF
// and the initial signed distance at probePos.
vec3 ddgiSearchProbeEscape(vec3 probePos, float skin, float stepLen, float maxPush,
                           int maxSteps, inout float bestD) {
    vec3 best = probePos;
    vec3 dirs[14] = vec3[14](
        vec3( 1.0, 0.0, 0.0), vec3(-1.0, 0.0, 0.0),
        vec3( 0.0, 1.0, 0.0), vec3( 0.0,-1.0, 0.0),
        vec3( 0.0, 0.0, 1.0), vec3( 0.0, 0.0,-1.0),
        normalize(vec3( 1.0, 1.0, 1.0)), normalize(vec3(-1.0, 1.0, 1.0)),
        normalize(vec3( 1.0,-1.0, 1.0)), normalize(vec3(-1.0,-1.0, 1.0)),
        normalize(vec3( 1.0, 1.0,-1.0)), normalize(vec3(-1.0, 1.0,-1.0)),
        normalize(vec3( 1.0,-1.0,-1.0)), normalize(vec3(-1.0,-1.0,-1.0)));
    for (int round = 0; round < 3; ++round) {
        vec3 roundBest = best;
        float roundBestD = bestD;
        // Unit directions share a step length. Equal steps tie on clearance.
        int escapeStep = maxSteps;
        for (int k = 0; k < 14; ++k) {
            vec3 p = best;
            for (int st = 0; st < maxSteps && st <= escapeStep; ++st) {
                p += dirs[k] * stepLen;
                vec3 delta = p - probePos;
                if (dot(delta, delta) > maxPush * maxPush) break;
                float d = sampleBestSDF(p);
                // Ignore out-of-coverage sentinels. Until an escape, maximize d.
                bool nearerEscape = d > skin && st < escapeStep;
                if (d < 1.0e9 && (nearerEscape || d > roundBestD)) {
                    roundBestD = d;
                    roundBest = p;
                    if (d > skin) escapeStep = st;
                }
                if (d > skin) break;
            }
        }
        if (roundBestD <= bestD) break;
        best = roundBest;
        bestD = roundBestD;
        if (bestD > skin) break;
    }
    return best;
}
