struct _8
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    uint4 _m2;
    uint4 _m3;
    float _m4;
    float _m5;
    float _m6;
    uint _m7;
    float _m8;
    uint _m9;
    uint _m10;
    uint _m11;
};

struct _9
{
    uint4 _m0;
    float4 _m1;
    float4 _m2;
    float4 _m3;
};

struct _10
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

struct _11
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

struct _13
{
    row_major float4x4 _m0;
    row_major float4x4 _m1;
    row_major float4x4 _m2;
    float4 _m3;
    float _m4;
    float _m5;
    uint _m6;
    uint _m7;
    uint _m8;
    uint _m9;
    float _m10;
    float _m11;
    uint _m12;
    uint _m13;
    uint _m14;
    uint _m15;
    uint _m16;
    uint _m17;
    uint _m18;
    float _m19;
    uint _m20;
    uint _m21;
    uint _m22;
    uint _m23;
    float _m24;
    float _m25;
    uint2 _m26;
};

struct _14
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
    uint _m4;
    float _m5;
    float _m6;
    float _m7;
    float _m8;
    uint _m9;
    uint _m10;
    uint _m11;
};

struct _25
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

static const float4 _119[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };
static const _25 _265 = { 0u, 0u, 0u, 0u };
static const _25 _923 = { 0u, 0u, 0u, 0u };
static const _25 _1017 = { 0u, 0u, 0u, 0u };
static const _25 _1019 = { 0u, 0u, 0u, 0u };
static const _25 _1024 = { 0u, 0u, 0u, 0u };
static const _25 _1123 = { 0u, 0u, 0u, 0u };
static const _25 _1173 = { 0u, 0u, 0u, 0u };
static const _25 _1177 = { 0u, 0u, 0u, 0u };
static const uint _2963[5] = { 24u, 48u, 96u, 192u, 384u };

ByteAddressBuffer _39 : register(t0, space0);
RWByteAddressBuffer _42 : register(u1, space0);
cbuffer _46_45 : register(b2, space0)
{
    _13 _45_m0 : packoffset(c0);
};

ByteAddressBuffer _48 : register(t3, space0);
RWByteAddressBuffer _51 : register(u4, space0);
RWByteAddressBuffer _54 : register(u5, space0);
RWByteAddressBuffer _57 : register(u6, space0);
RWByteAddressBuffer _60 : register(u7, space0);
RWByteAddressBuffer _65 : register(u9, space0);
ByteAddressBuffer _68 : register(t11, space0);
Texture2D<float4> _63 : register(t8, space0);

static uint3 gl_WorkGroupID;
static uint gl_LocalInvocationIndex;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint gl_LocalInvocationIndex : SV_GroupIndex;
};

uint _471(uint _472, uint _473)
{
    bool _475 = _473 == 0u;
    uint _476 = _475 ? 1u : _473;
    uint _477 = _472 / _476;
    return _477;
}

uint _882(uint _881)
{
    bool _885 = false;
    uint _888 = _881 * 12u;
    uint _889 = _888 + 1u;
    uint _891 = _51.Load(_889 * 4 + 0);
    uint _893 = _45_m0._m18;
    uint _895 = _45_m0._m18;
    bool _896 = _895 != 0u;
    uint _897 = _896 ? _893 : 4294967295u;
    uint _899 = _51.Load(_888 * 4 + 0);
    bool _900 = _899 != 0u;
    if (_900)
    {
        bool _904 = _891 < _897;
        _885 = _904;
    }
    else
    {
        _885 = false;
    }
    uint _906 = _885 ? _891 : 4294967295u;
    return _906;
}

void _74(uint _72, uint _73)
{
    uint _3189;
    _54.InterlockedExchange(_72 * 4 + 0, _73, _3189);
}

uint _875(uint _874)
{
    uint _878 = _874 * 12u;
    uint _879 = _878 + 9u;
    return _879;
}

void comp_main()
{
    uint _2164 = 0u;
    uint _2155 = 0u;
    uint _2149 = 0u;
    uint _2143 = 0u;
    uint _2136 = 0u;
    uint _2126 = 0u;
    bool _2120 = false;
    uint _2115 = 0u;
    uint _2110 = 0u;
    uint _2106 = 0u;
    uint _2103 = 0u;
    uint _2162 = 0u;
    uint _2151 = 0u;
    uint _2141 = 0u;
    uint _2137 = 0u;
    uint _2134 = 0u;
    uint _2128 = 0u;
    uint _2122 = 0u;
    uint _2116 = 0u;
    uint _2111 = 0u;
    uint _2107 = 0u;
    uint _2104 = 0u;
    uint _2163 = 0u;
    uint _2159 = 0u;
    uint _2153 = 0u;
    uint _2147 = 0u;
    uint _2142 = 0u;
    uint _2138 = 0u;
    uint _2135 = 0u;
    uint _2130 = 0u;
    uint _2124 = 0u;
    uint _2105 = 0u;
    uint2 _2208 = uint2(4294967295u, 4294967295u);
    uint2 _2297 = uint2(4294967295u, 4294967295u);
    uint2 _2318 = uint2(4294967295u, 4294967295u);
    uint2 _2358 = uint2(4294967295u, 4294967295u);
    uint2 _2385 = uint2(4294967295u, 4294967295u);
    uint2 _2445 = uint2(4294967295u, 4294967295u);
    uint2 _2561 = uint2(4294967295u, 4294967295u);
    uint2 _2641 = uint2(4294967295u, 4294967295u);
    uint2 _2663 = uint2(4294967295u, 4294967295u);
    uint2 _2730 = uint2(4294967295u, 4294967295u);
    uint2 _2835 = uint2(4294967295u, 4294967295u);
    uint2 _2874 = uint2(4294967295u, 4294967295u);
    uint2 _2913 = uint2(4294967295u, 4294967295u);
    uint _2169;
    _65.InterlockedAdd(0, 0, _2169);
    uint _2171 = _45_m0._m14;
    uint _2172 = min(_2169, _2171);
    uint _2174 = _45_m0._m20;
    uint _2175 = _2174 & 8u;
    bool _2176 = _2175 != 0u;
    if (_2176)
    {
        uint _2180 = _45_m0._m14;
        uint _2181 = _2180 + 63u;
        uint _2182 = _471(_2181, 64u);
        uint _2183 = max(1u, _2182);
        uint _2184 = min(256u, _2183);
        uint _2185 = gl_WorkGroupID.x;
        bool _2186 = _2185 >= _2184;
        if (_2186)
        {
            return;
        }
        uint _2189 = _2172 + _2184;
        uint _2190 = _2189 - 1u;
        uint _2191 = _471(_2190, _2184);
        uint _2192 = _2185 * _2191;
        uint _2193 = _2192 + _2191;
        uint _2194 = min(_2193, _2172);
        uint _2195 = _2194 - _2192;
        bool _2196 = _2194 > _2192;
        uint _2197 = _2196 ? _2195 : 0u;
        uint _2198 = _2197 + 63u;
        uint _2199 = _471(_2198, 64u);
        uint _2200 = gl_LocalInvocationIndex * _2199;
        uint _2201 = _2192 + _2200;
        uint _2202 = _2201 + _2199;
        uint _2203 = min(_2202, _2194);
        uint _2108 = _2201;
        for (;;)
        {
            bool2 _2211 = bool2(uint2(0u, 0u).x == _2208.x, uint2(0u, 0u).y == _2208.y);
            bool _2212 = all(_2211);
            if (_2212)
            {
                break;
            }
            uint _2214 = _2208.y;
            bool _2215 = _2214 == 0u;
            uint _2216 = uint(_2215);
            uint2 _2217 = uint2(_2216, 1u);
            uint2 _2218 = _2208 - _2217;
            _2208 = _2218;
            bool _2220 = _2108 < _2203;
            if (!_2220)
            {
                break;
            }
            uint _2226 = _882(_2108);
            bool _2227 = _2226 != 4294967295u;
            if (_2227)
            {
                uint _2231 = _2108 * 12u;
                uint _2232 = _2231 + 10u;
                uint _2234 = _51.Load(_2232 * 4 + 0);
                uint _2235 = min(_2234, 4u);
                bool _2236 = _2235 == 0u;
                if (_2236)
                {
                    uint _2241 = _2103 + 1u;
                    _2103 = _2241;
                }
                else
                {
                    bool _2242 = _2235 == 1u;
                    if (_2242)
                    {
                        uint _2247 = _2104 + 1u;
                        _2104 = _2247;
                    }
                    else
                    {
                        bool _2248 = _2235 == 2u;
                        if (_2248)
                        {
                            uint _2253 = _2105 + 1u;
                            _2105 = _2253;
                        }
                        else
                        {
                            bool _2254 = _2235 == 3u;
                            if (_2254)
                            {
                                uint _2259 = _2106 + 1u;
                                _2106 = _2259;
                            }
                            else
                            {
                                uint _2261 = _2107 + 1u;
                                _2107 = _2261;
                            }
                        }
                    }
                }
            }
            uint _2263 = _2108 + 1u;
            _2108 = _2263;
            continue;
        }
        uint _2264 = _2185 * 320u;
        uint _2265 = 1296u + _2264;
        uint _2266 = gl_LocalInvocationIndex * 5u;
        uint _2267 = _2265 + _2266;
        uint _2268 = _2267 + 0u;
        _74(_2268, _2103);
        uint _2271 = _2267 + 1u;
        _74(_2271, _2104);
        uint _2274 = _2267 + 2u;
        _74(_2274, _2105);
        uint _2277 = _2267 + 3u;
        _74(_2277, _2106);
        uint _2280 = _2267 + 4u;
        _74(_2280, _2107);
        DeviceMemoryBarrierWithGroupSync();
        uint _2285;
        _54.InterlockedAdd(44, 0, _2285);
        bool _2286 = gl_LocalInvocationIndex == 0u;
        if (_2286)
        {
            bool _2289 = _2285 == 0u;
            if (_2289)
            {
                for (;;)
                {
                    bool2 _2300 = bool2(uint2(0u, 0u).x == _2297.x, uint2(0u, 0u).y == _2297.y);
                    bool _2301 = all(_2300);
                    if (_2301)
                    {
                        break;
                    }
                    uint _2303 = _2297.y;
                    bool _2304 = _2303 == 0u;
                    uint _2305 = uint(_2304);
                    uint2 _2306 = uint2(_2305, 1u);
                    uint2 _2307 = _2297 - _2306;
                    _2297 = _2307;
                    bool _2309 = _2110 < 5u;
                    if (!_2309)
                    {
                        break;
                    }
                    _2111 = 0u;
                    uint _2113 = 0u;
                    for (;;)
                    {
                        bool2 _2321 = bool2(uint2(0u, 0u).x == _2318.x, uint2(0u, 0u).y == _2318.y);
                        bool _2322 = all(_2321);
                        if (_2322)
                        {
                            break;
                        }
                        uint _2324 = _2318.y;
                        bool _2325 = _2324 == 0u;
                        uint _2326 = uint(_2325);
                        uint2 _2327 = uint2(_2326, 1u);
                        uint2 _2328 = _2318 - _2327;
                        _2318 = _2328;
                        bool _2330 = _2113 < 64u;
                        if (!_2330)
                        {
                            break;
                        }
                        uint _2337 = _2113 * 5u;
                        uint _2338 = _2265 + _2337;
                        uint _2340 = _2338 + _2110;
                        uint _2342;
                        _54.InterlockedAdd(_2340 * 4 + 0, 0, _2342);
                        uint _2343 = _2111 + _2342;
                        _2111 = _2343;
                        uint _2345 = _2113 + 1u;
                        _2113 = _2345;
                        continue;
                    }
                    uint _2346 = _2185 * 5u;
                    uint _2347 = 16u + _2346;
                    uint _2349 = _2347 + _2110;
                    _74(_2349, _2111);
                    uint _2353 = _2110 + 1u;
                    _2110 = _2353;
                    continue;
                }
            }
            else
            {
                for (;;)
                {
                    bool2 _2361 = bool2(uint2(0u, 0u).x == _2358.x, uint2(0u, 0u).y == _2358.y);
                    bool _2362 = all(_2361);
                    if (_2362)
                    {
                        break;
                    }
                    uint _2364 = _2358.y;
                    bool _2365 = _2364 == 0u;
                    uint _2366 = uint(_2365);
                    uint2 _2367 = uint2(_2366, 1u);
                    uint2 _2368 = _2358 - _2367;
                    _2358 = _2368;
                    bool _2370 = _2115 < 5u;
                    if (!_2370)
                    {
                        break;
                    }
                    uint _2375 = _2185 * 5u;
                    uint _2376 = 16u + _2375;
                    uint _2378 = _2376 + _2115;
                    uint _2380;
                    _54.InterlockedAdd(_2378 * 4 + 0, 0, _2380);
                    _2116 = _2380;
                    uint _2118 = 0u;
                    for (;;)
                    {
                        bool2 _2388 = bool2(uint2(0u, 0u).x == _2385.x, uint2(0u, 0u).y == _2385.y);
                        bool _2389 = all(_2388);
                        if (_2389)
                        {
                            break;
                        }
                        uint _2391 = _2385.y;
                        bool _2392 = _2391 == 0u;
                        uint _2393 = uint(_2392);
                        uint2 _2394 = uint2(_2393, 1u);
                        uint2 _2395 = _2385 - _2394;
                        _2385 = _2395;
                        bool _2397 = _2118 < 64u;
                        if (!_2397)
                        {
                            break;
                        }
                        uint _2403 = _2118 * 5u;
                        uint _2404 = _2265 + _2403;
                        uint _2406 = _2404 + _2115;
                        uint _2408;
                        _54.InterlockedAdd(_2406 * 4 + 0, 0, _2408);
                        _74(_2406, _2116);
                        uint _2412 = _2116 + _2408;
                        _2116 = _2412;
                        uint _2414 = _2118 + 1u;
                        _2118 = _2414;
                        continue;
                    }
                    uint _2416 = _2115 + 1u;
                    _2115 = _2416;
                    continue;
                }
            }
        }
        DeviceMemoryBarrierWithGroupSync();
        bool _2417 = _2285 == 0u;
        bool _2418 = !_2417;
        if (_2418)
        {
            bool _2422 = _2201 >= _2194;
            _2120 = _2422;
        }
        else
        {
            _2120 = true;
        }
        if (_2120)
        {
            return;
        }
        uint _2426 = _2267 + 0u;
        uint _2428;
        _54.InterlockedAdd(_2426 * 4 + 0, 0, _2428);
        _2122 = _2428;
        uint _2429 = _2267 + 1u;
        uint _2431;
        _54.InterlockedAdd(_2429 * 4 + 0, 0, _2431);
        _2124 = _2431;
        uint _2432 = _2267 + 2u;
        uint _2434;
        _54.InterlockedAdd(_2432 * 4 + 0, 0, _2434);
        _2126 = _2434;
        uint _2435 = _2267 + 3u;
        uint _2437;
        _54.InterlockedAdd(_2435 * 4 + 0, 0, _2437);
        _2128 = _2437;
        uint _2438 = _2267 + 4u;
        uint _2440;
        _54.InterlockedAdd(_2438 * 4 + 0, 0, _2440);
        _2130 = _2440;
        uint _2132 = _2201;
        for (;;)
        {
            bool2 _2448 = bool2(uint2(0u, 0u).x == _2445.x, uint2(0u, 0u).y == _2445.y);
            bool _2449 = all(_2448);
            if (_2449)
            {
                break;
            }
            uint _2451 = _2445.y;
            bool _2452 = _2451 == 0u;
            uint _2453 = uint(_2452);
            uint2 _2454 = uint2(_2453, 1u);
            uint2 _2455 = _2445 - _2454;
            _2445 = _2455;
            bool _2457 = _2132 < _2203;
            if (!_2457)
            {
                break;
            }
            uint _2463 = _882(_2132);
            bool _2464 = _2463 != 4294967295u;
            if (_2464)
            {
                uint _2468 = _2132 * 12u;
                uint _2469 = _2468 + 2u;
                uint _2471 = _51.Load(_2469 * 4 + 0);
                uint _2473 = _2132 * 12u;
                uint _2474 = _2473 + 10u;
                uint _2476 = _51.Load(_2474 * 4 + 0);
                uint _2477 = min(_2476, 4u);
                bool _2478 = _2477 == 0u;
                if (_2478)
                {
                    uint _2483 = _2122 * 2u;
                    uint _2484 = _2483 + 0u;
                    _57.Store(_2484 * 4 + 0, _2471);
                    uint _2487 = _2122 * 2u;
                    uint _2488 = _2487 + 1u;
                    _57.Store(_2488 * 4 + 0, _2463);
                    uint _2491 = _2122 + 1u;
                    _2122 = _2491;
                }
                else
                {
                    bool _2492 = _2477 == 1u;
                    if (_2492)
                    {
                        uint _2497 = _2124 * 2u;
                        uint _2498 = _2497 + 0u;
                        _57.Store(_2498 * 4 + 0, _2471);
                        uint _2501 = _2124 * 2u;
                        uint _2502 = _2501 + 1u;
                        _57.Store(_2502 * 4 + 0, _2463);
                        uint _2505 = _2124 + 1u;
                        _2124 = _2505;
                    }
                    else
                    {
                        bool _2506 = _2477 == 2u;
                        if (_2506)
                        {
                            uint _2511 = _2126 * 2u;
                            uint _2512 = _2511 + 0u;
                            _57.Store(_2512 * 4 + 0, _2471);
                            uint _2515 = _2126 * 2u;
                            uint _2516 = _2515 + 1u;
                            _57.Store(_2516 * 4 + 0, _2463);
                            uint _2519 = _2126 + 1u;
                            _2126 = _2519;
                        }
                        else
                        {
                            bool _2520 = _2477 == 3u;
                            if (_2520)
                            {
                                uint _2525 = _2128 * 2u;
                                uint _2526 = _2525 + 0u;
                                _57.Store(_2526 * 4 + 0, _2471);
                                uint _2529 = _2128 * 2u;
                                uint _2530 = _2529 + 1u;
                                _57.Store(_2530 * 4 + 0, _2463);
                                uint _2533 = _2128 + 1u;
                                _2128 = _2533;
                            }
                            else
                            {
                                uint _2535 = _2130 * 2u;
                                uint _2536 = _2535 + 0u;
                                _57.Store(_2536 * 4 + 0, _2471);
                                uint _2539 = _2130 * 2u;
                                uint _2540 = _2539 + 1u;
                                _57.Store(_2540 * 4 + 0, _2463);
                                uint _2543 = _2130 + 1u;
                                _2130 = _2543;
                            }
                        }
                    }
                }
            }
            uint _2545 = _2132 + 1u;
            _2132 = _2545;
            continue;
        }
        return;
    }
    uint _2546 = _2172 + 63u;
    uint _2547 = _471(_2546, 64u);
    uint _2548 = gl_LocalInvocationIndex * _2547;
    uint _2549 = _2548 + _2547;
    uint _2550 = min(_2549, _2172);
    uint _2552 = _45_m0._m20;
    uint _2553 = _2552 & 2u;
    bool _2554 = _2553 != 0u;
    if (_2554)
    {
        uint _2139 = _2548;
        for (;;)
        {
            bool2 _2564 = bool2(uint2(0u, 0u).x == _2561.x, uint2(0u, 0u).y == _2561.y);
            bool _2565 = all(_2564);
            if (_2565)
            {
                break;
            }
            uint _2567 = _2561.y;
            bool _2568 = _2567 == 0u;
            uint _2569 = uint(_2568);
            uint2 _2570 = uint2(_2569, 1u);
            uint2 _2571 = _2561 - _2570;
            _2561 = _2571;
            bool _2573 = _2139 < _2550;
            if (!_2573)
            {
                break;
            }
            uint _2579 = _882(_2139);
            bool _2580 = _2579 != 4294967295u;
            if (_2580)
            {
                uint _2584 = _2139 * 12u;
                uint _2585 = _2584 + 10u;
                uint _2587 = _51.Load(_2585 * 4 + 0);
                uint _2588 = min(_2587, 4u);
                bool _2589 = _2588 == 0u;
                if (_2589)
                {
                    uint _2594 = _2134 + 1u;
                    _2134 = _2594;
                }
                else
                {
                    bool _2595 = _2588 == 1u;
                    if (_2595)
                    {
                        uint _2600 = _2135 + 1u;
                        _2135 = _2600;
                    }
                    else
                    {
                        bool _2601 = _2588 == 2u;
                        if (_2601)
                        {
                            uint _2606 = _2136 + 1u;
                            _2136 = _2606;
                        }
                        else
                        {
                            bool _2607 = _2588 == 3u;
                            if (_2607)
                            {
                                uint _2612 = _2137 + 1u;
                                _2137 = _2612;
                            }
                            else
                            {
                                uint _2614 = _2138 + 1u;
                                _2138 = _2614;
                            }
                        }
                    }
                }
            }
            uint _2616 = _2139 + 1u;
            _2139 = _2616;
            continue;
        }
        uint _2617 = gl_LocalInvocationIndex * 5u;
        uint _2618 = 16u + _2617;
        uint _2619 = _2618 + 0u;
        _74(_2619, _2134);
        uint _2622 = _2618 + 1u;
        _74(_2622, _2135);
        uint _2625 = _2618 + 2u;
        _74(_2625, _2136);
        uint _2628 = _2618 + 3u;
        _74(_2628, _2137);
        uint _2631 = _2618 + 4u;
        _74(_2631, _2138);
        DeviceMemoryBarrierWithGroupSync();
        bool _2634 = gl_LocalInvocationIndex == 0u;
        if (_2634)
        {
            for (;;)
            {
                bool2 _2644 = bool2(uint2(0u, 0u).x == _2641.x, uint2(0u, 0u).y == _2641.y);
                bool _2645 = all(_2644);
                if (_2645)
                {
                    break;
                }
                uint _2647 = _2641.y;
                bool _2648 = _2647 == 0u;
                uint _2649 = uint(_2648);
                uint2 _2650 = uint2(_2649, 1u);
                uint2 _2651 = _2641 - _2650;
                _2641 = _2651;
                bool _2653 = _2142 < 5u;
                if (!_2653)
                {
                    break;
                }
                _2143 = 0u;
                uint _2145 = 0u;
                for (;;)
                {
                    bool2 _2666 = bool2(uint2(0u, 0u).x == _2663.x, uint2(0u, 0u).y == _2663.y);
                    bool _2667 = all(_2666);
                    if (_2667)
                    {
                        break;
                    }
                    uint _2669 = _2663.y;
                    bool _2670 = _2669 == 0u;
                    uint _2671 = uint(_2670);
                    uint2 _2672 = uint2(_2671, 1u);
                    uint2 _2673 = _2663 - _2672;
                    _2663 = _2673;
                    bool _2675 = _2145 < 64u;
                    if (!_2675)
                    {
                        break;
                    }
                    uint _2681 = _2145 * 5u;
                    uint _2682 = 16u + _2681;
                    uint _2684 = _2682 + _2142;
                    uint _2686;
                    _54.InterlockedAdd(_2684 * 4 + 0, 0, _2686);
                    uint _2688 = _2141 + _2143;
                    _74(_2684, _2688);
                    uint _2691 = _2143 + _2686;
                    _2143 = _2691;
                    uint _2693 = _2145 + 1u;
                    _2145 = _2693;
                    continue;
                }
                uint _2695 = 1u + _2142;
                _74(_2695, _2143);
                uint _2699 = 6u + _2142;
                _74(_2699, _2141);
                uint _2703 = _2141 + _2143;
                _2141 = _2703;
                uint _2705 = _2142 + 1u;
                _2142 = _2705;
                continue;
            }
            _74(0u, _2141);
        }
        DeviceMemoryBarrierWithGroupSync();
        bool _2708 = _2548 >= _2172;
        if (_2708)
        {
            return;
        }
        uint _2711 = _2618 + 0u;
        uint _2713;
        _54.InterlockedAdd(_2711 * 4 + 0, 0, _2713);
        _2147 = _2713;
        uint _2714 = _2618 + 1u;
        uint _2716;
        _54.InterlockedAdd(_2714 * 4 + 0, 0, _2716);
        _2149 = _2716;
        uint _2717 = _2618 + 2u;
        uint _2719;
        _54.InterlockedAdd(_2717 * 4 + 0, 0, _2719);
        _2151 = _2719;
        uint _2720 = _2618 + 3u;
        uint _2722;
        _54.InterlockedAdd(_2720 * 4 + 0, 0, _2722);
        _2153 = _2722;
        uint _2723 = _2618 + 4u;
        uint _2725;
        _54.InterlockedAdd(_2723 * 4 + 0, 0, _2725);
        _2155 = _2725;
        uint _2157 = _2548;
        for (;;)
        {
            bool2 _2733 = bool2(uint2(0u, 0u).x == _2730.x, uint2(0u, 0u).y == _2730.y);
            bool _2734 = all(_2733);
            if (_2734)
            {
                break;
            }
            uint _2736 = _2730.y;
            bool _2737 = _2736 == 0u;
            uint _2738 = uint(_2737);
            uint2 _2739 = uint2(_2738, 1u);
            uint2 _2740 = _2730 - _2739;
            _2730 = _2740;
            bool _2742 = _2157 < _2550;
            if (!_2742)
            {
                break;
            }
            uint _2748 = _882(_2157);
            bool _2749 = _2748 != 4294967295u;
            if (_2749)
            {
                uint _2753 = _2157 * 12u;
                uint _2754 = _2753 + 2u;
                uint _2756 = _51.Load(_2754 * 4 + 0);
                uint _2758 = _2157 * 12u;
                uint _2759 = _2758 + 10u;
                uint _2761 = _51.Load(_2759 * 4 + 0);
                uint _2762 = min(_2761, 4u);
                bool _2763 = _2762 == 0u;
                if (_2763)
                {
                    uint _2768 = _2147 * 2u;
                    uint _2769 = _2768 + 0u;
                    _57.Store(_2769 * 4 + 0, _2756);
                    uint _2772 = _2147 * 2u;
                    uint _2773 = _2772 + 1u;
                    _57.Store(_2773 * 4 + 0, _2748);
                    uint _2776 = _2147 + 1u;
                    _2147 = _2776;
                }
                else
                {
                    bool _2777 = _2762 == 1u;
                    if (_2777)
                    {
                        uint _2782 = _2149 * 2u;
                        uint _2783 = _2782 + 0u;
                        _57.Store(_2783 * 4 + 0, _2756);
                        uint _2786 = _2149 * 2u;
                        uint _2787 = _2786 + 1u;
                        _57.Store(_2787 * 4 + 0, _2748);
                        uint _2790 = _2149 + 1u;
                        _2149 = _2790;
                    }
                    else
                    {
                        bool _2791 = _2762 == 2u;
                        if (_2791)
                        {
                            uint _2796 = _2151 * 2u;
                            uint _2797 = _2796 + 0u;
                            _57.Store(_2797 * 4 + 0, _2756);
                            uint _2800 = _2151 * 2u;
                            uint _2801 = _2800 + 1u;
                            _57.Store(_2801 * 4 + 0, _2748);
                            uint _2804 = _2151 + 1u;
                            _2151 = _2804;
                        }
                        else
                        {
                            bool _2805 = _2762 == 3u;
                            if (_2805)
                            {
                                uint _2810 = _2153 * 2u;
                                uint _2811 = _2810 + 0u;
                                _57.Store(_2811 * 4 + 0, _2756);
                                uint _2814 = _2153 * 2u;
                                uint _2815 = _2814 + 1u;
                                _57.Store(_2815 * 4 + 0, _2748);
                                uint _2818 = _2153 + 1u;
                                _2153 = _2818;
                            }
                            else
                            {
                                uint _2820 = _2155 * 2u;
                                uint _2821 = _2820 + 0u;
                                _57.Store(_2821 * 4 + 0, _2756);
                                uint _2824 = _2155 * 2u;
                                uint _2825 = _2824 + 1u;
                                _57.Store(_2825 * 4 + 0, _2748);
                                uint _2828 = _2155 + 1u;
                                _2155 = _2828;
                            }
                        }
                    }
                }
            }
            uint _2830 = _2157 + 1u;
            _2157 = _2830;
            continue;
        }
        return;
    }
    uint _2160 = _2548;
    for (;;)
    {
        bool2 _2838 = bool2(uint2(0u, 0u).x == _2835.x, uint2(0u, 0u).y == _2835.y);
        bool _2839 = all(_2838);
        if (_2839)
        {
            break;
        }
        uint _2841 = _2835.y;
        bool _2842 = _2841 == 0u;
        uint _2843 = uint(_2842);
        uint2 _2844 = uint2(_2843, 1u);
        uint2 _2845 = _2835 - _2844;
        _2835 = _2845;
        bool _2847 = _2160 < _2550;
        if (!_2847)
        {
            break;
        }
        uint _2853 = _882(_2160);
        bool _2854 = _2853 != 4294967295u;
        if (_2854)
        {
            uint _2858 = _2159 + 1u;
            _2159 = _2858;
        }
        uint _2860 = _2160 + 1u;
        _2160 = _2860;
        continue;
    }
    bool _2861 = _2548 < _2172;
    if (_2861)
    {
        uint _2864 = _875(_2548);
        _51.Store(_2864 * 4 + 0, _2159);
    }
    DeviceMemoryBarrierWithGroupSync();
    bool _2867 = gl_LocalInvocationIndex == 0u;
    if (_2867)
    {
        for (;;)
        {
            bool2 _2877 = bool2(uint2(0u, 0u).x == _2874.x, uint2(0u, 0u).y == _2874.y);
            bool _2878 = all(_2877);
            if (_2878)
            {
                break;
            }
            uint _2880 = _2874.y;
            bool _2881 = _2880 == 0u;
            uint _2882 = uint(_2881);
            uint2 _2883 = uint2(_2882, 1u);
            uint2 _2884 = _2874 - _2883;
            _2874 = _2884;
            bool _2886 = _2163 < _2172;
            if (!_2886)
            {
                break;
            }
            uint _2892 = _875(_2163);
            uint _2894 = _51.Load(_2892 * 4 + 0);
            _51.Store(_2892 * 4 + 0, _2162);
            uint _2898 = _2162 + _2894;
            _2162 = _2898;
            uint _2900 = _2163 + _2547;
            _2163 = _2900;
            continue;
        }
        _74(0u, _2162);
    }
    DeviceMemoryBarrierWithGroupSync();
    bool _2903 = _2548 >= _2172;
    if (_2903)
    {
        return;
    }
    uint _2906 = _875(_2548);
    uint _2908 = _51.Load(_2906 * 4 + 0);
    _2164 = _2908;
    uint _2166 = _2548;
    for (;;)
    {
        bool2 _2916 = bool2(uint2(0u, 0u).x == _2913.x, uint2(0u, 0u).y == _2913.y);
        bool _2917 = all(_2916);
        if (_2917)
        {
            break;
        }
        uint _2919 = _2913.y;
        bool _2920 = _2919 == 0u;
        uint _2921 = uint(_2920);
        uint2 _2922 = uint2(_2921, 1u);
        uint2 _2923 = _2913 - _2922;
        _2913 = _2923;
        bool _2925 = _2166 < _2550;
        if (!_2925)
        {
            break;
        }
        uint _2931 = _882(_2166);
        bool _2932 = _2931 != 4294967295u;
        if (_2932)
        {
            uint _2936 = _2164 * 2u;
            uint _2937 = _2936 + 0u;
            uint _2939 = _2166 * 12u;
            uint _2940 = _2939 + 2u;
            uint _2942 = _51.Load(_2940 * 4 + 0);
            _57.Store(_2937 * 4 + 0, _2942);
            uint _2945 = _2164 * 2u;
            uint _2946 = _2945 + 1u;
            _57.Store(_2946 * 4 + 0, _2931);
            uint _2949 = _2164 + 1u;
            _2164 = _2949;
        }
        uint _2951 = _2166 + 1u;
        _2166 = _2951;
        continue;
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationIndex = stage_input.gl_LocalInvocationIndex;
    comp_main();
}
