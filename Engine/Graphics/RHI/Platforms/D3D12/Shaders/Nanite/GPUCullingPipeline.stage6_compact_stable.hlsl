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
    float _m18;
    uint _m19;
    uint _m20;
    float _m21;
    float _m22;
};

struct _12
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

struct _21
{
    uint _m0;
    uint _m1;
    uint _m2;
    uint _m3;
};

static const float4 _95[6] = { 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx };
static const _21 _134 = { 0u, 0u, 0u, 0u };
static const _21 _357 = { 0u, 0u, 0u, 0u };
static const _21 _432 = { 0u, 0u, 0u, 0u };
static const _21 _434 = { 0u, 0u, 0u, 0u };
static const _21 _436 = { 0u, 0u, 0u, 0u };
static const _21 _518 = { 0u, 0u, 0u, 0u };
static const _21 _568 = { 0u, 0u, 0u, 0u };
static const _21 _572 = { 0u, 0u, 0u, 0u };

ByteAddressBuffer _30 : register(t0, space0);
RWByteAddressBuffer _33 : register(u1, space0);
cbuffer _37_36 : register(b2, space0)
{
    _11 _36_m0 : packoffset(c0);
};

ByteAddressBuffer _39 : register(t3, space0);
RWByteAddressBuffer _42 : register(u4, space0);
RWByteAddressBuffer _45 : register(u5, space0);
RWByteAddressBuffer _48 : register(u6, space0);
RWByteAddressBuffer _51 : register(u7, space0);
RWByteAddressBuffer _56 : register(u9, space0);
ByteAddressBuffer _59 : register(t11, space0);
Texture2D<float4> _54 : register(t8, space0);

static uint gl_LocalInvocationIndex;
struct SPIRV_Cross_Input
{
    uint gl_LocalInvocationIndex : SV_GroupIndex;
};

uint _632(uint _634, uint _635)
{
    bool _637 = _635 == 0u;
    uint _638 = _637 ? 1u : _635;
    uint _639 = _634 / _638;
    return _639;
}

uint _304(uint _303)
{
    bool _310 = false;
    bool _313 = false;
    uint _316 = _303 * 12u;
    uint _317 = _316 + 1u;
    uint _319 = _42.Load(_317 * 4 + 0);
    uint _321 = _42.Load(_316 * 4 + 0);
    bool _322 = _321 != 0u;
    if (_322)
    {
        uint _329 = _36_m0._m17;
        bool _330 = _329 == 0u;
        bool _331 = !_330;
        if (_331)
        {
            uint _336 = _36_m0._m17;
            bool _337 = _319 < _336;
            _313 = _337;
        }
        else
        {
            _313 = true;
        }
        _310 = _313;
    }
    else
    {
        _310 = false;
    }
    uint _340 = _310 ? _319 : 4294967295u;
    return _340;
}

uint _296(uint _295)
{
    uint _300 = _295 * 12u;
    uint _301 = _300 + 9u;
    return _301;
}

void comp_main()
{
    bool _1394 = false;
    uint _1391 = 0u;
    uint _1387 = 0u;
    uint _1402 = 0u;
    bool _1396 = false;
    uint _1392 = 0u;
    uint _1388 = 0u;
    uint _1398 = 0u;
    uint _1393 = 0u;
    uint2 _1430 = uint2(4294967295u, 4294967295u);
    uint2 _1487 = uint2(4294967295u, 4294967295u);
    uint2 _1563 = uint2(4294967295u, 4294967295u);
    uint2 _1614 = uint2(4294967295u, 4294967295u);
    uint _1407;
    _56.InterlockedAdd(0, 0, _1407);
    uint _1409 = _36_m0._m14;
    uint _1410 = min(_1407, _1409);
    uint _1411 = _1410 + 63u;
    uint _1412 = _632(_1411, 64u);
    uint _1413 = gl_LocalInvocationIndex * _1412;
    uint _1414 = _1413 + _1412;
    uint _1415 = min(_1414, _1410);
    uint _1417 = _36_m0._m20;
    uint _1418 = _1417 & 3u;
    bool _1419 = _1418 == 2u;
    uint _1421 = _36_m0._m14;
    uint _1423 = _36_m0._m20;
    uint _1424 = _1423 >> 2u;
    uint _1425 = max(_1421, _1424);
    uint _1389 = _1413;
    for (;;)
    {
        bool2 _1433 = bool2(uint2(0u, 0u).x == _1430.x, uint2(0u, 0u).y == _1430.y);
        bool _1434 = all(_1433);
        if (_1434)
        {
            break;
        }
        uint _1436 = _1430.y;
        bool _1437 = _1436 == 0u;
        uint _1438 = uint(_1437);
        uint2 _1439 = uint2(_1438, 1u);
        uint2 _1440 = _1430 - _1439;
        _1430 = _1440;
        bool _1442 = _1389 < _1415;
        if (!_1442)
        {
            break;
        }
        uint _1448 = _304(_1389);
        bool _1449 = _1448 != 4294967295u;
        if (_1449)
        {
            uint _1453 = _1387 + 1u;
            _1387 = _1453;
            if (_1419)
            {
                uint _1457 = _1389 * 12u;
                uint _1458 = _1457 + 11u;
                uint _1460 = _42.Load(_1458 * 4 + 0);
                uint _1462 = _1388 + _1460;
                uint _1463 = _1425 + 1u;
                bool _1464 = _1460 == 0u;
                uint _1465 = _1464 ? _1463 : _1462;
                _1388 = _1465;
            }
        }
        uint _1467 = _1389 + 1u;
        _1389 = _1467;
        continue;
    }
    bool _1468 = _1413 < _1410;
    if (_1468)
    {
        uint _1471 = _296(_1413);
        _42.Store(_1471 * 4 + 0, _1387);
        if (_1419)
        {
            uint _1476 = _1471 + 1u;
            _42.Store(_1476 * 4 + 0, _1388);
        }
    }
    DeviceMemoryBarrierWithGroupSync();
    bool _1480 = gl_LocalInvocationIndex == 0u;
    if (_1480)
    {
        for (;;)
        {
            bool2 _1490 = bool2(uint2(0u, 0u).x == _1487.x, uint2(0u, 0u).y == _1487.y);
            bool _1491 = all(_1490);
            if (_1491)
            {
                break;
            }
            uint _1493 = _1487.y;
            bool _1494 = _1493 == 0u;
            uint _1495 = uint(_1494);
            uint2 _1496 = uint2(_1495, 1u);
            uint2 _1497 = _1487 - _1496;
            _1487 = _1497;
            bool _1499 = _1393 < _1410;
            if (!_1499)
            {
                break;
            }
            uint _1505 = _296(_1393);
            uint _1507 = _42.Load(_1505 * 4 + 0);
            _42.Store(_1505 * 4 + 0, _1391);
            uint _1511 = _1391 + _1507;
            _1391 = _1511;
            if (_1419)
            {
                uint _1514 = _1505 + 1u;
                uint _1516 = _42.Load(_1514 * 4 + 0);
                uint _1517 = _1505 + 1u;
                _42.Store(_1517 * 4 + 0, _1392);
                uint _1521 = _1392 + _1516;
                _1392 = _1521;
            }
            uint _1523 = _1393 + _1412;
            _1393 = _1523;
            continue;
        }
        uint _1715;
        _45.InterlockedExchange(0, _1391, _1715);
        if (_1419)
        {
            bool _1528 = _1392 <= _1425;
            if (_1528)
            {
                uint _1533 = _1392 * 63u;
                uint _1535 = _1391 * 384u;
                bool _1536 = _1533 < _1535;
                _1394 = _1536;
            }
            else
            {
                _1394 = false;
            }
            uint _1538 = _1394 ? 63u : 384u;
            _51.Store(0, _1538);
            uint _1542 = _1394 ? _1392 : _1391;
            _51.Store(4, _1542);
        }
    }
    DeviceMemoryBarrierWithGroupSync();
    bool _1544 = _1413 >= _1410;
    if (_1544)
    {
        return;
    }
    if (_1419)
    {
        uint _1551 = _51.Load(0);
        bool _1552 = _1551 == 63u;
        _1396 = _1552;
    }
    else
    {
        _1396 = false;
    }
    uint _1554 = _296(_1413);
    uint _1555 = uint(_1396);
    uint _1556 = _1554 + _1555;
    uint _1558 = _42.Load(_1556 * 4 + 0);
    _1398 = _1558;
    uint _1400 = _1413;
    for (;;)
    {
        bool2 _1566 = bool2(uint2(0u, 0u).x == _1563.x, uint2(0u, 0u).y == _1563.y);
        bool _1567 = all(_1566);
        if (_1567)
        {
            break;
        }
        uint _1569 = _1563.y;
        bool _1570 = _1569 == 0u;
        uint _1571 = uint(_1570);
        uint2 _1572 = uint2(_1571, 1u);
        uint2 _1573 = _1563 - _1572;
        _1563 = _1573;
        bool _1575 = _1400 < _1415;
        if (!_1575)
        {
            break;
        }
        uint _1581 = _304(_1400);
        bool _1582 = _1581 != 4294967295u;
        if (_1582)
        {
            _1402 = 1u;
            if (_1396)
            {
                uint _1588 = _1400 * 12u;
                uint _1589 = _1588 + 11u;
                uint _1591 = _42.Load(_1589 * 4 + 0);
                _1402 = _1591;
            }
            uint _1593 = _1400 * 12u;
            uint _1594 = _1593 + 2u;
            uint _1596 = _42.Load(_1594 * 4 + 0);
            uint _1598 = 2u * _1398;
            _48.Store(_1598 * 4 + 0, _1596);
            uint _1601 = 2u * _1398;
            uint _1602 = _1601 + 1u;
            _48.Store(_1602 * 4 + 0, _1581);
            uint _1605 = _1398 + 1u;
            _1398 = _1605;
            bool _1607 = _1402 > 1u;
            if (_1607)
            {
                uint _1404 = 1u;
                for (;;)
                {
                    bool2 _1617 = bool2(uint2(0u, 0u).x == _1614.x, uint2(0u, 0u).y == _1614.y);
                    bool _1618 = all(_1617);
                    if (_1618)
                    {
                        break;
                    }
                    uint _1620 = _1614.y;
                    bool _1621 = _1620 == 0u;
                    uint _1622 = uint(_1621);
                    uint2 _1623 = uint2(_1622, 1u);
                    uint2 _1624 = _1614 - _1623;
                    _1614 = _1624;
                    bool _1627 = _1404 < _1402;
                    if (!_1627)
                    {
                        break;
                    }
                    uint _1633 = 2u * _1398;
                    _48.Store(_1633 * 4 + 0, _1596);
                    uint _1636 = 2u * _1398;
                    uint _1637 = _1636 + 1u;
                    uint _1639 = _1404 << 24u;
                    uint _1640 = _1581 | _1639;
                    _48.Store(_1637 * 4 + 0, _1640);
                    uint _1643 = _1398 + 1u;
                    _1398 = _1643;
                    uint _1645 = _1404 + 1u;
                    _1404 = _1645;
                    continue;
                }
            }
        }
        uint _1647 = _1400 + 1u;
        _1400 = _1647;
        continue;
    }
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_LocalInvocationIndex = stage_input.gl_LocalInvocationIndex;
    comp_main();
}
