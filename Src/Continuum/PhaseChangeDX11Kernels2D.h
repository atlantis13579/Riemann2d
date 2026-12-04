// Native DX11 kernels.
R"SHADER(

RWByteAddressBuffer b0 : register(u0), b1 : register(u1), b2 : register(u2), b3 : register(u3);

RWByteAddressBuffer b4 : register(u4), b5 : register(u5), b6 : register(u6), b7 : register(u7);

cbuffer ParametersBuffer : register(b0)
{
    uint4 constants[16];
};

groupshared float shared0[256];

float ReadFloat(RWByteAddressBuffer b, uint i)
{
    return asfloat(b.Load(i * 4));
}

uint ReadUInt(RWByteAddressBuffer b, uint i)
{
    return b.Load(i * 4);
}

void WriteFloat(RWByteAddressBuffer b, uint i, float v)
{
    b.Store(i * 4, asuint(v));
}

void WriteUInt(RWByteAddressBuffer b, uint i, uint v)
{
    b.Store(i * 4, v);
}

uint Exchange(RWByteAddressBuffer b, uint i, uint v)
{
    uint old;
    b.InterlockedExchange(i * 4, v, old);
    return old;
}

float PF(uint4 data[16], uint i)
{
    return asfloat(data[i / 4][i % 4]);
}

int PI(uint4 data[16], uint i)
{
    return (int)data[i / 4][i % 4];
}

#define BUFFER RWByteAddressBuffer
#define PARAMS uint4 data[16]
#define THREAD_ID tid.x
#define KERNEL(name) [numthreads(256,1,1)] void name(uint3 tid : SV_DispatchThreadID)
)SHADER"
#include "PhaseChangeShaderKernels2D.h"
