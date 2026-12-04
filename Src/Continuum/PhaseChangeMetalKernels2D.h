// Native Metal kernels.
R"SHADER(

#include <metal_stdlib>
using namespace metal;

float ReadFloat(device uint *b, uint i)
{
    return as_type<float>(b[i]);
}

uint ReadUInt(device uint *b, uint i)
{
    return b[i];
}

void WriteFloat(device uint *b, uint i, float v)
{
    b[i] = as_type<uint>(v);
}

void WriteUInt(device uint *b, uint i, uint v)
{
    b[i] = v;
}

uint Exchange(device uint *b, uint i, uint v)
{
    return atomic_exchange_explicit((device atomic_uint *)(b + i), v, memory_order_relaxed);
}

float PF(constant uint4 *data, uint i)
{
    return as_type<float>(data[i / 4][i % 4]);
}

int PI(constant uint4 *data, uint i)
{
    return (int)data[i / 4][i % 4];
}

#define BUFFER device uint*
#define PARAMS constant uint4* data
#define THREAD_ID tid
#define KERNEL(name) kernel void name(device uint* b0 [[buffer(0)]], device uint* b1 [[buffer(1)]], device uint* b2 [[buffer(2)]], device uint* b3 [[buffer(3)]], device uint* b4 [[buffer(4)]], constant uint4* constants [[buffer(8)]], uint tid [[thread_position_in_grid]])
)SHADER"
#include "PhaseChangeShaderKernels2D.h"
