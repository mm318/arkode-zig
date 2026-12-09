struct Params {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> partialMin;
[[vk::binding(1,0)]] RWStructuredBuffer<double> result;

groupshared double sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;

    // asdouble(0u, 0x7FF00000u) is +infinity, so the result is +inf (as with
    // the serial vector) when every value is +inf.
    double minVal = (double)asdouble(0u, 0x7FF00000u);
    if (tid < params.n) {
        minVal = partialMin[tid];
    }
    for (uint i = tid + LOCAL_SIZE_X; i < params.n; i += LOCAL_SIZE_X) {
        if (partialMin[i] < minVal) minVal = partialMin[i];
    }
    sdata[tid] = minVal;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (sdata[tid + stride] < sdata[tid]) sdata[tid] = sdata[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0) {
        result[0] = sdata[0];
    }
}
