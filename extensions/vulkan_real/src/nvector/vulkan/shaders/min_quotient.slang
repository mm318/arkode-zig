struct Params {
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> Num;
[[vk::binding(1,0)]] RWStructuredBuffer<double> Denom;
[[vk::binding(2,0)]] RWStructuredBuffer<double> partialMin;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> partialFound; // any nonzero denominator

groupshared double sdata[LOCAL_SIZE_X];
groupshared uint sFound;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    if (tid == 0) sFound = 0;
    GroupMemoryBarrierWithGroupSync();

    // asdouble(0u, 0x7FF00000u) is +infinity, so the result is +inf (as with
    // the serial vector) when every value is +inf.
    double minVal = (double)asdouble(0u, 0x7FF00000u);
    uint found = 0;
    while (i < params.n) {
        if (Denom[i] != (double)0.0L) {
            double q = Num[i] / Denom[i];
            if (q < minVal) minVal = q;
            found = 1;
        }
        if (i + LOCAL_SIZE_X < params.n && Denom[i + LOCAL_SIZE_X] != (double)0.0L) {
            double q = Num[i + LOCAL_SIZE_X] / Denom[i + LOCAL_SIZE_X];
            if (q < minVal) minVal = q;
            found = 1;
        }
        i += gridSize;
    }
    if (found != 0) InterlockedOr(sFound, 1);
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
        partialMin[gid.x] = sdata[0];
        partialFound[gid.x] = sFound;
    }
}
