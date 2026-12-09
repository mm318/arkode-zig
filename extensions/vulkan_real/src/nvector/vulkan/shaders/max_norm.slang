struct Params {
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[[vk::binding(1,0)]] RWStructuredBuffer<double> partialMax;

groupshared double sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    // Grid-stride loop to find max absolute value
    double maxVal = (double)0.0L;
    while (i < params.n) {
        double val = abs(X[i]);
        if (val > maxVal) maxVal = val;
        if (i + LOCAL_SIZE_X < params.n) {
            val = abs(X[i + LOCAL_SIZE_X]);
            if (val > maxVal) maxVal = val;
        }
        i += gridSize;
    }
    sdata[tid] = maxVal;
    GroupMemoryBarrierWithGroupSync();

    // Reduction in shared memory using max
    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (sdata[tid + stride] > sdata[tid]) sdata[tid] = sdata[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0) {
        partialMax[gid.x] = sdata[0];
    }
}
