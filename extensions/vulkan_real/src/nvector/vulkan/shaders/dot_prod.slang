struct Params {
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[[vk::binding(1,0)]] RWStructuredBuffer<double> Y;
[[vk::binding(2,0)]] RWStructuredBuffer<double> partialSums;

groupshared double sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    // Grid-stride loop to handle arbitrarily large inputs
    double sum = (double)0.0L;
    while (i < params.n) {
        sum += X[i] * Y[i];
        if (i + LOCAL_SIZE_X < params.n) {
            sum += X[i + LOCAL_SIZE_X] * Y[i + LOCAL_SIZE_X];
        }
        i += gridSize;
    }
    sdata[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    // Reduction in shared memory
    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Thread 0 writes this workgroup's partial sum
    if (tid == 0) {
        partialSums[gid.x] = sdata[0];
    }
}
