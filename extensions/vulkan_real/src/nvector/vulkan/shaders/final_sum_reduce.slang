struct Params {
    uint n;        // number of partial sums to reduce
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> partialSums;
[[vk::binding(1,0)]] RWStructuredBuffer<double> result;

groupshared double sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID)
{
    uint tid = gtid.x;

    // Load partial sums into shared memory
    double sum = (double)0.0L;
    if (tid < params.n) {
        sum = partialSums[tid];
    }
    // Handle case where we have more partial sums than threads
    for (uint i = tid + LOCAL_SIZE_X; i < params.n; i += LOCAL_SIZE_X) {
        sum += partialSums[i];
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

    // Thread 0 writes final result
    if (tid == 0) {
        result[0] = sdata[0];
    }
}
