struct Params {
    uint n;
    uint numGroups;
    uint useMask;  // 0 = no mask, 1 = use mask
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[[vk::binding(1,0)]] RWStructuredBuffer<double> W;
[[vk::binding(2,0)]] RWStructuredBuffer<double> ID;  // mask (only used if useMask=1)
[[vk::binding(3,0)]] RWStructuredBuffer<double> partialSums;

groupshared double sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    double sum = (double)0.0L;
    while (i < params.n) {
        if (params.useMask == 0 || ID[i] > (double)0.0L) {
            double v = X[i] * W[i];
            sum += v * v;
        }
        if (i + LOCAL_SIZE_X < params.n) {
            if (params.useMask == 0 || ID[i + LOCAL_SIZE_X] > (double)0.0L) {
                double v = X[i + LOCAL_SIZE_X] * W[i + LOCAL_SIZE_X];
                sum += v * v;
            }
        }
        i += gridSize;
    }
    sdata[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0) {
        partialSums[gid.x] = sdata[0];
    }
}
