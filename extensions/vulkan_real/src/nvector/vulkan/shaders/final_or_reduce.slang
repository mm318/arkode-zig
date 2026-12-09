struct Params {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<uint> flags;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> result;

groupshared uint sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;

    uint val = 0;
    if (tid < params.n) {
        val = flags[tid];
    }
    for (uint i = tid + LOCAL_SIZE_X; i < params.n; i += LOCAL_SIZE_X) {
        val |= flags[i];
    }
    sdata[tid] = val;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] |= sdata[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0) {
        result[0] = sdata[0];
    }
}
