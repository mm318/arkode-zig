struct Params {
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[[vk::binding(1,0)]] RWStructuredBuffer<double> Z;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> hasZero;  // per-workgroup flag

groupshared uint sHasZero;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID)
{
    uint tid = gtid.x;
    uint i = dtid.x;

    if (tid == 0) sHasZero = 0;
    GroupMemoryBarrierWithGroupSync();

    for (; i < params.n; i += LOCAL_SIZE_X * params.numGroups) {
        if (X[i] == (double)0.0L) {
            Z[i] = (double)0.0L;
            InterlockedOr(sHasZero, 1);
        } else {
            Z[i] = (double)1.0L / X[i];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        hasZero[gid.x] = sHasZero;
    }
}
