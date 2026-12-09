struct Params {
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> C;  // constraints
[[vk::binding(1,0)]] RWStructuredBuffer<double> X;  // values
[[vk::binding(2,0)]] RWStructuredBuffer<double> M;  // mask output
[[vk::binding(3,0)]] RWStructuredBuffer<uint> hasViolation;

groupshared uint sViolation;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID)
{
    uint tid = gtid.x;
    uint i = dtid.x;

    if (tid == 0) sViolation = 0;
    GroupMemoryBarrierWithGroupSync();

    for (; i < params.n; i += LOCAL_SIZE_X * params.numGroups) {
        M[i] = (double)0.0L;

        double c = C[i];
        double x = X[i];

        if (c != (double)0.0L) {
            double absC = abs(c);
            double prod = x * c;
            // |c| > 1.5L means c = +/-2: strict inequality (x*c must be > 0)
            // |c| > 0.5L means c = +/-1 or +/-2: non-strict (x*c must be >= 0)
            bool violated = (absC > (double)1.5L && prod <= (double)0.0L) ||
                           (absC > (double)0.5L && prod < (double)0.0L);
            if (violated) {
                M[i] = (double)1.0L;
                InterlockedOr(sViolation, 1);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        hasViolation[gid.x] = sViolation;
    }
}
