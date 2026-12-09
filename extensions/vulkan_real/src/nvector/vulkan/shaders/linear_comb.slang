struct Params {
    double c0, c1, c2, c3, c4, c5, c6, c7;
    uint n;
    uint nvec;
    uint stride; // threads in the dispatch
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> X0;
[[vk::binding(1,0)]] RWStructuredBuffer<double> X1;
[[vk::binding(2,0)]] RWStructuredBuffer<double> X2;
[[vk::binding(3,0)]] RWStructuredBuffer<double> X3;
[[vk::binding(4,0)]] RWStructuredBuffer<double> X4;
[[vk::binding(5,0)]] RWStructuredBuffer<double> X5;
[[vk::binding(6,0)]] RWStructuredBuffer<double> X6;
[[vk::binding(7,0)]] RWStructuredBuffer<double> X7;
[[vk::binding(8,0)]] RWStructuredBuffer<double> Z;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    // Each thread reads all inputs at an index before writing Z there, so Z
    // may alias any input.
    for (uint i = dtid.x; i < params.n; i += params.stride) {
        double sum = (double)params.c0 * X0[i];
        if (params.nvec > 1) sum += (double)params.c1 * X1[i];
        if (params.nvec > 2) sum += (double)params.c2 * X2[i];
        if (params.nvec > 3) sum += (double)params.c3 * X3[i];
        if (params.nvec > 4) sum += (double)params.c4 * X4[i];
        if (params.nvec > 5) sum += (double)params.c5 * X5[i];
        if (params.nvec > 6) sum += (double)params.c6 * X6[i];
        if (params.nvec > 7) sum += (double)params.c7 * X7[i];
        Z[i] = sum;
    }
}
