struct Params { uint n; uint pad; };
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x < params.n) X[dtid.x] = X[dtid.x] + 1.0L;
}
