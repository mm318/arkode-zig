// Elementwise operations controlled via push constants.
struct Params {
    double a;
    double b;
    uint op;
    uint n;
    uint stride; // threads in the dispatch
    uint pad;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[[vk::binding(1,0)]] RWStructuredBuffer<double> Y;
[[vk::binding(2,0)]] RWStructuredBuffer<double> Z;

[numthreads(LOCAL_SIZE_X, LOCAL_SIZE_Y, LOCAL_SIZE_Z)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    double a = (double)(params.a);
    double b = (double)(params.b);

    for (uint i = dtid.x; i < params.n; i += params.stride)
    {
    switch (params.op)
    {
    case 0: Z[i] = a * X[i] + b * Y[i]; break; // linear sum
    case 1: Z[i] = a; break; // const
    case 2: Z[i] = X[i] * Y[i]; break; // prod
    case 3: Z[i] = X[i] / Y[i]; break; // div
    case 4: Z[i] = a * X[i]; break; // scale
    case 5: Z[i] = abs(X[i]); break; // abs
    case 6: Z[i] = (double)(1.0L) / X[i]; break; // inv
    case 7: Z[i] = X[i] + a; break; // add const
    case 8: Z[i] = (abs(X[i]) >= a)
                    ? (double)(1.0L)
                    : (double)(0.0L);
                    break; // compare
    default: Z[i] = X[i]; break;
    }
    }
}
