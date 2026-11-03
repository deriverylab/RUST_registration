/*
 * Elementwise cross-correlation kernel: c[i] = a[i] * conj(b[i])
 * Complex pairs stored as interleaved f32: [re0, im0, re1, im1, ...].
 * n = number of complex pairs.
 *
 * PTX compiled at build time for virtual arch SM 6.1 (GTX 1080).
 * The driver JIT-compiles it to native SASS for the actual card.
 */
extern "C" __global__
void cross_conj_mul(const float* __restrict__ a,
                    const float* __restrict__ b,
                    float* c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = 2 * i;
    float ar = a[j], ai = a[j+1];
    float br = b[j], bi = b[j+1];
    c[j]   = ar*br + ai*bi;   /* Re(a * conj(b)) */
    c[j+1] = ai*br - ar*bi;   /* Im(a * conj(b)) */
}
