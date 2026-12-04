/* 同源链接 ref_c/aihot_fp32/ah28_mla_prefill.c (-DAIHOT_NO_MAIN; RoCC adapter uses the reference stage functions via -Dstatic=) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "gemmini_bench.h"

typedef struct { int B, S, D, Dcq, Dckv, H, Dh, Dr, Dv; float norm_eps, softmax_scale; } mla_shape;
typedef struct { const float *Wdkv, *Wuk, *Wuv, *Wdq, *Wuq, *Wqr, *Wkr, *Wo, *q_gamma, *kv_gamma; } mla_weights;
typedef struct { float *cq, *Ckv, *Qc, *Qr, *Kc, *Kr, *V, *heads, *scores; } mla_workspace;

extern int mla_fp32(const float *X, const mla_weights *w, const mla_shape *p,
                    const float *cosv, const float *sinv, mla_workspace *workspace, float *Y);

enum { B = 1, S = 16, D = 64, Dcq = 24, Dckv = 16, H = 4, Dh = 16, Dr = 8, Dv = 12, WORK_PROD = 187168 };
static float X_fp[B * S * D], Wdkv[D * Dckv], Wdq[D * Dcq], Wuk[Dckv * H * Dh], Wuv[Dckv * H * Dv];
static float Wuq[Dcq * H * Dh], Wqr[Dcq * H * Dr], Wkr[D * Dr], Wo[H * Dv * D], Q_gam[Dcq], KV_gam[Dckv];
static float Ckv[B * S * Dckv], Cq[B * S * Dcq], Kc[B * S * H * Dh], Qc[B * S * H * Dh], Qr[B * S * H * Dr], Kr[B * S * Dr];
static float V_buf[B * S * H * Dv], Ho_buf[B * S * H * Dv], Cos_buf[B * S * Dr / 2], Sin_buf[B * S * Dr / 2];
static float Y_out[B * S * D], Scores_buf[S];
static const uint32_t Y_ref_bits[1024] = {
    0xbf6f5888u, 0xbfa6dcd6u, 0xbf850a25u, 0x3d5bdb70u, 0x3f9a23feu, 0x3faa3760u, 0x3f30b20bu, 0xbf6f5888u,
    0xbfa6dcd6u, 0xbf850a25u, 0x3d5bdb70u, 0x3f9a23feu, 0x3faa3760u, 0x3f30b20bu, 0xbf6f5888u, 0xbfa6dcd6u,
    0xbf850a25u, 0x3d5bdb70u, 0x3f9a23feu, 0x3faa3760u, 0x3f30b20bu, 0xbf6f5888u, 0xbfa6dcd6u, 0xbf850a25u,
    0x3d5bdb70u, 0x3f9a23feu, 0x3faa3760u, 0x3f30b20bu, 0xbf6f5888u, 0xbfa6dcd6u, 0xbf850a25u, 0x3d5bdb70u,
    0x3f9a23feu, 0x3faa3760u, 0x3f30b20bu, 0xbf6f5888u, 0xbfa6dcd6u, 0xbf850a25u, 0x3d5bdb70u, 0x3f9a23feu,
    0x3faa3760u, 0x3f30b20bu, 0xbf6f5888u, 0xbfa6dcd6u, 0xbf850a25u, 0x3d5bdb70u, 0x3f9a23feu, 0x3faa3760u,
    0x3f30b20bu, 0xbf6f5888u, 0xbfa6dcd6u, 0xbf850a25u, 0x3d5bdb70u, 0x3f9a23feu, 0x3faa3760u, 0x3f30b20bu,
    0xbf6f5888u, 0xbfa6dcd6u, 0xbf850a25u, 0x3d5bdb70u, 0x3f9a23feu, 0x3faa3760u, 0x3f30b20bu, 0xbf6f5888u,
    0xbb9ef7ccu, 0xbf47fdc1u, 0xbf95f4e2u, 0xbf1fda8cu, 0x3ed630bdu, 0x3f95a806u, 0x3f7e9798u, 0xbb9ef7ccu,
    0xbf47fdc1u, 0xbf95f4e2u, 0xbf1fda8cu, 0x3ed630bdu, 0x3f95a806u, 0x3f7e9798u, 0xbb9ef7ccu, 0xbf47fdc1u,
    0xbf95f4e2u, 0xbf1fda8cu, 0x3ed630bdu, 0x3f95a806u, 0x3f7e9798u, 0xbb9ef7ccu, 0xbf47fdc1u, 0xbf95f4e2u,
    0xbf1fda8cu, 0x3ed630bdu, 0x3f95a806u, 0x3f7e9798u, 0xbb9ef7ccu, 0xbf47fdc1u, 0xbf95f4e2u, 0xbf1fda8cu,
    0x3ed630bdu, 0x3f95a806u, 0x3f7e9798u, 0xbb9ef7ccu, 0xbf47fdc1u, 0xbf95f4e2u, 0xbf1fda8cu, 0x3ed630bdu,
    0x3f95a806u, 0x3f7e9798u, 0xbb9ef7ccu, 0xbf47fdc1u, 0xbf95f4e2u, 0xbf1fda8cu, 0x3ed630bdu, 0x3f95a806u,
    0x3f7e9798u, 0xbb9ef7ccu, 0xbf47fdc1u, 0xbf95f4e2u, 0xbf1fda8cu, 0x3ed630bdu, 0x3f95a806u, 0x3f7e9798u,
    0xbb9ef7ccu, 0xbf47fdc1u, 0xbf95f4e2u, 0xbf1fda8cu, 0x3ed630bdu, 0x3f95a806u, 0x3f7e9798u, 0xbb9ef7ccu,
    0x3eff7dcfu, 0xbe7140c8u, 0xbf77b44bu, 0xbf67468cu, 0xbe379821u, 0x3f3597a1u, 0x3f89ed45u, 0x3eff7dcfu,
    0xbe7140c8u, 0xbf77b44bu, 0xbf67468cu, 0xbe379821u, 0x3f3597a1u, 0x3f89ed45u, 0x3eff7dcfu, 0xbe7140c8u,
    0xbf77b44bu, 0xbf67468cu, 0xbe379821u, 0x3f3597a1u, 0x3f89ed45u, 0x3eff7dcfu, 0xbe7140c8u, 0xbf77b44bu,
    0xbf67468cu, 0xbe379821u, 0x3f3597a1u, 0x3f89ed45u, 0x3eff7dcfu, 0xbe7140c8u, 0xbf77b44bu, 0xbf67468cu,
    0xbe379821u, 0x3f3597a1u, 0x3f89ed45u, 0x3eff7dcfu, 0xbe7140c8u, 0xbf77b44bu, 0xbf67468cu, 0xbe379821u,
    0x3f3597a1u, 0x3f89ed45u, 0x3eff7dcfu, 0xbe7140c8u, 0xbf77b44bu, 0xbf67468cu, 0xbe379821u, 0x3f3597a1u,
    0x3f89ed45u, 0x3eff7dcfu, 0xbe7140c8u, 0xbf77b44bu, 0xbf67468cu, 0xbe379821u, 0x3f3597a1u, 0x3f89ed45u,
    0x3eff7dcfu, 0xbe7140c8u, 0xbf77b44bu, 0xbf67468cu, 0xbe379821u, 0x3f3597a1u, 0x3f89ed45u, 0x3eff7dcfu,
    0x3f410218u, 0x3deb8557u, 0xbf180174u, 0xbf551e8cu, 0xbef94d8du, 0x3e7e697fu, 0x3f4bb9a8u, 0x3f410218u,
    0x3deb8557u, 0xbf180174u, 0xbf551e8cu, 0xbef94d8du, 0x3e7e697fu, 0x3f4bb9a8u, 0x3f410218u, 0x3deb8557u,
    0xbf180174u, 0xbf551e8cu, 0xbef94d8du, 0x3e7e697fu, 0x3f4bb9a8u, 0x3f410218u, 0x3deb8557u, 0xbf180174u,
    0xbf551e8cu, 0xbef94d8du, 0x3e7e697fu, 0x3f4bb9a8u, 0x3f410218u, 0x3deb8557u, 0xbf180174u, 0xbf551e8cu,
    0xbef94d8du, 0x3e7e697fu, 0x3f4bb9a8u, 0x3f410218u, 0x3deb8557u, 0xbf180174u, 0xbf551e8cu, 0xbef94d8du,
    0x3e7e697fu, 0x3f4bb9a8u, 0x3f410218u, 0x3deb8557u, 0xbf180174u, 0xbf551e8cu, 0xbef94d8du, 0x3e7e697fu,
    0x3f4bb9a8u, 0x3f410218u, 0x3deb8557u, 0xbf180174u, 0xbf551e8cu, 0xbef94d8du, 0x3e7e697fu, 0x3f4bb9a8u,
    0x3f410218u, 0x3deb8557u, 0xbf180174u, 0xbf551e8cu, 0xbef94d8du, 0x3e7e697fu, 0x3f4bb9a8u, 0x3f410218u,
    0x3ed15cc7u, 0x3e24a63au, 0xbe59d412u, 0xbee0c33cu, 0xbea697cfu, 0xbb0e8308u, 0x3ed1b234u, 0x3ed15cc7u,
    0x3e24a63au, 0xbe59d412u, 0xbee0c33cu, 0xbea697cfu, 0xbb0e8308u, 0x3ed1b234u, 0x3ed15cc7u, 0x3e24a63au,
    0xbe59d412u, 0xbee0c33cu, 0xbea697cfu, 0xbb0e8308u, 0x3ed1b234u, 0x3ed15cc7u, 0x3e24a63au, 0xbe59d412u,
    0xbee0c33cu, 0xbea697cfu, 0xbb0e8308u, 0x3ed1b234u, 0x3ed15cc7u, 0x3e24a63au, 0xbe59d412u, 0xbee0c33cu,
    0xbea697cfu, 0xbb0e8308u, 0x3ed1b234u, 0x3ed15cc7u, 0x3e24a63au, 0xbe59d412u, 0xbee0c33cu, 0xbea697cfu,
    0xbb0e8308u, 0x3ed1b234u, 0x3ed15cc7u, 0x3e24a63au, 0xbe59d412u, 0xbee0c33cu, 0xbea697cfu, 0xbb0e8308u,
    0x3ed1b234u, 0x3ed15cc7u, 0x3e24a63au, 0xbe59d412u, 0xbee0c33cu, 0xbea697cfu, 0xbb0e8308u, 0x3ed1b234u,
    0x3ed15cc7u, 0x3e24a63au, 0xbe59d412u, 0xbee0c33cu, 0xbea697cfu, 0xbb0e8308u, 0x3ed1b234u, 0x3ed15cc7u,
    0x3d92e6e8u, 0xbd815ddau, 0xbe38a686u, 0xbe20965eu, 0xbd2f9d9cu, 0x3e13c3ddu, 0x3e689be6u, 0x3d92e6e8u,
    0xbd815ddau, 0xbe38a686u, 0xbe20965eu, 0xbd2f9d9cu, 0x3e13c3ddu, 0x3e689be6u, 0x3d92e6e8u, 0xbd815ddau,
    0xbe38a686u, 0xbe20965eu, 0xbd2f9d9cu, 0x3e13c3ddu, 0x3e689be6u, 0x3d92e6e8u, 0xbd815ddau, 0xbe38a686u,
    0xbe20965eu, 0xbd2f9d9cu, 0x3e13c3ddu, 0x3e689be6u, 0x3d92e6e8u, 0xbd815ddau, 0xbe38a686u, 0xbe20965eu,
    0xbd2f9d9cu, 0x3e13c3ddu, 0x3e689be6u, 0x3d92e6e8u, 0xbd815ddau, 0xbe38a686u, 0xbe20965eu, 0xbd2f9d9cu,
    0x3e13c3ddu, 0x3e689be6u, 0x3d92e6e8u, 0xbd815ddau, 0xbe38a686u, 0xbe20965eu, 0xbd2f9d9cu, 0x3e13c3ddu,
    0x3e689be6u, 0x3d92e6e8u, 0xbd815ddau, 0xbe38a686u, 0xbe20965eu, 0xbd2f9d9cu, 0x3e13c3ddu, 0x3e689be6u,
    0x3d92e6e8u, 0xbd815ddau, 0xbe38a686u, 0xbe20965eu, 0xbd2f9d9cu, 0x3e13c3ddu, 0x3e689be6u, 0x3d92e6e8u,
    0x3c40e0e7u, 0xbe740756u, 0xbeb04a53u, 0xbe380702u, 0x3dc02d04u, 0x3e9f2888u, 0x3eb116afu, 0x3c40e0e7u,
    0xbe740756u, 0xbeb04a53u, 0xbe380702u, 0x3dc02d04u, 0x3e9f2888u, 0x3eb116afu, 0x3c40e0e7u, 0xbe740756u,
    0xbeb04a53u, 0xbe380702u, 0x3dc02d04u, 0x3e9f2888u, 0x3eb116afu, 0x3c40e0e7u, 0xbe740756u, 0xbeb04a53u,
    0xbe380702u, 0x3dc02d04u, 0x3e9f2888u, 0x3eb116afu, 0x3c40e0e7u, 0xbe740756u, 0xbeb04a53u, 0xbe380702u,
    0x3dc02d04u, 0x3e9f2888u, 0x3eb116afu, 0x3c40e0e7u, 0xbe740756u, 0xbeb04a53u, 0xbe380702u, 0x3dc02d04u,
    0x3e9f2888u, 0x3eb116afu, 0x3c40e0e7u, 0xbe740756u, 0xbeb04a53u, 0xbe380702u, 0x3dc02d04u, 0x3e9f2888u,
    0x3eb116afu, 0x3c40e0e7u, 0xbe740756u, 0xbeb04a53u, 0xbe380702u, 0x3dc02d04u, 0x3e9f2888u, 0x3eb116afu,
    0x3c40e0e7u, 0xbe740756u, 0xbeb04a53u, 0xbe380702u, 0x3dc02d04u, 0x3e9f2888u, 0x3eb116afu, 0x3c40e0e7u,
    0x3e1017fbu, 0xbe7b3b44u, 0xbeeddf62u, 0xbea504f3u, 0x3cf041d6u, 0x3ec5bd13u, 0x3ef3b4cbu, 0x3e1017fbu,
    0xbe7b3b44u, 0xbeeddf62u, 0xbea504f3u, 0x3cf041d6u, 0x3ec5bd13u, 0x3ef3b4cbu, 0x3e1017fbu, 0xbe7b3b44u,
    0xbeeddf62u, 0xbea504f3u, 0x3cf041d6u, 0x3ec5bd13u, 0x3ef3b4cbu, 0x3e1017fbu, 0xbe7b3b44u, 0xbeeddf62u,
    0xbea504f3u, 0x3cf041d6u, 0x3ec5bd13u, 0x3ef3b4cbu, 0x3e1017fbu, 0xbe7b3b44u, 0xbeeddf62u, 0xbea504f3u,
    0x3cf041d6u, 0x3ec5bd13u, 0x3ef3b4cbu, 0x3e1017fbu, 0xbe7b3b44u, 0xbeeddf62u, 0xbea504f3u, 0x3cf041d6u,
    0x3ec5bd13u, 0x3ef3b4cbu, 0x3e1017fbu, 0xbe7b3b44u, 0xbeeddf62u, 0xbea504f3u, 0x3cf041d6u, 0x3ec5bd13u,
    0x3ef3b4cbu, 0x3e1017fbu, 0xbe7b3b44u, 0xbeeddf62u, 0xbea504f3u, 0x3cf041d6u, 0x3ec5bd13u, 0x3ef3b4cbu,
    0x3e1017fbu, 0xbe7b3b44u, 0xbeeddf62u, 0xbea504f3u, 0x3cf041d6u, 0x3ec5bd13u, 0x3ef3b4cbu, 0x3e1017fbu,
    0x3e8f07b4u, 0xbda54dd1u, 0xbec4b050u, 0xbecf389cu, 0xbdf49a74u, 0x3e731752u, 0x3ef1cf9fu, 0x3e8f07b4u,
    0xbda54dd1u, 0xbec4b050u, 0xbecf389cu, 0xbdf49a74u, 0x3e731752u, 0x3ef1cf9fu, 0x3e8f07b4u, 0xbda54dd1u,
    0xbec4b050u, 0xbecf389cu, 0xbdf49a74u, 0x3e731752u, 0x3ef1cf9fu, 0x3e8f07b4u, 0xbda54dd1u, 0xbec4b050u,
    0xbecf389cu, 0xbdf49a74u, 0x3e731752u, 0x3ef1cf9fu, 0x3e8f07b4u, 0xbda54dd1u, 0xbec4b050u, 0xbecf389cu,
    0xbdf49a74u, 0x3e731752u, 0x3ef1cf9fu, 0x3e8f07b4u, 0xbda54dd1u, 0xbec4b050u, 0xbecf389cu, 0xbdf49a74u,
    0x3e731752u, 0x3ef1cf9fu, 0x3e8f07b4u, 0xbda54dd1u, 0xbec4b050u, 0xbecf389cu, 0xbdf49a74u, 0x3e731752u,
    0x3ef1cf9fu, 0x3e8f07b4u, 0xbda54dd1u, 0xbec4b050u, 0xbecf389cu, 0xbdf49a74u, 0x3e731752u, 0x3ef1cf9fu,
    0x3e8f07b4u, 0xbda54dd1u, 0xbec4b050u, 0xbecf389cu, 0xbdf49a74u, 0x3e731752u, 0x3ef1cf9fu, 0x3e8f07b4u,
    0x3e4184a2u, 0x3b3db604u, 0xbe566c82u, 0xbe71f34bu, 0xbdd68f26u, 0x3dc58591u, 0x3e86348bu, 0x3e4184a2u,
    0x3b3db604u, 0xbe566c82u, 0xbe71f34bu, 0xbdd68f26u, 0x3dc58591u, 0x3e86348bu, 0x3e4184a2u, 0x3b3db604u,
    0xbe566c82u, 0xbe71f34bu, 0xbdd68f26u, 0x3dc58591u, 0x3e86348bu, 0x3e4184a2u, 0x3b3db604u, 0xbe566c82u,
    0xbe71f34bu, 0xbdd68f26u, 0x3dc58591u, 0x3e86348bu, 0x3e4184a2u, 0x3b3db604u, 0xbe566c82u, 0xbe71f34bu,
    0xbdd68f26u, 0x3dc58591u, 0x3e86348bu, 0x3e4184a2u, 0x3b3db604u, 0xbe566c82u, 0xbe71f34bu, 0xbdd68f26u,
    0x3dc58591u, 0x3e86348bu, 0x3e4184a2u, 0x3b3db604u, 0xbe566c82u, 0xbe71f34bu, 0xbdd68f26u, 0x3dc58591u,
    0x3e86348bu, 0x3e4184a2u, 0x3b3db604u, 0xbe566c82u, 0xbe71f34bu, 0xbdd68f26u, 0x3dc58591u, 0x3e86348bu,
    0x3e4184a2u, 0x3b3db604u, 0xbe566c82u, 0xbe71f34bu, 0xbdd68f26u, 0x3dc58591u, 0x3e86348bu, 0x3e4184a2u,
    0x3d1283cau, 0xbd2577a9u, 0xbddf2bf4u, 0xbdae96ccu, 0x3c27accau, 0x3d987462u, 0x3de9d2bau, 0x3d1283cau,
    0xbd2577a9u, 0xbddf2bf4u, 0xbdae96ccu, 0x3c27accau, 0x3d987462u, 0x3de9d2bau, 0x3d1283cau, 0xbd2577a9u,
    0xbddf2bf4u, 0xbdae96ccu, 0x3c27accau, 0x3d987462u, 0x3de9d2bau, 0x3d1283cau, 0xbd2577a9u, 0xbddf2bf4u,
    0xbdae96ccu, 0x3c27accau, 0x3d987462u, 0x3de9d2bau, 0x3d1283cau, 0xbd2577a9u, 0xbddf2bf4u, 0xbdae96ccu,
    0x3c27accau, 0x3d987462u, 0x3de9d2bau, 0x3d1283cau, 0xbd2577a9u, 0xbddf2bf4u, 0xbdae96ccu, 0x3c27accau,
    0x3d987462u, 0x3de9d2bau, 0x3d1283cau, 0xbd2577a9u, 0xbddf2bf4u, 0xbdae96ccu, 0x3c27accau, 0x3d987462u,
    0x3de9d2bau, 0x3d1283cau, 0xbd2577a9u, 0xbddf2bf4u, 0xbdae96ccu, 0x3c27accau, 0x3d987462u, 0x3de9d2bau,
    0x3d1283cau, 0xbd2577a9u, 0xbddf2bf4u, 0xbdae96ccu, 0x3c27accau, 0x3d987462u, 0x3de9d2bau, 0x3d1283cau,
    0xbda98e6au, 0xbe240327u, 0xbe119e8du, 0xbac46076u, 0x3dfd6fa2u, 0x3e314455u, 0x3db7eb03u, 0xbda98e6au,
    0xbe240327u, 0xbe119e8du, 0xbac46076u, 0x3dfd6fa2u, 0x3e314455u, 0x3db7eb03u, 0xbda98e6au, 0xbe240327u,
    0xbe119e8du, 0xbac46076u, 0x3dfd6fa2u, 0x3e314455u, 0x3db7eb03u, 0xbda98e6au, 0xbe240327u, 0xbe119e8du,
    0xbac46076u, 0x3dfd6fa2u, 0x3e314455u, 0x3db7eb03u, 0xbda98e6au, 0xbe240327u, 0xbe119e8du, 0xbac46076u,
    0x3dfd6fa2u, 0x3e314455u, 0x3db7eb03u, 0xbda98e6au, 0xbe240327u, 0xbe119e8du, 0xbac46076u, 0x3dfd6fa2u,
    0x3e314455u, 0x3db7eb03u, 0xbda98e6au, 0xbe240327u, 0xbe119e8du, 0xbac46076u, 0x3dfd6fa2u, 0x3e314455u,
    0x3db7eb03u, 0xbda98e6au, 0xbe240327u, 0xbe119e8du, 0xbac46076u, 0x3dfd6fa2u, 0x3e314455u, 0x3db7eb03u,
    0xbda98e6au, 0xbe240327u, 0xbe119e8du, 0xbac46076u, 0x3dfd6fa2u, 0x3e314455u, 0x3db7eb03u, 0xbda98e6au,
    0xbcd02757u, 0xbe40390eu, 0xbe5c754du, 0xbdc64a19u, 0x3dd4f7d7u, 0x3e690da0u, 0x3e464ec1u, 0xbcd02757u,
    0xbe40390eu, 0xbe5c754du, 0xbdc64a19u, 0x3dd4f7d7u, 0x3e690da0u, 0x3e464ec1u, 0xbcd02757u, 0xbe40390eu,
    0xbe5c754du, 0xbdc64a19u, 0x3dd4f7d7u, 0x3e690da0u, 0x3e464ec1u, 0xbcd02757u, 0xbe40390eu, 0xbe5c754du,
    0xbdc64a19u, 0x3dd4f7d7u, 0x3e690da0u, 0x3e464ec1u, 0xbcd02757u, 0xbe40390eu, 0xbe5c754du, 0xbdc64a19u,
    0x3dd4f7d7u, 0x3e690da0u, 0x3e464ec1u, 0xbcd02757u, 0xbe40390eu, 0xbe5c754du, 0xbdc64a19u, 0x3dd4f7d7u,
    0x3e690da0u, 0x3e464ec1u, 0xbcd02757u, 0xbe40390eu, 0xbe5c754du, 0xbdc64a19u, 0x3dd4f7d7u, 0x3e690da0u,
    0x3e464ec1u, 0xbcd02757u, 0xbe40390eu, 0xbe5c754du, 0xbdc64a19u, 0x3dd4f7d7u, 0x3e690da0u, 0x3e464ec1u,
    0xbcd02757u, 0xbe40390eu, 0xbe5c754du, 0xbdc64a19u, 0x3dd4f7d7u, 0x3e690da0u, 0x3e464ec1u, 0xbcd02757u,
    0x3d9150cdu, 0xbdbae6ecu, 0xbe5cdd6du, 0xbe3ce795u, 0xbb6fa756u, 0x3e3468cfu, 0x3e7de5e0u, 0x3d9150cdu,
    0xbdbae6ecu, 0xbe5cdd6du, 0xbe3ce795u, 0xbb6fa756u, 0x3e3468cfu, 0x3e7de5e0u, 0x3d9150cdu, 0xbdbae6ecu,
    0xbe5cdd6du, 0xbe3ce795u, 0xbb6fa756u, 0x3e3468cfu, 0x3e7de5e0u, 0x3d9150cdu, 0xbdbae6ecu, 0xbe5cdd6du,
    0xbe3ce795u, 0xbb6fa756u, 0x3e3468cfu, 0x3e7de5e0u, 0x3d9150cdu, 0xbdbae6ecu, 0xbe5cdd6du, 0xbe3ce795u,
    0xbb6fa756u, 0x3e3468cfu, 0x3e7de5e0u, 0x3d9150cdu, 0xbdbae6ecu, 0xbe5cdd6du, 0xbe3ce795u, 0xbb6fa756u,
    0x3e3468cfu, 0x3e7de5e0u, 0x3d9150cdu, 0xbdbae6ecu, 0xbe5cdd6du, 0xbe3ce795u, 0xbb6fa756u, 0x3e3468cfu,
    0x3e7de5e0u, 0x3d9150cdu, 0xbdbae6ecu, 0xbe5cdd6du, 0xbe3ce795u, 0xbb6fa756u, 0x3e3468cfu, 0x3e7de5e0u,
    0x3d9150cdu, 0xbdbae6ecu, 0xbe5cdd6du, 0xbe3ce795u, 0xbb6fa756u, 0x3e3468cfu, 0x3e7de5e0u, 0x3d9150cdu,
    0x3e035962u, 0x3b665110u, 0xbe096e90u, 0xbe3d6a86u, 0xbdb3fa2du, 0x3da404c1u, 0x3e47e127u, 0x3e035962u,
    0x3b665110u, 0xbe096e90u, 0xbe3d6a86u, 0xbdb3fa2du, 0x3da404c1u, 0x3e47e127u, 0x3e035962u, 0x3b665110u,
    0xbe096e90u, 0xbe3d6a86u, 0xbdb3fa2du, 0x3da404c1u, 0x3e47e127u, 0x3e035962u, 0x3b665110u, 0xbe096e90u,
    0xbe3d6a86u, 0xbdb3fa2du, 0x3da404c1u, 0x3e47e127u, 0x3e035962u, 0x3b665110u, 0xbe096e90u, 0xbe3d6a86u,
    0xbdb3fa2du, 0x3da404c1u, 0x3e47e127u, 0x3e035962u, 0x3b665110u, 0xbe096e90u, 0xbe3d6a86u, 0xbdb3fa2du,
    0x3da404c1u, 0x3e47e127u, 0x3e035962u, 0x3b665110u, 0xbe096e90u, 0xbe3d6a86u, 0xbdb3fa2du, 0x3da404c1u,
    0x3e47e127u, 0x3e035962u, 0x3b665110u, 0xbe096e90u, 0xbe3d6a86u, 0xbdb3fa2du, 0x3da404c1u, 0x3e47e127u,
    0x3e035962u, 0x3b665110u, 0xbe096e90u, 0xbe3d6a86u, 0xbdb3fa2du, 0x3da404c1u, 0x3e47e127u, 0x3e035962u,
    0x3db3f637u, 0x3d65f482u, 0xbd1b67b2u, 0xbdba8dd0u, 0xbdb48aacu, 0xbbd98282u, 0x3da37409u, 0x3db3f637u,
    0x3d65f482u, 0xbd1b67b2u, 0xbdba8dd0u, 0xbdb48aacu, 0xbbd98282u, 0x3da37409u, 0x3db3f637u, 0x3d65f482u,
    0xbd1b67b2u, 0xbdba8dd0u, 0xbdb48aacu, 0xbbd98282u, 0x3da37409u, 0x3db3f637u, 0x3d65f482u, 0xbd1b67b2u,
    0xbdba8dd0u, 0xbdb48aacu, 0xbbd98282u, 0x3da37409u, 0x3db3f637u, 0x3d65f482u, 0xbd1b67b2u, 0xbdba8dd0u,
    0xbdb48aacu, 0xbbd98282u, 0x3da37409u, 0x3db3f637u, 0x3d65f482u, 0xbd1b67b2u, 0xbdba8dd0u, 0xbdb48aacu,
    0xbbd98282u, 0x3da37409u, 0x3db3f637u, 0x3d65f482u, 0xbd1b67b2u, 0xbdba8dd0u, 0xbdb48aacu, 0xbbd98282u,
    0x3da37409u, 0x3db3f637u, 0x3d65f482u, 0xbd1b67b2u, 0xbdba8dd0u, 0xbdb48aacu, 0xbbd98282u, 0x3da37409u,
    0x3db3f637u, 0x3d65f482u, 0xbd1b67b2u, 0xbdba8dd0u, 0xbdb48aacu, 0xbbd98282u, 0x3da37409u, 0x3db3f637u
};

#ifdef GEMMINI_USE_ROCC
/* Reuse the original reference's stages, exported by compiling it with -Dstatic=. */
extern void gemm_nn(int m, int n, int k, const float *a, int lda, const float *b, int ldb,
                    float *c, int ldc);
extern void rmsnorm_rows(float *x, const float *gamma, int rows, int cols, float eps);
extern void rope_rows(float *x, const float *cosv, const float *sinv, int tokens, int heads, int dr);
extern void mla_attn_head(const float *qc, const float *qr, const float *kc, const float *kr,
                          const float *v, float *o, float *scores, const mla_shape *shape, int hi);

_Static_assert(B == 1 && S % DIM == 0 && D % DIM == 0 && Dckv % DIM == 0,
               "FP32 MLA fixture has one batch and whole Gemmini tiles for KV down-projection");
static elem_t x_packed[S][D] row_align(1);
static elem_t wdkv_packed[D][Dckv] row_align(1);
static acc_t ckv_acc[S][Dckv] row_align_acc(1);

static void mla_fixture_rocc(const mla_weights *w, const mla_shape *shape, mla_workspace *ws,
                             uint64_t *kernel_cycles, uint64_t *kernel_instret)
{
    /* The existing fixture uses multiples of 1/16 and 1/32, respectively.
     * Each integer dot is bounded by 64 * 8 * 3. Scaling by 1/512 preserves
     * the original, exactly representable FP32 result.
     */
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < D; ++j) {
            x_packed[i][j] = (elem_t)(X_fp[i * D + j] * 16.0f);
        }
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < Dckv; ++j) {
            wdkv_packed[i][j] = (elem_t)(w->Wdkv[i * Dckv + j] * 32.0f);
        }
    }

    uint64_t t0 = gemmini_rdcycle();
    uint64_t i0 = gemmini_rdinstret();
    tiled_matmul_auto(S, Dckv, D, &x_packed[0][0], &wdkv_packed[0][0], NULL, &ckv_acc[0][0],
                      D, Dckv, Dckv, Dckv,
                      MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                      NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false,
                      false, false, true, false, 0, WS);
    gemmini_fence();
    uint64_t i1 = gemmini_rdinstret();
    uint64_t t1 = gemmini_rdcycle();
    *kernel_cycles = t1 - t0;
    *kernel_instret = i1 - i0;
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < Dckv; ++j) {
            ws->Ckv[i * Dckv + j] = (float)ckv_acc[i][j] * 0x1p-9f;
        }
    }

    rmsnorm_rows(ws->Ckv, w->kv_gamma, S, Dckv, shape->norm_eps);
    gemm_nn(S, H * Dh, Dckv, ws->Ckv, Dckv, w->Wuk, H * Dh, ws->Kc, H * Dh);
    gemm_nn(S, H * Dv, Dckv, ws->Ckv, Dckv, w->Wuv, H * Dv, ws->V, H * Dv);

    gemm_nn(S, Dcq, D, X_fp, D, w->Wdq, Dcq, ws->cq, Dcq);
    rmsnorm_rows(ws->cq, w->q_gamma, S, Dcq, shape->norm_eps);
    gemm_nn(S, H * Dh, Dcq, ws->cq, Dcq, w->Wuq, H * Dh, ws->Qc, H * Dh);
    gemm_nn(S, H * Dr, Dcq, ws->cq, Dcq, w->Wqr, H * Dr, ws->Qr, H * Dr);

    gemm_nn(S, Dr, D, X_fp, D, w->Wkr, Dr, ws->Kr, Dr);
    rope_rows(ws->Qr, Cos_buf, Sin_buf, S, H, Dr);
    rope_rows(ws->Kr, Cos_buf, Sin_buf, S, 1, Dr);
    for (int h = 0; h < H; ++h) {
        mla_attn_head(ws->Qc, ws->Qr, ws->Kc, ws->Kr, ws->V, ws->heads, ws->scores, shape, h);
    }
    gemm_nn(S, D, H * Dv, ws->heads, H * Dv, w->Wo, D, Y_out, D);
}
#endif

int main(void)
{
    int i, t, p, mismatch = 0, nan_or_inf = 0;
    float max_err = 0.0f;
    uint64_t t0, t1, i0, i1;
    mla_shape shape = {B, S, D, Dcq, Dckv, H, Dh, Dr, Dv, 1e-6f, 1.0f / sqrtf((float)(Dh + Dr))};
    mla_weights w = {Wdkv, Wuk, Wuv, Wdq, Wuq, Wqr, Wkr, Wo, Q_gam, KV_gam};
    mla_workspace ws = {Cq, Ckv, Qc, Qr, Kc, Kr, V_buf, Ho_buf, Scores_buf};

    for (i = 0; i < B * S * D; ++i) { X_fp[i] = (float)(i % 17 - 8) * 0.0625f; Y_out[i] = 0.0f; }
    for (i = 0; i < D * Dckv; ++i) Wdkv[i] = (float)(i % 7 - 3) * 0.03125f;
    for (i = 0; i < D * Dcq; ++i) Wdq[i] = (float)(i % 11 - 5) * 0.03125f;
    for (i = 0; i < Dckv * H * Dh; ++i) Wuk[i] = (float)(i % 5 - 2) * 0.03125f;
    for (i = 0; i < Dckv * H * Dv; ++i) Wuv[i] = (float)(i % 7 - 3) * 0.03125f;
    for (i = 0; i < Dcq * H * Dh; ++i) Wuq[i] = (float)(i % 11 - 5) * 0.03125f;
    for (i = 0; i < Dcq * H * Dr; ++i) Wqr[i] = (float)(i % 13 - 6) * 0.03125f;
    for (i = 0; i < D * Dr; ++i) Wkr[i] = (float)(i % 9 - 4) * 0.03125f;
    for (i = 0; i < H * Dv * D; ++i) Wo[i] = (float)(i % 7 - 3) * 0.03125f;
    for (i = 0; i < Dcq; ++i) Q_gam[i] = 1.0f + (float)(i % 3) * 0.125f;
    for (i = 0; i < Dckv; ++i) KV_gam[i] = 1.0f + (float)(i % 5) * 0.0625f;
    for (t = 0; t < B * S; ++t) {
        for (p = 0; p < Dr / 2; ++p) {
            float angle = (float)(t % S) * powf(10000.0f, -(float)(2 * p) / Dr);
            Cos_buf[t * (Dr / 2) + p] = cosf(angle);
            Sin_buf[t * (Dr / 2) + p] = sinf(angle);
        }
    }

    int rc = 0;
#ifdef GEMMINI_USE_ROCC
    uint64_t kernel_cycles, kernel_instret;
    /* Keep conversion of the original FP32 fixture inside the timed operator. */
    __asm__ __volatile__("" : : "r"(X_fp), "r"(Wdkv) : "memory");
    gemmini_flush(0);
#endif
    t0 = gemmini_rdcycle(); i0 = gemmini_rdinstret();
#ifdef GEMMINI_USE_ROCC
    mla_fixture_rocc(&w, &shape, &ws, &kernel_cycles, &kernel_instret);
#else
    rc = mla_fp32(X_fp, &w, &shape, Cos_buf, Sin_buf, &ws, Y_out);
#endif
    __asm__ __volatile__("" : : "r"(Y_out) : "memory");
    i1 = gemmini_rdinstret(); t1 = gemmini_rdcycle();
    if (rc != 0) mismatch++;
    for (i = 0; i < B * S * D; ++i) {
        if (gemmini_check_f32(Y_out[i], gemmini_u32_to_f32(Y_ref_bits[i]), 5e-5f, &max_err, &nan_or_inf))
            mismatch++;
    }
#ifdef GEMMINI_USE_ROCC
    const char *mode = "gemmini_rocc";
    const char *note = "KV down-projection only on Gemmini (exact dyadic INT8); E2E includes conversion, all remaining FP32 stages and output projection";
#else
    const uint64_t kernel_cycles = t1 - t0, kernel_instret = i1 - i0;
    const char *mode = "rocket_scalar";
    const char *note = "same-source ref_c/aihot_fp32/ah28_mla_prefill.c on Rocket RV64GC FPU";
#endif
    return gemmini_emit_report("ah28_mla", mode, "DeepSeek-V2 MLA S16/D64/H4 FP32 (187168 product)",
                               "product", WORK_PROD, kernel_cycles, kernel_instret, t1 - t0, i1 - i0,
                               mismatch, nan_or_inf, gemmini_abs_f32_to_u32_e6(max_err), note);
}
