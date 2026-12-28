#ifndef ACE_GENERATED_STAGE_PROFILE_H
#define ACE_GENERATED_STAGE_PROFILE_H
#include "ace/Runtime/ace_stage_profile.h"
#define ACE_STAGE_PROFILE_SHA256 "1215cf68312dc4aa60daa0263eb6d052bb57c085c3f9360994778f01c2f588a9"
#define ACE_STAGE_PROFILE_MLIR_VERIFIED 1u
#define ACE_STAGE_PROFILE_VERIFIED_MASK 7u
static const ace_compiled_model_profile_t ace_compiled_stage_profile = {
    3u,
    3584u,
    18944u,
    28u,
    4u,
    128u,
    28u,
    15u,
    15u,
    {
        {
            16u, 4u, 8u, 1u, 1u, 1u,
            {
                {33507328ULL, 278528ULL, 528482304ULL, 16384ULL, 1792u, 2u, 4u, 1u, 33507328ULL, 278528ULL, 245760ULL, 1152u, 1u, 1u, 29037038.9227768}, /* qkv */
                {147456ULL, 360448ULL, 3670016ULL, 16384ULL, 16u, 1u, 4u, 1u, 147456ULL, 360448ULL, 8192ULL, 128u, 1u, 0u, 507904.0}, /* attn_kv */
                {26951680ULL, 1261568ULL, 411041792ULL, 0ULL, 896u, 1u, 4u, 1u, 26951680ULL, 1261568ULL, 315392ULL, 3584u, 1u, 1u, 28213248.0}, /* o_proj */
                {410959872ULL, 4489216ULL, 6517948416ULL, 0ULL, 2368u, 2u, 8u, 1u, 410959872ULL, 4489216ULL, 591872ULL, 3584u, 2u, 2u, 276209459.67167205}, /* ffn */
            }
        },
        {
            32u, 4u, 8u, 2u, 1u, 0u,
            {
                {67014656ULL, 557056ULL, 1056964608ULL, 32768ULL, 1792u, 2u, 8u, 2u, 67014656ULL, 557056ULL, 245760ULL, 1152u, 1u, 1u, 58074077.8455536}, /* qkv */
                {294912ULL, 720896ULL, 14680064ULL, 32768ULL, 32u, 1u, 8u, 2u, 294912ULL, 720896ULL, 8192ULL, 128u, 1u, 0u, 1015808.0}, /* attn_kv */
                {53903360ULL, 2523136ULL, 822083584ULL, 0ULL, 896u, 1u, 8u, 2u, 53903360ULL, 2523136ULL, 315392ULL, 3584u, 1u, 1u, 56426496.0}, /* o_proj */
                {423067648ULL, 17498112ULL, 13035896832ULL, 0ULL, 1792u, 2u, 8u, 1u, 414547968ULL, 8978432ULL, 892928ULL, 3584u, 2u, 2u, 289528412.68355596}, /* ffn */
            }
        },
        {
            64u, 4u, 8u, 2u, 1u, 0u,
            {
                {67932160ULL, 1114112ULL, 2113929216ULL, 65536ULL, 1792u, 2u, 8u, 2u, 67932160ULL, 1114112ULL, 434176ULL, 1152u, 1u, 1u, 60316079.778465055}, /* qkv */
                {589824ULL, 1441792ULL, 58720256ULL, 65536ULL, 64u, 1u, 8u, 2u, 589824ULL, 1441792ULL, 16384ULL, 128u, 1u, 0u, 2031616.0}, /* attn_kv */
                {56426496ULL, 5046272ULL, 1644167168ULL, 0ULL, 896u, 1u, 8u, 2u, 56426496ULL, 5046272ULL, 602112ULL, 3584u, 1u, 1u, 61472768.0}, /* o_proj */
                {458162176ULL, 54394880ULL, 26071793664ULL, 0ULL, 896u, 4u, 8u, 1u, 421724160ULL, 17956864ULL, 1413120ULL, 3584u, 2u, 2u, 336839228.79852605}, /* ffn */
            }
        },
    },
    {466092032ULL, 2048ULL, 7u, 8u, 0u}
};
#endif /* ACE_GENERATED_STAGE_PROFILE_H */
