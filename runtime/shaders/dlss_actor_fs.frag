#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// The characters' own motion for DLSS (vk_actor.c, dlss_actor_vs.vert), after Longshot's dlss_actor.frag (GPL-3.0): where
// the draw is what the scene shows (its depth within pc.tolerance float steps of the scene's), the motion from where it
// is now (the pixel, the jitter taken off) to where it was, in render pixels as dlaa_mv.comp writes it (last frame's
// window position minus this frame's), and 0 into DLSS's bias mask there: the pixel's history follows it now.
layout(binding = 0) uniform sampler2D scene_depth;
layout(push_constant) uniform P {
    uint64_t head;
    uint64_t vertices;
    uint64_t indices;
    uint64_t origins[2];
    uint64_t bones[2];
    uint nbones;
    uint stride;
    uint count;
    uint first;
    uint itype;
    int base_vertex;
    uint pos, sets;
    uint joints[2], weights[2];
    uint formats;
    uint tolerance;      // float steps from the scene's depth within which a pixel is the draw's
} pc;
layout(location = 0) in vec4 before;
layout(location = 0) out vec2 motion;
layout(location = 1) out float mask;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint w[]; };

void main() {
    const uint scene = floatBitsToUint(texelFetch(scene_depth, ivec2(gl_FragCoord.xy), 0).r);
    const uint here = floatBitsToUint(gl_FragCoord.z);
    if (max(scene, here) - min(scene, here) > pc.tolerance || before.w <= 1e-6) discard;
    Words h = Words(pc.head);
    const vec2 jit = uintBitsToFloat(uvec2(h.w[32], h.w[33])), size = uintBitsToFloat(uvec2(h.w[34], h.w[35]));
    const vec2 now = gl_FragCoord.xy - jit;
    const vec2 pn = before.xy / before.w;
    const vec2 then = vec2((pn.x * 0.5 + 0.5) * size.x, (0.5 - pn.y * 0.5) * size.y);
    const vec2 px = then - now;
    if (!all(lessThan(abs(px), vec2(16384.0)))) discard;
    motion = px;
    mask = 0.0;
}
