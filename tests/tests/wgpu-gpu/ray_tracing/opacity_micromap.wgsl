enable wgpu_ray_query;

@group(0) @binding(0)
var acc_struct: acceleration_structure;

// Ray origins; every ray points along +z.
@group(0) @binding(1)
var<storage, read> origins: array<vec4<f32>>;

// How many candidates the ray from the same origin returned, plus 256 if it committed a hit.
@group(0) @binding(2)
var<storage, read_write> results: array<u32>;

@workgroup_size(1)
@compute
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    var rq: ray_query;
    rayQueryInitialize(&rq, acc_struct, RayDesc(0u, 0xFFu, 0.001, 100.0, origins[id.x].xyz, vec3f(0.0, 0.0, 1.0)));
    var candidates = 0u;
    while (rayQueryProceed(&rq)) {
        candidates += 1u;
    }
    let intersection = rayQueryGetCommittedIntersection(&rq);
    results[id.x] = candidates + select(0u, 256u, intersection.kind == RAY_QUERY_INTERSECTION_TRIANGLE);
}
