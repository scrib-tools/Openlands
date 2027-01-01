import bevy_pbr::render::pbr_functions::calculate_tbn_mikktspace;
import bevy_render::maths::affine3_to_square;
import package::scene::ray_cone::{ray_cone_texture_lod, TEXTURE_LOD_MIP_0};

enable wgpu_ray_query;
enable wgpu_binding_array;

struct InstanceGeometryIds {
    vertex_buffer_id: u32,
    vertex_buffer_offset: u32,
    index_buffer_id: u32,
    index_buffer_offset: u32,
    triangle_count: u32,
}

struct VertexBuffer { vertices: array<PackedVertex> }

struct IndexBuffer { indices: array<u32> }

struct PackedVertex {
    a: vec4<f32>,
    b: vec4<f32>,
    tangent: vec4<f32>,
}

struct Vertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    tangent: vec4<f32>,
}

fn unpack_vertex(packed: PackedVertex) -> Vertex {
    var vertex: Vertex;
    vertex.position = packed.a.xyz;
    vertex.normal = vec3(packed.a.w, packed.b.xy);
    vertex.uv = packed.b.zw;
    vertex.tangent = packed.tangent;
    return vertex;
}

struct Material {
    normal_map_texture_id: u32,
    base_color_texture_id: u32,
    emissive_texture_id: u32,
    metallic_roughness_texture_id: u32,

    base_color: vec3<f32>,
    perceptual_roughness: f32,

    emissive: vec3<f32>,
    metallic: f32,

    reflectance: f32,
    // openlands patch (own + Renzora 0568699 / Bevy #25996): bit 0 = double_sided, bit 1 = flip_normal_map_y, bit 2 = alpha_mask
    flags: u32,
    uv_translation: vec2<f32>,

    uv_transform: mat2x2<f32>,

    alpha: f32,
    alpha_cutoff: f32,
    normal_map_scale: f32,
    _padding: f32,
}

const TEXTURE_MAP_NONE = 0xFFFFFFFFu;
const MATERIAL_FLAG_DOUBLE_SIDED = 1u;
const MATERIAL_FLAG_FLIP_NORMAL_MAP_Y = 2u;
const MATERIAL_FLAG_ALPHA_MASK = 4u;

const MIRROR_ROUGHNESS_THRESHOLD = 0.001f;

struct LightSource {
    kind: u32, // 1 bit for kind, 31 bits for extra data
    id: u32,
}

const LIGHT_SOURCE_KIND_EMISSIVE_MESH = 0u;
const LIGHT_SOURCE_KIND_DIRECTIONAL = 1u;

struct DirectionalLight {
    direction_to_light: vec3<f32>,
    cos_theta_max: f32,
    luminance: vec3<f32>,
    inverse_pdf: f32,
}

struct EnvironmentMapLight {
    light_from_world: mat3x3<f32>,
    intensity: f32,
}

const LIGHT_NOT_PRESENT_THIS_FRAME = 0xFFFFFFFFu;

@group(0) @binding(0) var<storage> vertex_buffers: binding_array<VertexBuffer>;
@group(0) @binding(1) var<storage> index_buffers: binding_array<IndexBuffer>;
@group(0) @binding(2) var textures: binding_array<texture_2d<f32>>;
@group(0) @binding(3) var samplers: binding_array<sampler>;
@group(0) @binding(4) var<storage> materials: array<Material>;
@group(0) @binding(5) var tlas: acceleration_structure;
@group(0) @binding(6) var previous_frame_tlas: acceleration_structure;
@group(0) @binding(7) var<storage> transforms: array<mat3x4<f32>>;
@group(0) @binding(8) var<storage> previous_frame_transforms: array<mat3x4<f32>>;
@group(0) @binding(9) var<storage> geometry_ids: array<InstanceGeometryIds>;
@group(0) @binding(10) var<storage> material_ids: array<u32>;
@group(0) @binding(11) var<storage> light_sources: array<LightSource>;
@group(0) @binding(12) var<storage> directional_lights: array<DirectionalLight>;
@group(0) @binding(13) var<storage> previous_frame_light_id_translations: array<u32>;
@group(0) @binding(14) var brdf_dfg_lut: texture_2d<f32>;
@group(0) @binding(15) var brdf_dfg_lut_sampler: sampler;
@group(0) @binding(16) var environment_map: texture_cube<f32>;
@group(0) @binding(17) var environment_map_sampler: sampler;
@group(0) @binding(18) var<storage> environment_map_light: EnvironmentMapLight;

const RAY_T_MIN = 0.001f;
const RAY_T_MAX = 100000.0f;

const RAY_NO_CULL = 0xFFu;

// Lightweight UV+alpha-only candidate test for non-opaque BLAS triangles (Renzora / Bevy #25996,
// optimised to avoid full normal/tangent/transform resolution on rejected transparent texels).
fn passes_alpha_test(candidate: RayIntersection) -> bool {
    let instance_id = candidate.instance_custom_data;
    let material = materials[material_ids[instance_id]];
    if (material.flags & MATERIAL_FLAG_ALPHA_MASK) == 0u {
        return true;
    }
    let barycentrics = vec3(1.0 - candidate.barycentrics.x - candidate.barycentrics.y, candidate.barycentrics);
    let geom = geometry_ids[instance_id];
    let index_buffer = &index_buffers[geom.index_buffer_id].indices;
    let vertex_buffer = &vertex_buffers[geom.vertex_buffer_id].vertices;
    let indices_i = (candidate.primitive_index * 3u) + vec3(0u, 1u, 2u) + geom.index_buffer_offset;
    let indices = vec3((*index_buffer)[indices_i.x], (*index_buffer)[indices_i.y], (*index_buffer)[indices_i.z]) + geom.vertex_buffer_offset;
    let uv0 = (*vertex_buffer)[indices.x].b.zw;
    let uv1 = (*vertex_buffer)[indices.y].b.zw;
    let uv2 = (*vertex_buffer)[indices.z].b.zw;
    let mesh_uv = mat3x2(uv0, uv1, uv2) * barycentrics;
    let uv = material.uv_transform * mesh_uv + material.uv_translation;
    var alpha = material.alpha;
    if material.base_color_texture_id != TEXTURE_MAP_NONE {
        alpha *= textureSampleLevel(textures[material.base_color_texture_id], samplers[material.base_color_texture_id], uv, 0.0).a;
    }
    return alpha >= material.alpha_cutoff;
}

fn trace_ray(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, RAY_NO_CULL, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, ray);
    let terminate_on_first_hit = (ray_flag & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0u;
    while rayQueryProceed(&rq) {
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if passes_alpha_test(candidate) {
            rayQueryConfirmIntersection(&rq);
            if terminate_on_first_hit {
                rayQueryTerminate(&rq);
                break;
            }
        }
    }
    return rayQueryGetCommittedIntersection(&rq);
}

fn trace_ray_previous_frame(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, RAY_NO_CULL, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, previous_frame_tlas, ray);
    let terminate_on_first_hit = (ray_flag & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0u;
    while rayQueryProceed(&rq) {
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if passes_alpha_test(candidate) {
            rayQueryConfirmIntersection(&rq);
            if terminate_on_first_hit {
                rayQueryTerminate(&rq);
                break;
            }
        }
    }
    return rayQueryGetCommittedIntersection(&rq);
}

fn sample_texture(id: u32, uv: vec2<f32>, texture_lod: f32) -> vec4<f32> {
    if texture_lod <= TEXTURE_LOD_MIP_0 {
        return textureSampleLevel(textures[id], samplers[id], uv, 0.0);
    }
    // Ray Tracing Gems chapter 20, equation 34
    let size = vec2<f32>(textureDimensions(textures[id]));
    let mip = max(texture_lod + 0.5 * log2(size.x * size.y), 0.0);
    return textureSampleLevel(textures[id], samplers[id], uv, mip);
}

fn normalize_or_zero(v: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    return select(vec3(0.0), v * inverseSqrt(len_sq), len_sq > 1e-24);
}

struct ResolvedMaterial {
    base_color: vec3<f32>,
    emissive: vec3<f32>,
    reflectance: f32,
    perceptual_roughness: f32,
    roughness: f32,
    metallic: f32,
    double_sided: bool,
}

struct ResolvedRayHitFull {
    world_position: vec3<f32>,
    previous_frame_world_position: vec3<f32>,
    world_normal: vec3<f32>,
    geometric_world_normal: vec3<f32>,
    world_tangent: vec4<f32>,
    uv: vec2<f32>,
    triangle_area: f32,
    triangle_count: u32,
    material: ResolvedMaterial,
}

fn resolve_material(material: Material, uv: vec2<f32>, texture_lod: f32) -> ResolvedMaterial {
    var m: ResolvedMaterial;

    m.base_color = material.base_color.rgb;
    if material.base_color_texture_id != TEXTURE_MAP_NONE {
        m.base_color *= sample_texture(material.base_color_texture_id, uv, texture_lod).rgb;
    }

    m.emissive = material.emissive.rgb;
    if material.emissive_texture_id != TEXTURE_MAP_NONE {
        m.emissive *= sample_texture(material.emissive_texture_id, uv, texture_lod).rgb;
    }

    m.reflectance = material.reflectance;

    m.perceptual_roughness = material.perceptual_roughness;
    m.metallic = material.metallic;
    if material.metallic_roughness_texture_id != TEXTURE_MAP_NONE {
        let metallic_roughness = sample_texture(material.metallic_roughness_texture_id, uv, texture_lod).rgb;
        m.perceptual_roughness *= metallic_roughness.g;
        m.metallic *= metallic_roughness.b;
    }

    m.roughness = m.perceptual_roughness * m.perceptual_roughness;
    m.double_sided = (material.flags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;

    return m;
}

fn resolve_ray_hit_full(ray_hit: RayIntersection) -> ResolvedRayHitFull {
    return resolve_ray_hit_full_lod(ray_hit, vec3(0.0), 0.0);
}

fn resolve_ray_hit_full_lod(ray_hit: RayIntersection, wo: vec3<f32>, ray_cone_width: f32) -> ResolvedRayHitFull {
    let barycentrics = vec3(1.0 - ray_hit.barycentrics.x - ray_hit.barycentrics.y, ray_hit.barycentrics);
    return resolve_triangle_data_full_lod(ray_hit.instance_custom_data, ray_hit.primitive_index, barycentrics, wo, ray_cone_width);
}

fn load_vertices(instance_geometry_ids: InstanceGeometryIds, triangle_id: u32) -> array<Vertex, 3> {
    let index_buffer = &index_buffers[instance_geometry_ids.index_buffer_id].indices;
    let vertex_buffer = &vertex_buffers[instance_geometry_ids.vertex_buffer_id].vertices;

    let indices_i = (triangle_id * 3u) + vec3(0u, 1u, 2u) + instance_geometry_ids.index_buffer_offset;
    let indices = vec3((*index_buffer)[indices_i.x], (*index_buffer)[indices_i.y], (*index_buffer)[indices_i.z]) + instance_geometry_ids.vertex_buffer_offset;

    return array<Vertex, 3>(
        unpack_vertex((*vertex_buffer)[indices.x]),
        unpack_vertex((*vertex_buffer)[indices.y]),
        unpack_vertex((*vertex_buffer)[indices.z])
    );
}

fn transform_positions(transform: mat4x4<f32>, vertices: array<Vertex, 3>) -> array<vec3<f32>, 3> {
    return array<vec3<f32>, 3>(
        (transform * vec4(vertices[0].position, 1.0)).xyz,
        (transform * vec4(vertices[1].position, 1.0)).xyz,
        (transform * vec4(vertices[2].position, 1.0)).xyz
    );
}

fn resolve_triangle_data_full(instance_id: u32, triangle_id: u32, barycentrics: vec3<f32>) -> ResolvedRayHitFull {
    return resolve_triangle_data_full_lod(instance_id, triangle_id, barycentrics, vec3(0.0), 0.0);
}

fn resolve_triangle_data_full_lod(
    instance_id: u32,
    triangle_id: u32,
    barycentrics: vec3<f32>,
    wo: vec3<f32>,
    ray_cone_width: f32,
) -> ResolvedRayHitFull {
    let material_id = material_ids[instance_id];
    let material = materials[material_id];

    let transform = affine3_to_square(transforms[instance_id]);
    let previous_frame_transform = affine3_to_square(previous_frame_transforms[instance_id]);

    let instance_geometry_ids = geometry_ids[instance_id];
    let vertices = load_vertices(instance_geometry_ids, triangle_id);

    let world_vertices = transform_positions(transform, vertices);
    let world_position = mat3x3(world_vertices[0], world_vertices[1], world_vertices[2]) * barycentrics;

    let previous_frame_world_vertices = transform_positions(previous_frame_transform, vertices);
    let previous_frame_world_position = mat3x3(previous_frame_world_vertices[0], previous_frame_world_vertices[1], previous_frame_world_vertices[2]) * barycentrics;

    let mesh_uv = mat3x2(vertices[0].uv, vertices[1].uv, vertices[2].uv) * barycentrics;
    let uv = material.uv_transform * mesh_uv + material.uv_translation;

    let uvs = array<vec2<f32>, 3>(vertices[0].uv, vertices[1].uv, vertices[2].uv);
    var texture_lod = ray_cone_texture_lod(world_vertices, uvs, wo, ray_cone_width);
    if texture_lod > TEXTURE_LOD_MIP_0 {
        let uv_det = abs(determinant(material.uv_transform));
        if uv_det > 1e-12 {
            texture_lod += 0.5 * log2(uv_det);
        }
    }

    let transform_3x3 = mat3x3(transform[0].xyz, transform[1].xyz, transform[2].xyz);

    let cofactor = mat3x3(cross(transform_3x3[1], transform_3x3[2]), cross(transform_3x3[2], transform_3x3[0]), cross(transform_3x3[0], transform_3x3[1]));
    let determinant = dot(transform_3x3[0], cofactor[0]);
    let determinant_sign = select(sign(determinant), 1.0, determinant == 0.0);

    let local_tangent = mat3x3(
        normalize_or_zero(vertices[0].tangent.xyz),
        normalize_or_zero(vertices[1].tangent.xyz),
        normalize_or_zero(vertices[2].tangent.xyz),
    ) * barycentrics;
    let world_tangent = vec4(normalize_or_zero(transform_3x3 * local_tangent), vertices[0].tangent.w * determinant_sign);

    let local_normal = mat3x3(
        normalize_or_zero(vertices[0].normal),
        normalize_or_zero(vertices[1].normal),
        normalize_or_zero(vertices[2].normal),
    ) * barycentrics;
    var world_normal = normalize_or_zero(determinant_sign * (cofactor * local_normal));

    let geometric_world_normal = world_normal;
    if material.normal_map_texture_id != TEXTURE_MAP_NONE {
        let TBN = calculate_tbn_mikktspace(world_normal, world_tangent);
        let T = TBN[0];
        let B = TBN[1];
        let N = TBN[2];
        var Nt = sample_texture(material.normal_map_texture_id, uv, texture_lod).rgb * 2.0 - 1.0;
        if (material.flags & MATERIAL_FLAG_FLIP_NORMAL_MAP_Y) != 0u {
            Nt.y = -Nt.y;
        }
        Nt = vec3(Nt.xy * material.normal_map_scale, 0.0);
        Nt.z = sqrt(max(1.0 - dot(Nt.xy, Nt.xy), 0.0)); // Reconstruct Z to support two-channel normal maps
        world_normal = normalize(Nt.x * T + Nt.y * B + Nt.z * N);
    }

    let triangle_edge0 = world_vertices[0] - world_vertices[1];
    let triangle_edge1 = world_vertices[0] - world_vertices[2];
    let triangle_area = length(cross(triangle_edge0, triangle_edge1)) / 2.0;

    let resolved_material = resolve_material(material, uv, texture_lod);

    return ResolvedRayHitFull(
        world_position,
        previous_frame_world_position,
        world_normal,
        geometric_world_normal,
        world_tangent,
        uv,
        triangle_area,
        instance_geometry_ids.triangle_count,
        resolved_material,
    );
}
