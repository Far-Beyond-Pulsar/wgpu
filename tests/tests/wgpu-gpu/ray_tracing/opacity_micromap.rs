//! Traces a ray through every micro-triangle of a BLAS with opacity micromaps, and checks that
//! only the unknown ones return a candidate.

use std::{iter, mem};

use crate::ray_tracing::acceleration_structure_limits;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;
use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(OPACITY_MICROMAP);
}

#[apply(gpu_test!)]
static OPACITY_MICROMAP: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(acceleration_structure_limits())
            .features(Features::EXPERIMENTAL_RAY_QUERY | Features::EXPERIMENTAL_OPACITY_MICROMAP),
    )
    .run_sync(opacity_micromap);

const TRANSPARENT: u8 = 0;
const OPAQUE: u8 = 1;
const UNKNOWN_TRANSPARENT: u8 = 2;
const UNKNOWN_OPAQUE: u8 = 3;

/// What the shader writes for a ray that goes through `state`.
fn expected(state: u8) -> u32 {
    match state {
        TRANSPARENT => 0,
        OPAQUE => 256,
        _ => 1,
    }
}

/// A micromap entry whose states are not the same in any two parts of a triangle.
fn states(level: u16, format: OpacityMicromapFormat, seed: u32) -> Vec<u8> {
    let mut x = seed;
    let count = match format {
        OpacityMicromapFormat::TwoState => 2,
        OpacityMicromapFormat::FourState => 4,
    };
    iter::repeat_with(|| {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        ((x >> 16) % count) as u8
    })
    .take(1 << (2 * level))
    .collect()
}

fn push_entry(
    micromaps: &mut Vec<OpacityMicromapTriangle>,
    data: &mut Vec<u8>,
    format: OpacityMicromapFormat,
    states: &[u8],
) {
    let bits = match format {
        OpacityMicromapFormat::TwoState => 1,
        OpacityMicromapFormat::FourState => 2,
    };
    micromaps.push(OpacityMicromapTriangle {
        data_offset: data.len() as u32,
        subdivision_level: states.len().ilog(4) as u16,
        format,
    });
    data.extend(states.chunks(8 / bits).map(|states| {
        states
            .iter()
            .enumerate()
            .fold(0, |byte, (i, state)| byte | state << (i * bits))
    }));
}

/// The micro-triangles of `triangle` in storage order.
fn split(triangle: [[f32; 3]; 3], level: usize) -> Vec<[[f32; 3]; 3]> {
    (0..level).fold(vec![triangle], |parts, _| {
        parts
            .into_iter()
            .flat_map(OpacityMicromapTriangle::split)
            .collect()
    })
}

fn opacity_micromap(ctx: TestingContext) {
    use OpacityMicromapFormat::{FourState, TwoState};

    let entries = [
        (FourState, states(2, FourState, 1)),
        (TwoState, states(3, TwoState, 2)),
        (FourState, vec![UNKNOWN_OPAQUE]),
        (FourState, states(4, FourState, 3)),
    ];
    let (mut micromaps, mut data) = (Vec::new(), Vec::new());
    for (format, states) in &entries {
        push_entry(&mut micromaps, &mut data, *format, states);
    }

    // The first geometry has opacity, the second does not, the third has no micromap entries.
    let first = [
        3,
        BlasTriangleOpacity::ALL_TRANSPARENT,
        0,
        BlasTriangleOpacity::ALL_OPAQUE,
        1,
        0,
        BlasTriangleOpacity::ALL_UNKNOWN_TRANSPARENT,
        2,
        BlasTriangleOpacity::ALL_UNKNOWN_OPAQUE,
    ];
    let third = [
        BlasTriangleOpacity::ALL_OPAQUE,
        BlasTriangleOpacity::ALL_TRANSPARENT,
    ];
    let state_of = |index: i32| match index {
        BlasTriangleOpacity::ALL_TRANSPARENT => vec![TRANSPARENT],
        BlasTriangleOpacity::ALL_OPAQUE => vec![OPAQUE],
        BlasTriangleOpacity::ALL_UNKNOWN_TRANSPARENT => vec![UNKNOWN_TRANSPARENT],
        BlasTriangleOpacity::ALL_UNKNOWN_OPAQUE => vec![UNKNOWN_OPAQUE],
        index => entries[index as usize].1.clone(),
    };
    let triangle_states: Vec<Vec<u8>> = first
        .iter()
        .map(|&index| state_of(index))
        .chain([vec![UNKNOWN_OPAQUE]])
        .chain(third.iter().map(|&index| state_of(index)))
        .collect();
    let geometry_triangles = [first.len(), 1, third.len()];

    let triangles: Vec<[[f32; 3]; 3]> = (0..triangle_states.len())
        .map(|i| {
            let x = 10.0 * i as f32;
            [[x, 0.0, 1.0], [x + 8.0, 1.0, 1.0], [x + 2.0, 7.0, 1.0]]
        })
        .collect();
    let (mut origins, mut expected_results) = (Vec::new(), Vec::new());
    for (triangle, states) in triangles.iter().zip(&triangle_states) {
        let level = states.len().ilog(4) as usize;
        for ([a, b, c], &state) in split(*triangle, level).iter().zip(states) {
            origins.push([
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                0.0,
                0.0,
            ]);
            expected_results.push(expected(state));
        }
    }

    let vertices = ctx.device.create_buffer_init(&BufferInitDescriptor {
        label: Some("vertices"),
        contents: bytemuck::cast_slice(&triangles),
        usage: BufferUsages::BLAS_INPUT,
    });
    let sizes = geometry_triangles.map(|triangles| BlasTriangleGeometrySizeDescriptor {
        vertex_format: VertexFormat::Float32x3,
        vertex_count: 3 * triangles as u32,
        index_format: None,
        index_count: None,
        flags: AccelerationStructureGeometryFlags::empty(),
    });
    let blas = ctx.device.create_blas_with_opacity(
        &CreateBlasDescriptor {
            label: Some("BLAS with opacity"),
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE
                | AccelerationStructureFlags::ALLOW_COMPACTION,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: sizes.to_vec(),
        },
        &[
            Some(BlasTriangleOpacity {
                micromaps: &micromaps,
                data: &data,
                indices: &first,
            }),
            None,
            Some(BlasTriangleOpacity {
                micromaps: &[],
                data: &[],
                indices: &third,
            }),
        ],
    );
    let mut first_vertex = 0;
    let geometries = sizes
        .iter()
        .map(|size| {
            let geometry = BlasTriangleGeometry {
                size,
                vertex_buffer: &vertices,
                first_vertex,
                vertex_stride: mem::size_of::<[f32; 3]>() as BufferAddress,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            };
            first_vertex += size.vertex_count;
            geometry
        })
        .collect();
    let entry = BlasBuildEntry {
        blas: &blas,
        geometry: BlasGeometries::TriangleGeometries(geometries),
    };

    // The second build does all of the first again.
    for build in 0..2 {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([&entry], []);
        ctx.queue.submit([encoder.finish()]);
        let results = trace(&ctx, &blas, &origins);
        assert_eq!(results, expected_results, "build {build}");
    }

    blas.prepare_compaction_async(|result| result.unwrap());
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
    let compacted = ctx.queue.compact_blas(&blas);
    drop(entry);
    drop(blas);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
    let results = trace(&ctx, &compacted, &origins);
    assert_eq!(results, expected_results, "compacted");
}

fn trace(ctx: &TestingContext, blas: &Blas, origins: &[[f32; 4]]) -> Vec<u32> {
    let mut tlas = ctx.device.create_tlas(&CreateTlasDescriptor {
        label: Some("TLAS"),
        max_instances: 1,
        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: AccelerationStructureUpdateMode::Build,
    });
    tlas[0] = Some(TlasInstance::from_blas_untransformed(blas));

    let shader = ctx
        .device
        .create_shader_module(include_wgsl!("opacity_micromap.wgsl"));
    let pipeline = ctx
        .device
        .create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("trace"),
            layout: None,
            module: &shader,
            entry_point: Some("trace"),
            compilation_options: Default::default(),
            cache: None,
        });
    let origins_buffer = ctx.device.create_buffer_init(&BufferInitDescriptor {
        label: Some("origins"),
        contents: bytemuck::cast_slice(origins),
        usage: BufferUsages::STORAGE,
    });
    let size = mem::size_of_val(origins) as BufferAddress / 4;
    let results = ctx.device.create_buffer(&BufferDescriptor {
        label: Some("results"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = ctx.device.create_buffer(&BufferDescriptor {
        label: Some("results readback"),
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: tlas.as_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: origins_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 2,
                resource: results.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.build_acceleration_structures([], [&tlas]);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(origins.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&results, 0, &readback, 0, size);
    ctx.queue.submit([encoder.finish()]);

    readback.slice(..).map_async(MapMode::Read, Result::unwrap);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
    let view = readback.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&view).to_vec()
}
