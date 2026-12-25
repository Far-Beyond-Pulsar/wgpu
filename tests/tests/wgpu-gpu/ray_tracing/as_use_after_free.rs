use crate::ray_tracing::{acceleration_structure_limits, AsBuildContext};
use std::{iter, mem, time::Duration};
use wgpu::{
    include_wgsl,
    util::{BufferInitDescriptor, DeviceExt},
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, BindGroupDescriptor, BindGroupEntry, BindingResource,
    BlasBuildEntry, BlasGeometries, BlasGeometrySizeDescriptors, BlasTriangleGeometry,
    BlasTriangleGeometrySizeDescriptor, BufferAddress, BufferDescriptor, BufferUsages,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipelineDescriptor,
    CreateBlasDescriptor, CreateTlasDescriptor, PollType, TlasInstance, VertexFormat,
};
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, TestParameters, TestingContext};

pub fn all_tests(tests: &mut Vec<wgpu_test::GpuTestInitializer>) {
    tests.push(ACCELERATION_STRUCTURE_USE_AFTER_FREE);
    tests.push(BLAS_REPLACED_WHILE_TRACED);
    tests.push(BLAS_REPLACED_WHEN_IDLE);
}

fn required_features() -> wgpu::Features {
    wgpu::Features::EXPERIMENTAL_RAY_QUERY
}

/// This test creates a blas, puts a reference to it in a tlas instance inside a tlas package,
/// drops the blas, and ensures it gets kept alive by the tlas instance. Then it uses the built
/// package in a bindgroup, drops it, and checks that it is kept alive by the bindgroup by
/// executing a shader using that bindgroup.
fn acceleration_structure_use_after_free(ctx: TestingContext) {
    // Dummy vertex buffer.
    let vertices = ctx.device.create_buffer_init(&BufferInitDescriptor {
        label: None,
        contents: &[0; mem::size_of::<[[f32; 3]; 3]>()],
        usage: BufferUsages::BLAS_INPUT,
    });

    // Create a BLAS with a single triangle.
    let blas_size = BlasTriangleGeometrySizeDescriptor {
        vertex_format: VertexFormat::Float32x3,
        vertex_count: 3,
        index_format: None,
        index_count: None,
        flags: AccelerationStructureGeometryFlags::empty(),
    };

    let blas = ctx.device.create_blas(
        &CreateBlasDescriptor {
            label: Some("blas use after free"),
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![blas_size.clone()],
        },
    );
    // Create the TLAS
    let mut tlas = ctx.device.create_tlas(&CreateTlasDescriptor {
        label: Some("tlas use after free"),
        max_instances: 1,
        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: AccelerationStructureUpdateMode::Build,
    });

    tlas[0] = Some(TlasInstance::from_blas_untransformed(&blas));

    // Actually build the BLAS.
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.build_acceleration_structures(
        iter::once(&BlasBuildEntry {
            blas: &blas,
            geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                size: &blas_size,
                vertex_buffer: &vertices,
                first_vertex: 0,
                vertex_stride: mem::size_of::<[f32; 3]>() as BufferAddress,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }),
        iter::empty(),
    );
    ctx.queue.submit(Some(encoder.finish()));

    // Drop the blas and ensure that if it was going to die, it is dead.
    drop(blas);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();

    // build the tlas package to ensure the blas is dropped
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.build_acceleration_structures(iter::empty(), iter::once(&tlas));
    ctx.queue.submit(Some(encoder.finish()));

    // Create a compute shader that uses an AS.
    let shader = ctx
        .device
        .create_shader_module(include_wgsl!("shader.wgsl"));
    let compute_pipeline = ctx
        .device
        .create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("basic_usage"),
            compilation_options: Default::default(),
            cache: None,
        });

    let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &compute_pipeline.get_bind_group_layout(0),
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::AccelerationStructure(&tlas),
        }],
    });

    // Drop the TLAS package and ensure that if it was going to die, it is dead.
    drop(tlas);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();

    // Run the pass with the bind group that references the TLAS package.
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&compute_pipeline);
        pass.set_bind_group(0, Some(&bind_group), &[]);
        pass.dispatch_workgroups(1, 1, 1)
    }
    ctx.queue.submit(Some(encoder.finish()));
}

#[apply(gpu_test!)]
static ACCELERATION_STRUCTURE_USE_AFTER_FREE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(acceleration_structure_limits())
            .features(required_features()),
    )
    .run_sync(acceleration_structure_use_after_free);

/// A submission traces a TLAS it did not build. While it runs, the TLAS is built again with
/// another BLAS and the first one is dropped: it must live until the trace is done.
fn blas_replaced_while_traced(ctx: TestingContext) {
    let mut old = AsBuildContext::new(
        &ctx,
        AccelerationStructureFlags::empty(),
        AccelerationStructureFlags::empty(),
    );
    let new = AsBuildContext::new(
        &ctx,
        AccelerationStructureFlags::empty(),
        AccelerationStructureFlags::empty(),
    );
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.build_acceleration_structures(
        [&old.blas_build_entry(), &new.blas_build_entry()],
        [&old.tlas],
    );
    ctx.queue.submit([encoder.finish()]);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();

    let out = ctx.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 256,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let shader = ctx
        .device
        .create_shader_module(include_wgsl!("shader.wgsl"));
    let pipeline = ctx
        .device
        .create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("trace_for_long"),
            compilation_options: Default::default(),
            cache: None,
        });
    let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::AccelerationStructure(&old.tlas),
            },
            BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(64, 64, 1);
    }
    let trace = ctx.queue.submit([encoder.finish()]);

    let memory = || {
        ctx.device
            .get_internal_counters()
            .hal
            .acceleration_structure_memory
            .read()
    };
    let before = memory();
    old.tlas[0] = Some(TlasInstance::from_blas_untransformed(&new.blas));
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.build_acceleration_structures([], [&old.tlas]);
    drop(old.blas);
    ctx.queue.submit([encoder.finish()]);

    let after = memory();
    // Asked after reading the counter: if the trace runs now, it ran then.
    let done = ctx.device.poll(PollType::Wait {
        submission_index: trace,
        timeout: Some(Duration::ZERO),
    });
    assert!(
        after == before || done.is_ok(),
        "the BLAS was freed while a submission traced it"
    );

    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
    // Metal and noop count no memory.
    assert!(before == 0 || memory() < before, "the BLAS was never freed");
}

/// With nothing in flight, a TLAS built again frees the BLAS that only it held during the submit.
fn blas_replaced_when_idle(ctx: TestingContext) {
    let empty = AccelerationStructureFlags::empty();
    let mut old = AsBuildContext::new(&ctx, empty, empty);
    let new = AsBuildContext::new(&ctx, empty, empty);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.build_acceleration_structures(
        [&old.blas_build_entry(), &new.blas_build_entry()],
        [&old.tlas],
    );
    ctx.queue.submit([encoder.finish()]);

    old.tlas[0] = Some(TlasInstance::from_blas_untransformed(&new.blas));
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.build_acceleration_structures([], [&old.tlas]);
    drop(old.blas);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
    ctx.queue.submit([encoder.finish()]);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();
}

#[apply(gpu_test!)]
static BLAS_REPLACED_WHILE_TRACED: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(acceleration_structure_limits())
            .features(required_features()),
    )
    .run_sync(blas_replaced_while_traced);

#[apply(gpu_test!)]
static BLAS_REPLACED_WHEN_IDLE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(acceleration_structure_limits())
            .features(required_features()),
    )
    .run_sync(blas_replaced_when_idle);
