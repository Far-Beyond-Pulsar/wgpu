use wgpu::*;
use wgpu_test::{fail, valid};

fn device(features: Features) -> (Device, Queue) {
    Device::noop(&DeviceDescriptor {
        required_features: Features::EXPERIMENTAL_RAY_QUERY | features,
        required_limits: Limits::default().using_minimum_supported_acceleration_structure_values(),
        // SAFETY: The noop backend runs nothing.
        experimental_features: unsafe { ExperimentalFeatures::enabled() },
        ..Default::default()
    })
}

const TWO_TRIANGLES: u32 = 6;

fn create(
    device: &Device,
    flags: AccelerationStructureFlags,
    opacity: &[Option<BlasTriangleOpacity<'_>>],
) -> Blas {
    device.create_blas_with_opacity(
        &CreateBlasDescriptor {
            label: None,
            flags,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![BlasTriangleGeometrySizeDescriptor {
                vertex_format: VertexFormat::Float32x3,
                vertex_count: 4,
                index_format: Some(IndexFormat::Uint16),
                index_count: Some(TWO_TRIANGLES),
                flags: AccelerationStructureGeometryFlags::empty(),
            }],
        },
        opacity,
    )
}

/// 16 states of two bits, from byte 1.
const MICROMAP: OpacityMicromapTriangle = OpacityMicromapTriangle {
    data_offset: 1,
    subdivision_level: 2,
    format: OpacityMicromapFormat::FourState,
};

const OPACITY: BlasTriangleOpacity<'_> = BlasTriangleOpacity {
    micromaps: &[MICROMAP],
    data: &[0; 5],
    indices: &[0, BlasTriangleOpacity::ALL_UNKNOWN_OPAQUE],
};

#[test]
fn opacity_that_fits_the_geometry_is_valid() {
    let (device, _queue) = device(Features::EXPERIMENTAL_OPACITY_MICROMAP);
    let flags = AccelerationStructureFlags::ALLOW_COMPACTION;
    valid(&device, || create(&device, flags, &[Some(OPACITY)]));
    valid(&device, || create(&device, flags, &[None]));
    valid(&device, || create(&device, flags, &[]));
}

#[test]
fn opacity_requires_its_feature() {
    let (device, _queue) = device(Features::empty());
    let flags = AccelerationStructureFlags::empty();
    valid(&device, || create(&device, flags, &[None]));
    fail(
        &device,
        || create(&device, flags, &[Some(OPACITY)]),
        Some("EXPERIMENTAL_OPACITY_MICROMAP"),
    );
}

#[test]
fn opacity_that_does_not_fit_the_geometry_is_rejected() {
    let (device, _queue) = device(Features::EXPERIMENTAL_OPACITY_MICROMAP);
    let none = AccelerationStructureFlags::empty();
    let rejected = |flags, opacity: &[Option<BlasTriangleOpacity<'_>>], message: &str| {
        fail(&device, || create(&device, flags, opacity), Some(message));
    };

    rejected(
        AccelerationStructureFlags::ALLOW_UPDATE,
        &[Some(OPACITY)],
        "`AccelerationStructureFlags::ALLOW_UPDATE`",
    );
    rejected(
        none,
        &[Some(OPACITY), None],
        "has 1 triangle geometries, but opacity was given for 2",
    );
    rejected(
        none,
        &[Some(BlasTriangleOpacity {
            indices: &[0],
            ..OPACITY
        })],
        "has 2 triangles, but its opacity has 1 indices",
    );
    for index in [1, -5, i32::MIN] {
        rejected(
            none,
            &[Some(BlasTriangleOpacity {
                indices: &[0, index],
                ..OPACITY
            })],
            &format!("opacity index {index} of geometry 0"),
        );
    }
    rejected(
        none,
        &[Some(BlasTriangleOpacity {
            data: &[0; 4],
            ..OPACITY
        })],
        "takes 4 B from offset 1",
    );
    rejected(
        none,
        &[Some(BlasTriangleOpacity {
            micromaps: &[OpacityMicromapTriangle {
                data_offset: u32::MAX,
                ..MICROMAP
            }],
            ..OPACITY
        })],
        "takes 4 B from offset 4294967295",
    );
    rejected(
        none,
        &[Some(BlasTriangleOpacity {
            micromaps: &[OpacityMicromapTriangle {
                subdivision_level: MAX_OPACITY_MICROMAP_SUBDIVISION_LEVEL + 1,
                ..MICROMAP
            }],
            ..OPACITY
        })],
        "subdivision level 13",
    );
}

#[test]
fn a_build_has_a_triangle_for_each_opacity_index() {
    let (device, _queue) = device(Features::EXPERIMENTAL_OPACITY_MICROMAP);
    let blas = create(
        &device,
        AccelerationStructureFlags::empty(),
        &[Some(OPACITY)],
    );
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 64,
        usage: BufferUsages::BLAS_INPUT,
        mapped_at_creation: false,
    });
    let build = |index_count| {
        let size = BlasTriangleGeometrySizeDescriptor {
            vertex_format: VertexFormat::Float32x3,
            vertex_count: 4,
            index_format: Some(IndexFormat::Uint16),
            index_count: Some(index_count),
            flags: AccelerationStructureGeometryFlags::empty(),
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures(
            [&BlasBuildEntry {
                blas: &blas,
                geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                    size: &size,
                    vertex_buffer: &buffer,
                    first_vertex: 0,
                    vertex_stride: 12,
                    index_buffer: Some(&buffer),
                    first_index: Some(0),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }]),
            }],
            [],
        );
        encoder.finish()
    };
    valid(&device, || build(TWO_TRIANGLES));
    fail(
        &device,
        || build(TWO_TRIANGLES - 3),
        Some("has opacity for 2 triangles in geometry 0"),
    );
}
